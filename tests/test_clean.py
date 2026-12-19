from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from arm import config
from arm.data import DataError, clean

from . import rawdata


@pytest.fixture
def cleaned() -> clean.Clean:
    return clean.clean(rawdata.raw_frame(), config.load())


def test_the_sheet_overlap_is_dropped_once(cleaned: clean.Clean) -> None:
    n = cleaned.notes
    assert n["overlap_invoices"] == 2  # 536365 and the cancellation C536380
    assert n["overlap_lines"] == 3
    assert n["shared_days"] == ["2010-12-01", "2010-12-02"]  # the fixture's shared days
    assert n["shared_days_one_sheet_invoices"] == 0
    assert cleaned.lines.filter(pl.col("invoice") == "536365").height == 2


def test_an_invoice_missing_from_one_sheet_is_counted() -> None:
    raw = rawdata.raw_frame()
    gone = raw.filter(~((pl.col("sheet") == 1) & (pl.col("Invoice") == "C536380")))
    c = clean.clean(gone, config.load())
    assert c.notes["shared_days_one_sheet_invoices"] == 1


def test_overlap_copies_that_differ_are_refused() -> None:
    raw = rawdata.raw_frame()
    changed = raw.with_columns(
        Quantity=pl.when((pl.col("sheet") == 1) & (pl.col("Invoice") == "536365"))
        .then(pl.lit("7"))
        .otherwise(pl.col("Quantity"))
    )
    with pytest.raises(DataError, match="different lines"):
        clean.clean(changed, config.load())


def test_each_rule_is_counted_in_the_funnel(cleaned: clean.Clean) -> None:
    removed = dict(zip(cleaned.funnel["rule"], cleaned.funnel["lines_removed"], strict=True))
    assert removed == {
        "outside first_day to last_day": 1,
        "cancellation (invoice starts with C)": 2,
        "quantity not positive": 1,
        "unit price not positive": 2,  # a zero price, and the "A" bad-debt line
        "stock code isn't a product": 2,  # POST and M
    }
    assert cleaned.funnel["lines_left"][-1] == cleaned.lines.height == 19
    assert cleaned.notes["lower_case_code_lines"] == 1
    assert cleaned.notes["null_description_lines"] == 1


def test_codes_are_cleaned_and_numbers_read_from_excel(cleaned: clean.Clean) -> None:
    b = clean.baskets(cleaned.lines)
    row = b.filter(pl.col("invoice") == "489436").row(0, named=True)
    assert row["items"] == ["22423", "85123A"]  # "85123a" upper-cased
    assert row["customer"] is None
    assert b.filter(pl.col("invoice") == "536367")["items"].item().to_list() == ["71053", "85048"]
    first = cleaned.lines.row(0, named=True)  # numeric Excel cells, read as text, parse back
    assert (first["customer"], first["quantity"], first["price"]) == ("13085", 12, 6.95)


def test_a_basket_is_dated_by_its_first_line(cleaned: clean.Clean) -> None:
    b = clean.baskets(cleaned.lines)
    row = b.filter(pl.col("invoice") == "489434").row(0, named=True)
    assert (row["n_times"], row["n_days"]) == (2, 1)
    assert str(row["at"]) == "2009-12-01 07:45:00"


def test_baskets_hold_distinct_items_and_full_revenue(cleaned: clean.Clean) -> None:
    b = clean.baskets(cleaned.lines)
    assert b.height == 10
    twin = b.filter(pl.col("invoice") == "536371").row(0, named=True)
    assert twin["items"] == ["85048"]
    assert twin["revenue"] == pytest.approx(2 * 6 * 6.95)
    assert b.filter(pl.col("bulk"))["invoice"].to_list() == ["536366"]
    assert cleaned.notes["repeated_lines"] == 1


def test_non_products_are_listed_without_descriptions(cleaned: clean.Clean) -> None:
    np_ = cleaned.non_products
    assert set(np_["code"]) == {"POST", "M", "B"}
    assert "description" not in np_.columns


def test_bad_values_are_refused_not_nulled() -> None:
    raw = rawdata.raw_frame()
    with pytest.raises(DataError, match="doesn't parse"):
        clean.parse(raw.with_columns(Quantity=pl.lit("twelve")))
    with pytest.raises(DataError, match="invoice numbers"):
        clean.parse(raw.with_columns(Invoice=pl.lit("X1")))
    with pytest.raises(DataError, match="customer IDs"):
        clean.parse(raw.with_columns(**{"Customer ID": pl.lit("ab")}))


def test_periods_are_half_open(cleaned: clean.Clean) -> None:
    b = clean.baskets(cleaned.lines)
    p = (date(2011, 9, 12), date(2011, 11, 13))
    assert clean.in_period(b, p)["invoice"].to_list() == ["536369"]


def test_names_come_from_the_period_asked(cleaned: clean.Clean) -> None:
    lines = cleaned.lines.with_columns(
        description=pl.when(pl.col("day") >= date(2011, 1, 1))
        .then(pl.lit("NEW NAME"))
        .otherwise(pl.col("description"))
    )
    early = clean.names(lines, (date(2009, 12, 1), date(2011, 1, 1)))
    assert early.filter(pl.col("code") == "85048")["name"].item() == "ITEM 85048"
    late = clean.names(lines, (date(2011, 1, 1), date(2011, 12, 10)))
    assert set(late["name"]) == {"NEW NAME"}


def test_non_products_ignore_the_test_period() -> None:
    raw = rawdata.raw_frame()
    late = raw.filter(pl.col("Invoice") == "536366").with_columns(
        Invoice=pl.lit("536399"), InvoiceDate=pl.lit("2011-10-03 10:00:00"), StockCode=pl.lit("DOT")
    )
    c = clean.clean(pl.concat([raw, late]), config.load())
    assert "DOT" not in set(c.non_products["code"])
