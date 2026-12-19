from __future__ import annotations

import polars as pl
import pytest

from arm import config
from arm.data import DataError, checks, clean

from . import rawdata


def _found(expected_raw: int) -> list[checks.Check]:
    raw = rawdata.raw_frame()
    c = clean.clean(raw, config.load())
    return checks.run(c, clean.baskets(c.lines), config.load(), expected_raw=expected_raw)


def test_the_synthetic_data_passes() -> None:
    found = _found(rawdata.raw_frame().height)
    assert checks.failed(found) == []
    checks.enforce(found)
    table = checks.table(found)
    assert table.height == len(found)
    assert set(table.columns) == {"check", "ok", "fatal", "detail"}


def test_two_customers_on_one_invoice_stop_the_pipeline() -> None:
    raw = rawdata.raw_frame().with_columns(
        pl.when(pl.col("StockCode") == "79323P")
        .then(pl.lit("99"))
        .otherwise(pl.col("Customer ID"))
        .alias("Customer ID")
    )
    c = clean.clean(raw, config.load())
    found = checks.run(c, clean.baskets(c.lines), config.load(), expected_raw=raw.height)
    assert [k.name for k in checks.failed(found)] == ["one customer and country per invoice"]


def test_a_wrong_row_count_stops_the_pipeline() -> None:
    found = _found(1_067_371)
    assert [k.name for k in checks.failed(found)] == ["raw line count"]
    with pytest.raises(DataError, match="raw line count"):
        checks.enforce(found)
