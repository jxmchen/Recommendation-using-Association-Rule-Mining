"""From the raw invoice lines to the lines kept and one basket per invoice.

Each cleaning rule (docs/analysis_plan.md, section 3) runs in turn, and the
lines and revenue it removes are counted in a funnel table, so the report
shows what was dropped and why.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from .. import config
from . import DataError

DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
INVOICE_PATTERN = r"^[CA]?[0-9]{6}$"


@dataclass(frozen=True)
class Clean:
    lines: pl.DataFrame  # kept lines, typed
    funnel: pl.DataFrame  # rule, lines and revenue removed, lines left
    non_products: pl.DataFrame  # stock codes that don't match the product pattern
    notes: dict[str, Any]


def parse(raw: pl.DataFrame) -> pl.DataFrame:
    """Typed columns; refuses values that don't parse instead of turning them into nulls."""
    bad_invoice = raw.filter(~pl.col("Invoice").str.strip_chars().str.contains(INVOICE_PATTERN))
    if bad_invoice.height:
        raise DataError(
            f"{bad_invoice.height} invoice numbers aren't 6 digits with an optional C or A"
        )
    try:
        out = raw.select(
            invoice=pl.col("Invoice").str.strip_chars(),
            code=pl.col("StockCode").str.strip_chars().str.to_uppercase(),
            description=pl.col("Description").str.strip_chars(),
            quantity=pl.col("Quantity").str.strip_chars().cast(pl.Int64, strict=True),
            at=pl.col("InvoiceDate").str.strptime(pl.Datetime("us"), DATETIME_FORMAT, strict=True),
            price=pl.col("Price").str.strip_chars().cast(pl.Float64, strict=True),
            # IDs are whole numbers; a spreadsheet may have stored them as "13085.0"
            customer=pl.col("Customer ID").str.strip_chars().str.replace(r"\.0$", ""),
            country=pl.col("Country").str.strip_chars(),
            sheet=pl.col("sheet"),
        )
    except pl.exceptions.PolarsError as e:
        raise DataError(f"a value doesn't parse: {e}") from e
    if out["code"].is_null().any() or (out["code"] == "").any():
        raise DataError("some lines have no stock code")
    if not out["customer"].drop_nulls().str.contains(r"^[0-9]+$").all():
        raise DataError("some customer IDs aren't whole numbers")
    return out.with_columns(day=pl.col("at").dt.date())


def drop_sheet_overlap(lines: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Invoices in both yearly sheets must be identical there; the later sheet's copy goes.

    Also counts invoices dated in the days both sheets cover but found in only one
    of them; the data checks require none.
    """
    first = lines.filter(pl.col("sheet") == 0)
    later = lines.filter(pl.col("sheet") > 0)
    both = set(first["invoice"].unique()) & set(later["invoice"].unique())
    shared_from, shared_to = later["day"].min(), first["day"].max()
    in_shared_days = lines.filter(pl.col("day").is_between(shared_from, shared_to))
    one_sheet_only = set(in_shared_days["invoice"].unique()) - both
    cols = [c for c in lines.columns if c != "sheet"]

    def copy(d: pl.DataFrame) -> pl.DataFrame:
        return d.filter(pl.col("invoice").is_in(list(both))).select(cols).sort(cols)

    if both and not copy(first).equals(copy(later)):
        raise DataError(f"{len(both)} invoices are in both sheets with different lines")
    kept = lines.filter(~((pl.col("sheet") > 0) & pl.col("invoice").is_in(list(both))))
    return kept.drop("sheet"), {
        "overlap_invoices": len(both),
        "overlap_lines": lines.height - kept.height,
        "shared_days": [str(shared_from), str(shared_to)],
        "shared_days_one_sheet_invoices": len(one_sheet_only),
    }


def _revenue(d: pl.DataFrame) -> float:
    return float(d.select((pl.col("quantity") * pl.col("price")).sum()).item() or 0.0)


def clean(raw: pl.DataFrame, cfg: config.Config) -> Clean:
    parsed = parse(raw)
    lines, notes = drop_sheet_overlap(parsed)
    raw_codes = raw["StockCode"].drop_nulls()
    notes = {
        "raw_lines": raw.height,
        **notes,
        "lines_after_overlap": lines.height,
        "lower_case_code_lines": int((raw_codes != raw_codes.str.to_uppercase()).sum()),
        "null_description_lines": int(raw["Description"].is_null().sum()),
    }
    codes = non_products(lines, cfg)
    first, last = date.fromisoformat(cfg.data.first_day), date.fromisoformat(cfg.data.last_day)
    product = pl.col("code").str.contains(cfg.data.product_code_pattern)
    rules: list[tuple[str, pl.Expr]] = [
        ("outside first_day to last_day", ~pl.col("day").is_between(first, last)),
        ("cancellation (invoice starts with C)", pl.col("invoice").str.starts_with("C")),
        ("quantity not positive", pl.col("quantity") <= 0),
        ("unit price not positive", pl.col("price") <= 0),
        ("stock code isn't a product", ~product),
    ]
    rows = []
    for rule, dropped in rules:
        gone = lines.filter(dropped)
        lines = lines.filter(~dropped)
        rows.append(
            {
                "rule": rule,
                "lines_removed": gone.height,
                "revenue_removed": round(_revenue(gone), 2),
                "lines_left": lines.height,
            }
        )
    lines = lines.with_columns(bulk=pl.col("quantity") > cfg.data.bulk_quantity)
    return Clean(
        lines=lines.sort("at", "invoice", "code"),
        funnel=pl.DataFrame(rows),
        non_products=codes,
        notes=notes
        | {
            "kept_lines": lines.height,
            "bulk_lines": int(lines["bulk"].sum()),
            # extra copies of identical lines on the same invoice
            "repeated_lines": lines.height - lines.unique().height,
        },
    )


def non_products(lines: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    """Codes failing the product pattern, by lines and revenue, among non-cancelled lines
    dated before the test period (the list may inform the pattern, so it can't use the test).

    Descriptions are left out on purpose: manual adjustments name staff.
    """
    test_start = cfg.split.periods()["test"][0]
    return (
        lines.filter(
            (pl.col("day") < test_start)
            & ~pl.col("invoice").str.starts_with("C")
            & ~pl.col("code").str.contains(cfg.data.product_code_pattern)
        )
        .group_by("code")
        .agg(
            lines=pl.len(),
            revenue=(pl.col("quantity") * pl.col("price")).sum().round(2),
            positive_lines=((pl.col("quantity") > 0) & (pl.col("price") > 0)).sum(),
        )
        .sort("lines", "code", descending=[True, False])
    )


def baskets(lines: pl.DataFrame) -> pl.DataFrame:
    """One row per invoice: its distinct items, revenue and whether a line is bulk-sized."""
    per = lines.group_by("invoice").agg(
        at=pl.col("at").min(),
        n_times=pl.col("at").n_unique(),
        n_days=pl.col("day").n_unique(),
        customer=pl.col("customer").drop_nulls().first(),
        n_customers=pl.col("customer").drop_nulls().n_unique(),
        country=pl.col("country").first(),
        n_countries=pl.col("country").n_unique(),
        items=pl.col("code").unique().sort(),
        revenue=(pl.col("quantity") * pl.col("price")).sum(),
        bulk=pl.col("bulk").any(),
    )
    return (
        per.with_columns(day=pl.col("at").dt.date(), n_items=pl.col("items").list.len())
        .select(
            "invoice",
            "at",
            "day",
            "customer",
            "country",
            "items",
            "n_items",
            "revenue",
            "bulk",
            "n_times",
            "n_days",
            "n_customers",
            "n_countries",
        )
        .sort("at", "invoice")
    )


def in_period(b: pl.DataFrame, period: tuple[date, date]) -> pl.DataFrame:
    """Baskets dated in the half-open period [start, end)."""
    start, end = period
    return b.filter((pl.col("day") >= start) & (pl.col("day") < end))


def names(lines: pl.DataFrame, period: tuple[date, date]) -> pl.DataFrame:
    """Each item's most common description in a period (ties: alphabetical)."""
    start, end = period
    return (
        lines.filter((pl.col("day") >= start) & (pl.col("day") < end))
        .drop_nulls("description")
        .group_by("code", "description")
        .len()
        .sort("code", "len", "description", descending=[False, True, False])
        .group_by("code", maintain_order=True)
        .first()
        .select("code", name="description")
    )
