"""Checks on the cleaned data: fatal failures stop the pipeline, the rest are reported.

Every check is a row in the `checks` table the data stage saves, so the report
shows what was found, not just that nothing failed. Checks look at structure
(row counts, parsing, uniqueness, coverage), never at what sells with what.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .. import config
from ..describe import mean
from . import DataError
from .clean import Clean, in_period

# Rows in the published file (UCI's dataset page); the checksum pins the rest.
EXPECTED_RAW_LINES = 1_067_371
# Invoices whose lines carry two or more timestamps tolerated (the real file has 82,
# 1 to 9 minutes apart, none across midnight); each basket is dated by its first line.
MAX_MULTI_TIME_INVOICES = 200


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    fatal: bool
    detail: str


def run(c: Clean, baskets: pl.DataFrame, cfg: config.Config, *, expected_raw: int) -> list[Check]:
    n, lines = c.notes, c.lines
    multi_time = int((baskets["n_times"] > 1).sum())
    two_days = int((baskets["n_days"] > 1).sum())
    periods = cfg.split.periods()
    scored = {
        name: int((in_period(baskets, p)["n_items"] >= 2).sum()) for name, p in periods.items()
    }
    pattern = cfg.data.product_code_pattern
    missing_customer = mean(baskets["customer"].is_null())
    return [
        Check(
            "raw line count",
            n["raw_lines"] == expected_raw,
            True,
            f"{n['raw_lines']:,} lines (expected {expected_raw:,})",
        ),
        Check(
            "the sheets overlap only by identical copies",
            n["shared_days_one_sheet_invoices"] == 0,
            True,
            f"{n['overlap_invoices']:,} invoices ({n['overlap_lines']:,} lines) dated "
            f"{n['shared_days'][0]} to {n['shared_days'][1]} are in both yearly sheets, "
            "identically; the later sheet's copy was dropped. Invoices on those days in only "
            f"one sheet: {n['shared_days_one_sheet_invoices']}",
        ),
        Check(
            "kept lines are products with positive quantity and price",
            bool(
                lines["code"].str.contains(pattern).all()
                and (lines["quantity"] > 0).all()
                and (lines["price"] > 0).all()
            ),
            True,
            f"{lines.height:,} lines kept",
        ),
        Check(
            "one customer and country per invoice",
            bool((baskets["n_customers"] <= 1).all() and (baskets["n_countries"] == 1).all()),
            True,
            f"{baskets.height:,} baskets",
        ),
        Check(
            "one timestamp per invoice",
            multi_time <= MAX_MULTI_TIME_INVOICES and two_days == 0,
            True,
            f"{multi_time} invoices have lines minutes apart and {two_days} span two days; "
            "each basket is dated by its first line",
        ),
        Check(
            "every period has baskets to score",
            all(v > 0 for v in scored.values()),
            True,
            ", ".join(f"{k} {v:,}" for k, v in scored.items()) + " baskets with 2+ items",
        ),
        Check(
            "baskets without a customer ID",
            True,
            False,
            f"{missing_customer:.1%} of baskets; each is its own cluster in the bootstrap",
        ),
        Check(
            "lines repeated within an invoice",
            True,
            False,
            f"{n['repeated_lines']:,} kept lines repeat an identical line on the same "
            "invoice; an item counts once in a basket, and every line counts in revenue",
        ),
        Check(
            "codes and descriptions",
            True,
            False,
            f"{n['lower_case_code_lines']:,} raw lines had lower-case stock codes, merged by "
            f"upper-casing; {n['null_description_lines']:,} had no description",
        ),
        Check(
            "bulk-sized lines",
            True,
            False,
            f"{n['bulk_lines']:,} lines of more than {cfg.data.bulk_quantity:,} units, in "
            f"{int(baskets['bulk'].sum()):,} baskets",
        ),
    ]


def failed(found: list[Check]) -> list[Check]:
    return [k for k in found if k.fatal and not k.ok]


def enforce(found: list[Check]) -> None:
    bad = failed(found)
    if bad:
        raise DataError("data checks failed: " + "; ".join(f"{k.name} ({k.detail})" for k in bad))


def table(found: list[Check]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "check": [k.name for k in found],
            "ok": [k.ok for k in found],
            "fatal": [k.fatal for k in found],
            "detail": [k.detail for k in found],
        }
    )
