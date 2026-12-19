"""What the baskets look like: sizes, volume over time, how concentrated sales
are, and how many items in each scored period were never seen in training.

Nothing here looks at which items sell together; that is the mining stage.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from . import config
from .data.clean import in_period

SIZE_CAP = 50  # basket sizes above this are pooled in the size table


def mean(s: pl.Series) -> float:
    """Mean as a float (0 for an empty series); a share for a boolean series."""
    value = s.cast(pl.Float64).mean()
    return float(value) if isinstance(value, int | float) else 0.0


def period_table(b: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    rows = []
    for name, (start, end) in cfg.split.periods().items():
        p = in_period(b, (start, end))
        items = p.select(pl.col("items").explode().n_unique()).item()
        rows.append(
            {
                "period": name,
                "start": start,
                "end": end,
                "baskets": p.height,
                "scored_baskets": int((p["n_items"] >= 2).sum()),
                "items": int(items),
                "customers": int(p["customer"].drop_nulls().n_unique()),
                "median_basket_items": float(
                    p.select(pl.col("n_items").median().fill_null(0)).item()
                ),
                "mean_basket_items": mean(p["n_items"]),
                "share_without_customer": mean(p["customer"].is_null()),
            }
        )
    return pl.DataFrame(rows)


def sizes(b: pl.DataFrame) -> pl.DataFrame:
    return (
        b.group_by(n_items=pl.col("n_items").clip(upper_bound=SIZE_CAP))
        .agg(baskets=pl.len())
        .sort("n_items")
    )


def weekly(b: pl.DataFrame) -> pl.DataFrame:
    return (
        b.group_by(week=pl.col("day").dt.truncate("1w"))
        .agg(baskets=pl.len(), revenue=pl.col("revenue").sum(), items=pl.col("n_items").sum())
        .sort("week")
    )


def popularity(b: pl.DataFrame) -> pl.DataFrame:
    """Items by the number of baskets that contain them, with the cumulative share."""
    counts = (
        b.select(pl.col("items").explode().alias("code"))
        .group_by("code")
        .agg(baskets=pl.len())
        .sort("baskets", "code", descending=[True, False])
    )
    total = counts["baskets"].sum()
    return counts.with_columns(
        rank=pl.int_range(1, pl.len() + 1),
        support=pl.col("baskets") / b.height,
        cumulative_share=pl.col("baskets").cum_sum() / total,
    )


def new_items(train: pl.DataFrame, scored: pl.DataFrame) -> dict[str, float]:
    """In scored baskets with 2+ items: share of item slots, and of baskets, never in training."""
    seen = set(train.select(pl.col("items").explode()).to_series().to_list())
    s = scored.filter(pl.col("n_items") >= 2)
    slots = s.select(pl.col("items").explode().alias("code"))
    new_slot = slots["code"].is_in(list(seen)).not_()
    all_new = s.select(
        pl.col("items").list.eval(pl.element().is_in(list(seen)).not_()).list.all()
    ).to_series()
    return {
        "new_item_share": mean(new_slot),
        "all_new_basket_share": mean(all_new),
    }


def countries(b: pl.DataFrame, top: int = 10) -> pl.DataFrame:
    counts = b.group_by("country").agg(baskets=pl.len(), revenue=pl.col("revenue").sum())
    counts = counts.sort("baskets", "country", descending=[True, False])
    head = counts.head(top)
    rest = counts.slice(top)
    other = pl.DataFrame(
        {
            "country": ["Other"],
            "baskets": [rest["baskets"].sum()],
            "revenue": [rest["revenue"].sum()],
        }
    ).cast(head.schema)
    return pl.concat([head, other])


def facts(b: pl.DataFrame, cfg: config.Config) -> dict[str, Any]:
    p = cfg.split.periods()
    train_pop = popularity(in_period(b, p["final_train"]))
    supports = {
        f"{s:g}": int((train_pop["support"] >= s).sum())
        for s in sorted({*cfg.mine.min_supports, cfg.mine.support_2020})
    }
    return {
        "baskets": b.height,
        "customers": int(b["customer"].drop_nulls().n_unique()),
        "countries": int(b["country"].n_unique()),
        "items": int(b.select(pl.col("items").explode().n_unique()).item()),
        "first_day": b["day"].min(),
        "last_day": b["day"].max(),
        "uk_basket_share": mean(b["country"] == "United Kingdom"),
        "single_item_basket_share": mean(b["n_items"] == 1),
        "final_train_items_at_support": supports,
        "final_train_top_100_share": float(train_pop.filter(pl.col("rank") <= 100)["baskets"].sum())
        / float(train_pop["baskets"].sum()),
        "validation_new": new_items(in_period(b, p["dev_train"]), in_period(b, p["validation"])),
        "test_new": new_items(in_period(b, p["final_train"]), in_period(b, p["test"])),
    }
