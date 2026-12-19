"""Threshold choice on validation, the scored test, and the pre-registered comparison
(docs/analysis_plan.md, sections 5-7).

Every basket with 2+ distinct items gets a score per method and k: its share of
hidden items that were hits. Hit rate@k is the mean of basket scores. Paired
differences between methods get a bootstrap interval over customers (each
basket without a customer ID is its own cluster), one set of resamples shared
by every comparison.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from . import config, mine, recommend, value
from .data.clean import in_period

METHODS = ("popularity", "recent", "bought_with", "rules", "rules_fill", "rules_2020_fill")
RULE_METHODS = ("rules", "rules_fill")
# Added after the test was scored (deviation 4): descriptive, no verdicts.
POST_HOC = ("bought_with_max", "rules_single_fill")


def stem(code: str) -> str:
    """The 5-digit product number; letters after it mark variants (colours, designs)."""
    return code[:5]


def scored_baskets(b: pl.DataFrame) -> pl.DataFrame:
    return b.filter(pl.col("n_items") >= 2)


def score_period(
    train: pl.DataFrame,
    scored: pl.DataFrame,
    rule_sets: dict[str, pl.DataFrame],
    period_start: date,
    cfg: config.Config,
    *,
    baselines: bool = True,
) -> pl.DataFrame:
    """One row per scored basket: hit shares per method and k, and coverage.

    `rule_sets` maps a name (e.g. "rules", or a grid cell) to rules mined on `train`;
    each gives `<name>` (rules only) and `<name>_fill` columns. Coverage columns are
    each basket's share of queries where the method itself suggested something;
    their means are basket means. `n_new` and `n_all_new_queries` count, per basket,
    hidden items never seen in training and queries made only of such items, so
    pooled shares can be reported too (`pooled_shares`).
    """
    tr = recommend.training(train["items"])
    recent_from = period_start - timedelta(days=cfg.evaluate.recent_days)
    recent = recommend.recent_rank(tr, train.filter(pl.col("day") >= recent_from)["items"])
    prepared = {name: recommend.prepare(r, tr) for name, r in rule_sets.items()}
    ks = cfg.evaluate.ks
    cols: dict[str, list[float]] = {}

    def add(name: str, values: float) -> None:
        cols.setdefault(name, []).append(values)

    s = scored_baskets(scored)
    k0 = cfg.evaluate.primary_k
    for items in s["items"].to_list():
        hidden = np.array([tr.index.get(c, -1) for c in items], dtype=np.int64)
        basket = np.unique(hidden[hidden >= 0])
        stems = [stem(c) for c in items]
        # another variant of the hidden item's product is in the query
        variant = np.array([stems.count(x) > 1 for x in stems])
        add("variant_share", float(variant.mean()))
        add("new_item_share", float((hidden < 0).mean()))
        add("all_new_query_share", float(_all_new_queries(hidden)))
        add("n_new", float((hidden < 0).sum()))
        add("n_all_new_queries", float(round(_all_new_queries(hidden) * len(hidden))))
        if baselines:
            pos = recommend.baseline_positions(hidden, basket, tr, recent)
            positions = {
                name: getattr(pos, name) for name in ("popularity", "recent", "bought_with")
            }
            positions["bought_with_max"] = recommend.max_pair_positions(hidden, basket, tr)
            for name, position in positions.items():
                for k in ks:
                    add(f"{name}@{k}", float((position < k).mean()))
                add(f"{name}_variant@{k0}", float(((position < k0) & variant).mean()))
            add("bought_with_coverage", float(pos.bought_with_covered.mean()))
        for name, rs in prepared.items():
            rp = recommend.rule_positions(hidden, basket, tr, rs)
            fill = recommend.fill_position(rp)
            for k in ks:
                add(f"{name}@{k}", float((rp.rules < k).mean()))
                add(f"{name}_fill@{k}", float((fill < k).mean()))
            add(f"{name}_coverage", float((rp.length > 0).mean()))
            add(f"{name}_fill_variant@{k0}", float(((fill < k0) & variant).mean()))
    keep = ["invoice", "day", "customer", "bulk", "n_items"]
    return s.select(keep).with_columns(**{k: pl.Series(v) for k, v in cols.items()})


def _all_new_queries(hidden: np.ndarray) -> float:
    """Share of queries (the basket minus one item) in which every item is unseen."""
    seen = int((hidden >= 0).sum())
    if seen == 0:
        return 1.0
    if seen == 1:
        return 1 / len(hidden)  # only the query that hides the one seen item
    return 0.0


def pooled_shares(scores: pl.DataFrame) -> dict[str, float]:
    """Over all queries rather than per basket: new hidden items, and all-new queries."""
    queries = float(scores["n_items"].sum())
    return {
        "new_item_share_pooled": float(scores["n_new"].sum()) / queries,
        "all_new_query_share_pooled": float(scores["n_all_new_queries"].sum()) / queries,
    }


def hit_rates(scores: pl.DataFrame) -> dict[str, float]:
    cols = [c for c in scores.columns if "@" in c or c.endswith(("_coverage", "_share"))]
    row = scores.select(pl.col(cols).mean()).row(0, named=True)
    return {k: float(v) for k, v in row.items()}


def grid(cfg: config.Config) -> list[tuple[float, float]]:
    return [(s, c) for s in cfg.mine.min_supports for c in cfg.mine.min_confidences]


def cell_name(i: int) -> str:
    return f"cell{i}"


def choose(
    validation: pl.DataFrame, cfg: config.Config, rule_counts: list[int] | None = None
) -> tuple[float, float, pl.DataFrame]:
    """The grid table and the chosen (support, confidence): best validation hit rate@k of
    rules then best-sellers; within tie_tolerance, the higher support, then confidence."""
    k = cfg.evaluate.primary_k
    rates = hit_rates(validation)
    rows = [
        {
            "min_support": s,
            "min_confidence": c,
            "hit_rate": rates[f"{cell_name(i)}_fill@{k}"],
            "hit_rate_rules_only": rates[f"{cell_name(i)}@{k}"],
            "coverage": rates[f"{cell_name(i)}_coverage"],
            "rules": None if rule_counts is None else rule_counts[i],
        }
        for i, (s, c) in enumerate(grid(cfg))
    ]
    table = pl.DataFrame(rows)
    top = float(table.select(pl.col("hit_rate").max()).item())
    tied = table.filter(pl.col("hit_rate") >= top - cfg.mine.tie_tolerance)
    pick = tied.sort("min_support", "min_confidence", descending=True).row(0, named=True)
    return pick["min_support"], pick["min_confidence"], table


def clusters(scores: pl.DataFrame) -> np.ndarray:
    """Cluster id per basket: its customer, or itself if it has none."""
    key = pl.coalesce(pl.col("customer"), pl.lit("invoice:") + pl.col("invoice"))
    return scores.select(key.rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()


def resample_weights(groups: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """draws x clusters: how often each cluster appears in each bootstrap resample."""
    n = int(groups.max()) + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.float64)


def paired(
    a: np.ndarray, b: np.ndarray, groups: np.ndarray, weights: np.ndarray, confidence: float
) -> dict[str, float]:
    """Mean of a - b over baskets, with a percentile interval from the cluster bootstrap."""
    d = a - b
    n = int(groups.max()) + 1
    sums = np.bincount(groups, weights=d, minlength=n)
    sizes = np.bincount(groups, minlength=n).astype(np.float64)
    boot = (weights @ sums) / (weights @ sizes)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(boot, [tail, 1 - tail])
    return {
        "estimate": float(d.mean()),
        "low": float(lo),
        "high": float(hi),
        "a": float(a.mean()),
        "b": float(b.mean()),
        "baskets": len(d),
        "clusters": n,
        "interval_above_zero": bool(lo > 0),
    }


def comparisons(scores: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    """The pre-registered difference first, then the descriptive ones, on shared resamples."""
    e = cfg.evaluate
    k = e.primary_k
    groups = clusters(scores)
    weights = resample_weights(groups, e.bootstrap, cfg.run.seed)
    pairs: list[tuple[str, str, str, int]] = [("primary", "rules_fill", "popularity", k)]
    pairs += [("secondary", "rules_fill", other, k) for other in ("bought_with", "recent")]
    pairs += [("secondary", "rules_fill", "rules_2020_fill", k)]
    pairs += [("other_k", "rules_fill", "popularity", kk) for kk in e.ks if kk != k]
    rows = []
    for role, a, b, kk in pairs:
        r = paired(
            scores[f"{a}@{kk}"].to_numpy(),
            scores[f"{b}@{kk}"].to_numpy(),
            groups,
            weights,
            e.confidence,
        )
        rows.append({"role": role, "method": a, "against": b, "k": kk, **r})
    no_bulk = scores.filter(~pl.col("bulk"))
    g = clusters(no_bulk)
    # the same seed, but over a different set of clusters, so new resamples
    w = resample_weights(g, e.bootstrap, cfg.run.seed)
    r = paired(
        no_bulk[f"rules_fill@{k}"].to_numpy(),
        no_bulk[f"popularity@{k}"].to_numpy(),
        g,
        w,
        e.confidence,
    )
    rows.append(
        {
            "role": "sensitivity_no_bulk",
            "method": "rules_fill",
            "against": "popularity",
            "k": k,
            **r,
        }
    )
    if f"rules_single_fill@{k}" in scores.columns:  # deviation 4, descriptive
        for a, b in (("rules_fill", "bought_with_max"), ("rules_single_fill", "rules_fill")):
            r = paired(
                scores[f"{a}@{k}"].to_numpy(),
                scores[f"{b}@{k}"].to_numpy(),
                groups,
                weights,
                e.confidence,
            )
            # post hoc: no verdict
            rows.append(
                {"role": "post_hoc", "method": a, "against": b, "k": k, **r}
                | {"interval_above_zero": None}
            )
    return pl.DataFrame(rows)


def by_month(scores: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    k = cfg.evaluate.primary_k
    return (
        scores.group_by(month=pl.col("day").dt.truncate("1mo"))
        .agg(
            baskets=pl.len(),
            **{
                m: pl.col(f"{m}@{k}").mean()
                for m in METHODS + POST_HOC
                if f"{m}@{k}" in scores.columns
            },
        )
        .sort("month")
    )


def stability(rules_table: pl.DataFrame, s: float, c: float, cfg: config.Config) -> dict[str, Any]:
    """How many rules mined in the early window are found again in the late one."""
    floor = mine.lowest_confidence(cfg)

    def keys(which: str) -> set[tuple[str, str]]:
        r = mine.select(rules_table, which, s, c, fdr=cfg.mine.fdr, floor=floor)
        return {
            (" ".join(a), y)
            for a, y in zip(r["antecedent"].to_list(), r["consequent"].to_list(), strict=True)
        }

    early, late = keys("early"), keys("late")
    both = early & late
    return {
        "early_rules": len(early),
        "late_rules": len(late),
        "early_found_again": len(both),
        "early_found_again_share": len(both) / len(early) if early else None,
        "jaccard": len(both) / len(early | late) if early | late else None,
    }


def _single(rules: pl.DataFrame) -> pl.DataFrame:
    return rules.filter(pl.col("antecedent").list.len() == 1)


def run(
    baskets: pl.DataFrame, rules_table: pl.DataFrame, cfg: config.Config
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    p = cfg.split.periods()
    floor = mine.lowest_confidence(cfg)
    fdr = cfg.mine.fdr
    # development: every grid cell, rules mined on dev_train, scored on validation
    dev_train = in_period(baskets, p["dev_train"])
    cells = {
        cell_name(i): mine.select(rules_table, "dev_train", s, c, fdr=fdr, floor=floor)
        for i, (s, c) in enumerate(grid(cfg))
    }
    validation = score_period(
        dev_train, in_period(baskets, p["validation"]), cells, p["validation"][0], cfg
    )
    s, c, grid_table = choose(validation, cfg, [r.height for r in cells.values()])
    # deviation 4 (post hoc): the chosen dev rules with one-item antecedents only
    dev_rules = cells[cell_name(grid(cfg).index((s, c)))]
    validation_post = score_period(
        dev_train,
        in_period(baskets, p["validation"]),
        {"rules": dev_rules, "rules_single": _single(dev_rules)},
        p["validation"][0],
        cfg,
    )
    # the test: rules mined on final_train at the chosen thresholds, scored once
    final_rules = mine.select(rules_table, "final_train", s, c, fdr=fdr, floor=floor)
    sets = {
        "rules": final_rules,
        "rules_single": _single(final_rules),
        "rules_2020": mine.select(
            rules_table,
            "final_train",
            cfg.mine.support_2020,
            cfg.mine.confidence_2020,
            fdr=None,
            floor=floor,
        ),
    }
    test = score_period(
        in_period(baskets, p["final_train"]), in_period(baskets, p["test"]), sets, p["test"][0], cfg
    )
    comp = comparisons(test, cfg)
    primary = comp.filter(pl.col("role") == "primary").row(0, named=True)
    validation_rates = {k: v for k, v in hit_rates(validation).items() if not k.startswith("cell")}
    facts = {
        "primary_k": cfg.evaluate.primary_k,
        "chosen": {"min_support": s, "min_confidence": c},
        "rules_tested": sets["rules"].height,
        "rules_2020": sets["rules_2020"].height,
        "validation": validation_rates | pooled_shares(validation),
        "test": hit_rates(test) | pooled_shares(test),
        "h1": primary,
        "h1_holds": primary["interval_above_zero"],
        "stability": stability(rules_table, s, c, cfg),
        "ab_test": value.run(in_period(baskets, p["final_train"]), cfg),
        "post_hoc": {
            "rules_single": sets["rules_single"].height,
            "validation": hit_rates(validation_post),
        },
    }
    return {
        "grid": grid_table,
        "validation_scores": validation.select(
            [col for col in validation.columns if not col.startswith("cell")]
        ),
        "test_scores": test,
        "comparisons": comp,
        "by_month": by_month(test, cfg),
    }, facts
