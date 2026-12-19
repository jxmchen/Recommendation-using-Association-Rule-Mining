"""Frequent itemsets and one-consequent rules, with a test against independence.

Baskets become a sparse basket-by-item matrix. Pair counts are one sparse
product. Triples are counted per first item a, over the baskets holding a,
among a's frequent-pair partners, keeping (as in apriori) only triples whose
every pair is frequent. Every rule X -> y from a frequent itemset gets support,
confidence, lift, leverage, conviction (null when confidence is 1, i.e.
infinite), a one-sided Fisher exact p-value (and its natural log, which doesn't
underflow) and a Benjamini-Hochberg q-value across all rules mined at that
support from the same baskets (docs/analysis_plan.md, section 5).

Rules are ordered by confidence, lift and support (highest first), then by
consequent and antecedent codes, so equal rules always come out in one order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import hypergeom

from . import config
from .data.clean import in_period

SET_SCHEMA = {"i0": pl.Int64, "i1": pl.Int64, "i2": pl.Int64, "count": pl.Int64}
RULE_COLUMNS = [
    "antecedent",
    "consequent",
    "n_x",
    "n_y",
    "n_xy",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "p",
    "log_p",
    "q",
]
SUPPORT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Baskets:
    """A basket-by-item 0/1 matrix and the item codes of its columns."""

    matrix: sparse.csc_array
    items: list[str]

    @property
    def n(self) -> int:
        return int(self.matrix.shape[0])


def encode(items: pl.Series) -> Baskets:
    """From a column of item lists (one per basket) to a sparse 0/1 matrix."""
    lists = items.to_list()
    if not lists:
        raise ValueError("no baskets to mine in this period")
    codes = sorted({c for basket in lists for c in basket})
    index = {c: i for i, c in enumerate(codes)}
    rows = np.repeat(np.arange(len(lists)), [len(set(b)) for b in lists])
    cols = np.fromiter((index[c] for b in lists for c in sorted(set(b))), dtype=np.int64)
    data = np.ones(len(cols), dtype=np.int32)
    m = sparse.csc_array((data, (rows, cols)), shape=(len(lists), len(codes)))
    return Baskets(m, codes)


def min_count(n: int, min_support: float) -> int:
    """Smallest basket count whose support count / n reaches min_support."""
    k = math.ceil(min_support * n)
    # guard against floating-point edges, so the rule is exactly count / n >= min_support
    while k > 0 and (k - 1) / n >= min_support:
        k -= 1
    while k / n < min_support:
        k += 1
    return max(k, 1)


def itemsets(b: Baskets, min_support: float, max_len: int) -> pl.DataFrame:
    """Frequent itemsets of 1 to max_len (at most 3) items, with their counts.

    Items are column indices, in increasing order, in columns i0, i1, i2 (null if unused).
    """
    if not 1 <= max_len <= 3:
        raise ValueError("max_len must be 1 to 3")
    need = min_count(b.n, min_support)
    single = np.asarray(b.matrix.sum(axis=0)).ravel()
    f1 = np.flatnonzero(single >= need)
    out = [_sets(f1, None, None, single[f1])]
    if max_len >= 2 and len(f1) >= 2:
        x = b.matrix[:, f1]
        pair = (x.T @ x).toarray()
        a, c = np.nonzero(np.triu(pair >= need, k=1))
        out.append(_sets(f1[a], f1[c], None, pair[a, c]))
        if max_len >= 3 and len(a):
            out.append(_triples(b, f1, pair >= need, need))
    return pl.concat(out)


def _sets(
    i0: np.ndarray, i1: np.ndarray | None, i2: np.ndarray | None, count: np.ndarray
) -> pl.DataFrame:
    none = pl.Series([None] * len(i0), dtype=pl.Int64)
    return pl.DataFrame(
        {
            "i0": i0,
            "i1": none if i1 is None else i1,
            "i2": none if i2 is None else i2,
            "count": count,
        },
        schema=SET_SCHEMA,
    )


def _triples(b: Baskets, f1: np.ndarray, frequent: np.ndarray, need: int) -> pl.DataFrame:
    """Triples a < c < d (positions in f1) whose three pairs are frequent, counted exactly."""
    x = sparse.csr_array(b.matrix[:, f1])
    xc = sparse.csc_array(x)
    rows_a, rows_c, rows_d, counts = [], [], [], []
    for a in range(len(f1)):
        partners = np.flatnonzero(frequent[a, a + 1 :]) + a + 1
        if len(partners) < 2:
            continue
        holding = xc[:, [a]].nonzero()[0]
        y = x[holding][:, partners]
        co = (y.T @ y).toarray()
        ok = np.triu(co >= need, k=1) & frequent[np.ix_(partners, partners)]
        ci, di = np.nonzero(ok)
        rows_a.append(np.full(len(ci), a))
        rows_c.append(partners[ci])
        rows_d.append(partners[di])
        counts.append(co[ci, di])
    if not counts:
        return pl.DataFrame(schema=SET_SCHEMA)
    return _sets(
        f1[np.concatenate(rows_a)],
        f1[np.concatenate(rows_c)],
        f1[np.concatenate(rows_d)],
        np.concatenate(counts),
    )


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p, kind="stable")
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def rules(b: Baskets, sets: pl.DataFrame) -> pl.DataFrame:
    """Every rule X -> y (one item y) from the frequent itemsets of 2+ items, with measures.

    The family for the q-values is all rules returned, i.e. all rules at the
    support the itemsets were mined at, before any confidence filter.
    """
    count = {
        tuple(int(v) for v in key if v is not None): int(c)
        for *key, c in sets.select("i0", "i1", "i2", "count").iter_rows()
    }
    ant, con, n_x, n_y, n_xy = [], [], [], [], []
    for key, c in count.items():
        if len(key) < 2:
            continue
        for j, y in enumerate(key):
            x = key[:j] + key[j + 1 :]
            ant.append([b.items[i] for i in x])
            con.append(b.items[y])
            n_x.append(count[x])
            n_y.append(count[(y,)])
            n_xy.append(c)
    n = b.n
    nx, ny, nxy = (np.asarray(v, dtype=np.int64) for v in (n_x, n_y, n_xy))
    conf = nxy / np.maximum(nx, 1)
    sup_y = ny / n
    with np.errstate(divide="ignore", invalid="ignore"):
        conviction = np.where(nxy < nx, (1 - sup_y) / (1 - conf), np.nan)
    # P(at least n_xy of the n_x baskets with X also hold y) under independence
    if len(nxy):
        p = np.clip(hypergeom.sf(nxy - 1, n, ny, nx), 0.0, 1.0)
        log_p = np.minimum(hypergeom.logsf(nxy - 1, n, ny, nx), 0.0)
    else:
        p = log_p = np.array([])
    frame = pl.DataFrame(
        {
            "antecedent": ant,
            "consequent": con,
            "n_x": nx,
            "n_y": ny,
            "n_xy": nxy,
            "support": nxy / n,
            "confidence": conf,
            "lift": conf / sup_y if len(nxy) else np.array([]),
            "leverage": nxy / n - (nx / n) * sup_y,
            "conviction": conviction,
            "p": p,
            "log_p": log_p,
            "q": bh(p),
        },
        schema={
            "antecedent": pl.List(pl.String),
            "consequent": pl.String,
            "n_x": pl.Int64,
            "n_y": pl.Int64,
            "n_xy": pl.Int64,
            "support": pl.Float64,
            "confidence": pl.Float64,
            "lift": pl.Float64,
            "leverage": pl.Float64,
            "conviction": pl.Float64,
            "p": pl.Float64,
            "log_p": pl.Float64,
            "q": pl.Float64,
        },
    )
    return (
        frame.with_columns(
            pl.col("conviction").fill_nan(None), _key=pl.col("antecedent").list.join(" ")
        )
        .sort(
            "confidence",
            "lift",
            "support",
            "consequent",
            "_key",
            descending=[True, True, True, False, False],
            maintain_order=True,
        )
        .drop("_key")
    )


def mine(items: pl.Series, min_support: float, max_len: int) -> tuple[pl.DataFrame, dict[str, int]]:
    """Rules at one support from one set of baskets, with counts of what was found."""
    b = encode(items)
    sets = itemsets(b, min_support, max_len)
    found = rules(b, sets)
    size = sets.select(
        pl.sum_horizontal(pl.col("i0", "i1", "i2").is_not_null()).alias("k")
    ).to_series()
    return found, {
        "baskets": b.n,
        "items": len(b.items),
        "frequent_items": int((size == 1).sum()),
        "frequent_pairs": int((size == 2).sum()),
        "frequent_triples": int((size == 3).sum()),
        "rules": found.height,
    }


def mining_sets(cfg: config.Config) -> dict[str, tuple[date, date]]:
    """The baskets rules are mined from: development and final training, and the
    two stability windows. Each is half-open, [start, end)."""
    p, s = cfg.split.periods(), cfg.stability
    return {
        "dev_train": p["dev_train"],
        "final_train": p["final_train"],
        "early": (date.fromisoformat(s.early_start), date.fromisoformat(s.early_end)),
        "late": (date.fromisoformat(s.late_start), date.fromisoformat(s.late_end)),
    }


def lowest_confidence(cfg: config.Config) -> float:
    """Rules below every confidence the analysis uses are counted but not saved."""
    return min(*cfg.mine.min_confidences, cfg.mine.confidence_2020)


def run(
    baskets: pl.DataFrame, cfg: config.Config
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Rules for every mining set and every support in the grid, and the threshold sweep."""
    floor = lowest_confidence(cfg)
    saved, sweep, counts = [], [], []
    for name, period in mining_sets(cfg).items():
        items = in_period(baskets, period)["items"]
        for s in cfg.mine.min_supports:
            found, n = mine(items, s, cfg.mine.max_len)
            counts.append({"set": name, "min_support": s, **n})
            for c in sorted({*cfg.mine.min_confidences, cfg.mine.confidence_2020}):
                confident = found.filter(pl.col("confidence") >= c)
                kept = confident.filter(pl.col("q") <= cfg.mine.fdr)
                # rules_kept applies the test; the 2020 setting had none, so for its
                # row (confidence_2020) read rules_confidence_only
                sweep.append(
                    {
                        "set": name,
                        "min_support": s,
                        "min_confidence": c,
                        "rules_confidence_only": confident.height,
                        "rules_kept": kept.height,
                        "removed_by_test": confident.height - kept.height,
                        "rules_pair": int((kept["antecedent"].list.len() == 1).sum()),
                        "rules_triple": int((kept["antecedent"].list.len() == 2).sum()),
                        "consequents": kept["consequent"].n_unique(),
                        "antecedent_items": kept.select(
                            pl.col("antecedent").explode().n_unique()
                        ).item(),
                    }
                )
            saved.append(
                found.filter(pl.col("confidence") >= floor).with_columns(
                    set=pl.lit(name), min_support=pl.lit(s)
                )
            )
    rules_table = pl.concat(saved).select("set", "min_support", *RULE_COLUMNS)
    counts_table = pl.DataFrame(counts)
    facts = {
        "saved_confidence_floor": floor,
        "fdr": cfg.mine.fdr,
        "removed_by_test_share": {
            f"{r['set']}@{r['min_support']:g}": r["removed_by_test"]
            / max(r["rules_confidence_only"], 1)
            for r in sweep
            if r["min_confidence"] == min(cfg.mine.min_confidences)
        },
    }
    return {"rules": rules_table, "counts": counts_table, "sweep": pl.DataFrame(sweep)}, facts


def select(
    rules_table: pl.DataFrame,
    which: str,
    min_support: float,
    min_confidence: float,
    *,
    fdr: float | None,
    floor: float,
) -> pl.DataFrame:
    """The rules of one mining set at one threshold pair; fdr None skips the test (2020).

    `floor` is the lowest confidence saved (facts["saved_confidence_floor"]).
    Asking for a set or support that wasn't mined, or a confidence below the
    floor, is an error rather than a silently empty or cut-off table.
    """
    if min_confidence < floor:
        raise ValueError(f"confidence {min_confidence} is below the saved floor {floor}")
    mined = rules_table.filter(
        (pl.col("set") == which) & ((pl.col("min_support") - min_support).abs() < SUPPORT_TOLERANCE)
    )
    if mined.is_empty():
        raise ValueError(f"no rules were mined for {which} at support {min_support}")
    out = mined.filter(pl.col("confidence") >= min_confidence)
    return out if fdr is None else out.filter(pl.col("q") <= fdr)
