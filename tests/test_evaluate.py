from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from arm import config, evaluate, value


def test_clusters_are_customers_or_lone_baskets() -> None:
    scores = pl.DataFrame(
        {"customer": ["1", "1", None, None, "2"], "invoice": ["a", "b", "c", "d", "e"]}
    )
    g = evaluate.clusters(scores)
    assert g[0] == g[1]
    assert len({g[0], g[2], g[3], g[4]}) == 4


def test_the_bootstrap_resamples_whole_clusters() -> None:
    groups = np.array([0, 0, 1, 2])
    weights = evaluate.resample_weights(groups, 500, seed=1)
    assert weights.shape == (500, 3)
    assert (weights.sum(axis=1) == 3).all()
    a = np.array([1.0, 1.0, 0.0, 0.0])
    b = np.zeros(4)
    r = evaluate.paired(a, b, groups, weights, 0.95)
    assert r["estimate"] == pytest.approx(0.5)
    assert r["clusters"] == 3
    # each resample's mean is a weighted mean of cluster means 1, 0, 0 by sizes 2, 1, 1
    assert 0 <= r["low"] <= r["estimate"] <= r["high"] <= 1


def test_the_interval_is_above_zero_only_for_a_clear_gain() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 3)
    weights = evaluate.resample_weights(groups, 1000, seed=2)
    base = rng.random(600)
    clear = evaluate.paired(base + 0.05, base, groups, weights, 0.95)
    noise = evaluate.paired(base + rng.normal(0, 0.2, 600), base, groups, weights, 0.95)
    assert clear["interval_above_zero"]
    assert not noise["interval_above_zero"]


def test_choice_breaks_near_ties_toward_fewer_rules() -> None:
    cfg = config.load()
    cells = evaluate.grid(cfg)
    rates = {}
    for i, (s, c) in enumerate(cells):
        hr = 0.30 if (s, c) == (0.002, 0.1) else 0.2995 if (s, c) == (0.005, 0.3) else 0.1
        rates[f"{evaluate.cell_name(i)}_fill@5"] = [hr]
        rates[f"{evaluate.cell_name(i)}@5"] = [hr / 2]
        rates[f"{evaluate.cell_name(i)}_coverage"] = [0.5]
    s, c, table = evaluate.choose(pl.DataFrame(rates), cfg)
    assert (s, c) == (0.005, 0.3)  # within 0.001 of the best, higher support
    assert table.height == len(cells)


def test_all_new_queries() -> None:
    assert evaluate._all_new_queries(np.array([-1, -1])) == 1.0
    assert evaluate._all_new_queries(np.array([3, -1, -1])) == pytest.approx(1 / 3)
    assert evaluate._all_new_queries(np.array([3, 4, -1])) == 0.0


def test_icc_is_near_one_for_identical_clusters_and_zero_for_noise() -> None:
    groups = np.repeat(np.arange(50), 4)
    assert value.icc(np.repeat(np.arange(50.0), 4), groups) == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    assert value.icc(rng.normal(size=200), groups) < 0.15


def test_ab_sizing_follows_the_formula() -> None:
    cfg = config.load()
    rng = np.random.default_rng(4)
    revenue = rng.gamma(2.0, 100.0, size=400)
    customers = np.arange(400)  # one order each: no clustering
    got = value.size(revenue, customers, cfg)
    assert got["design_effect"] == pytest.approx(1.0)
    z = norm.ppf(0.975) + norm.ppf(0.8)
    want = np.ceil(2 * z**2 * revenue.std(ddof=1) ** 2 / (0.05 * revenue.mean()) ** 2)
    assert got["orders_per_arm"]["0.05"] == want


def _day(text: str) -> date:
    return date.fromisoformat(text)


def test_score_period_by_hand() -> None:
    cfg = config.load()
    start = _day("2011-09-01")
    train = pl.DataFrame(
        {
            "day": [_day("2011-01-01")] * 4 + [_day("2011-06-03"), _day("2011-06-02")],
            "items": [["A", "B"], ["A", "B"], ["A", "C"], ["D"], ["C"], ["D"]],
        }
    )
    scored = pl.DataFrame(
        {
            "invoice": ["s1", "s2", "s3"],
            "day": [start] * 3,
            "customer": ["1", None, "2"],
            "bulk": [False, False, False],
            "n_items": [2, 1, 2],
            "items": [["A", "B"], ["A"], ["B", "NEW"]],
        }
    )
    rules = pl.DataFrame(
        {
            "antecedent": [["A"], ["B"]],
            "consequent": ["B", "A"],
            "confidence": [2 / 3, 1.0],
            "lift": [1.0, 1.0],
        }
    )
    out = evaluate.score_period(train, scored, {"rules": rules}, start, cfg)
    assert out["invoice"].to_list() == ["s1", "s3"]  # the single-item basket isn't scored
    s1 = out.row(0, named=True)
    assert s1["rules@1"] == 1.0  # hide A: B -> A; hide B: A -> B
    # best-sellers: A (3), then B, C, D (2 each, by code); hiding either item of s1
    # leaves the other as the query, so the hidden one tops the list
    assert s1["popularity@1"] == 1.0
    s3 = out.row(1, named=True)
    # s3 = B + NEW: hiding B leaves list A, B, ... (B second); hiding NEW is a miss
    assert (s3["popularity@1"], s3["popularity@3"]) == (0.0, 0.5)
    assert s3["new_item_share"] == 0.5 and s3["n_new"] == 1
    assert s3["n_all_new_queries"] == 1  # hiding B leaves only NEW
    # recent window [start - 90 days, start): 2011-06-03 is inside, 2011-06-02 isn't
    assert s3["recent@1"] == 0.0  # B isn't in the recent baskets at all
    assert s1["variant_share"] == 0.0
    pooled = evaluate.pooled_shares(out)
    assert pooled["new_item_share_pooled"] == pytest.approx(1 / 4)


def test_recent_window_boundary() -> None:
    cfg = config.load()
    start = _day("2011-09-01")
    assert start - timedelta(days=cfg.evaluate.recent_days) == _day("2011-06-03")
    train = pl.DataFrame(
        {"day": [_day("2011-06-02"), _day("2011-06-03")], "items": [["X", "Y"], ["Y", "Z"]]}
    )
    scored = pl.DataFrame(
        {
            "invoice": ["s"],
            "day": [start],
            "customer": ["1"],
            "bulk": [False],
            "n_items": [2],
            "items": [["Y", "Z"]],
        }
    )
    out = evaluate.score_period(train, scored, {}, start, cfg).row(0, named=True)
    # recent counts only 2011-06-03: Y and Z; hiding Y, Z is in the query, so Y is first
    assert out["recent@1"] == 1.0


def test_stability_counts_rules_found_again() -> None:
    cfg = config.load()
    rows = []
    for which, pairs in (("early", [("A", "B"), ("B", "C")]), ("late", [("A", "B"), ("C", "D")])):
        for a, y in pairs:
            rows.append(
                {"set": which, "min_support": 0.01, "antecedent": [a], "consequent": y}
                | {"confidence": 0.5, "q": 0.0}
            )
    got = evaluate.stability(pl.DataFrame(rows), 0.01, 0.2, cfg)
    assert got["early_found_again"] == 1
    assert got["early_found_again_share"] == pytest.approx(0.5)
    assert got["jaccard"] == pytest.approx(1 / 3)


def test_by_month_averages_baskets() -> None:
    cfg = config.load()
    cols = {f"{m}@5": [0.0, 1.0, 0.5] for m in evaluate.METHODS}
    scores = pl.DataFrame(
        {"day": [_day("2011-09-02"), _day("2011-09-30"), _day("2011-10-01")], **cols}
    )
    t = evaluate.by_month(scores, cfg)
    assert t["baskets"].to_list() == [2, 1]
    assert t["rules_fill"].to_list() == [0.5, 0.5]


def test_variants_share_a_five_digit_stem() -> None:
    cfg = config.load()
    start = _day("2011-09-01")
    train = pl.DataFrame(
        {"day": [_day("2011-01-01")] * 3, "items": [["22423A", "22423B"], ["22423A"], ["85123"]]}
    )
    scored = pl.DataFrame(
        {
            "invoice": ["s"],
            "day": [start],
            "customer": ["1"],
            "bulk": [False],
            "n_items": [3],
            "items": [["22423A", "22423B", "85123"]],
        }
    )
    out = evaluate.score_period(train, scored, {}, start, cfg).row(0, named=True)
    assert out["variant_share"] == pytest.approx(2 / 3)
    # hiding 22423B: 22423A in the query points at it; a hit that is also a variant
    assert out["bought_with_max_variant@5"] <= out["bought_with_max@5"]
    assert out["bought_with_max_variant@5"] == pytest.approx(2 / 3)
