from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import fisher_exact

from arm import config, mine

# five baskets, worked by hand below
SMALL = pl.Series(
    "items",
    [["A", "B", "C"], ["A", "B"], ["A", "C"], ["B", "C", "D"], ["A", "B", "C"]],
)


def _random_baskets(seed: int, n: int = 300, items: int = 12) -> pl.Series:
    rng = np.random.default_rng(seed)
    p = np.linspace(0.05, 0.5, items)
    out = []
    for _ in range(n):
        chosen = [f"I{j:02d}" for j in range(items) if rng.random() < p[j]]
        # a planted pair, so some rules are strong
        if "I03" in chosen and rng.random() < 0.7:
            chosen.append("I07")
        out.append(sorted(set(chosen)) or ["I00"])
    return pl.Series("items", out)


def _rule(r: pl.DataFrame, ant: list[str], con: str) -> dict[str, Any]:
    row = r.filter((pl.col("antecedent") == ant) & (pl.col("consequent") == con))
    assert row.height == 1, (ant, con)
    return row.row(0, named=True)


def test_a_hand_worked_example() -> None:
    r, n = mine.mine(SMALL, 0.4, 3)  # at least 2 of 5 baskets
    assert n["frequent_items"] == 3  # A 4, B 4, C 4; D 1
    assert n["frequent_pairs"] == 3  # AB 3, AC 3, BC 3
    assert n["frequent_triples"] == 1  # ABC 2
    assert n["rules"] == 9
    ab = _rule(r, ["A"], "B")
    assert (ab["n_x"], ab["n_y"], ab["n_xy"]) == (4, 4, 3)
    assert ab["support"] == pytest.approx(3 / 5)
    assert ab["confidence"] == pytest.approx(3 / 4)
    assert ab["lift"] == pytest.approx((3 / 4) / (4 / 5))
    assert ab["leverage"] == pytest.approx(3 / 5 - (4 / 5) ** 2)
    assert ab["conviction"] == pytest.approx((1 - 4 / 5) / (1 - 3 / 4))
    abc = _rule(r, ["A", "B"], "C")
    assert (abc["n_x"], abc["n_xy"], abc["confidence"]) == (3, 2, pytest.approx(2 / 3))


def test_the_fisher_p_value_matches_scipy() -> None:
    r, _ = mine.mine(_random_baskets(1), 0.05, 3)
    assert (r["antecedent"].list.len() == 2).sum() >= 10
    for row in r.sample(30, seed=1).iter_rows(named=True):
        n = 300
        table = [
            [row["n_xy"], row["n_x"] - row["n_xy"]],
            [row["n_y"] - row["n_xy"], n - row["n_x"] - row["n_y"] + row["n_xy"]],
        ]
        want = fisher_exact(table, alternative="greater")[1]
        assert row["p"] == pytest.approx(want, rel=1e-9)
        assert np.exp(row["log_p"]) == pytest.approx(want, rel=1e-9)


def test_q_values_come_from_every_rule_before_the_confidence_cut() -> None:
    r, _ = mine.mine(_random_baskets(6), 0.03, 3)
    assert r["q"].to_list() == pytest.approx(mine.bh(r["p"].to_numpy()).tolist())
    cfg = config.load().with_overrides("mine", min_confidences=[0.5], confidence_2020=0.6)
    days = pl.date_range(pl.date(2009, 12, 1), pl.date(2011, 12, 9), "3d", eager=True)
    baskets = pl.DataFrame({"day": days, "items": _random_baskets(6, n=len(days)).to_list()})
    tables, _ = mine.run(baskets, cfg)
    saved = mine.select(tables["rules"], "final_train", 0.02, 0.5, fdr=None, floor=0.5)
    period = cfg.split.periods()["final_train"]
    items = baskets.filter((pl.col("day") >= period[0]) & (pl.col("day") < period[1]))["items"]
    full, _ = mine.mine(items, 0.02, cfg.mine.max_len)
    want = full.filter(pl.col("confidence") >= 0.5).select("consequent", "q")
    assert saved.select("consequent", "q").equals(want)


def test_conviction_is_null_when_confidence_is_one() -> None:
    r, _ = mine.mine(pl.Series([["A", "B"], ["A", "B"], ["B"], ["C"]]), 0.5, 2)
    ab = _rule(r, ["A"], "B")
    assert ab["confidence"] == 1.0
    assert ab["conviction"] is None


def test_equal_rules_come_out_in_one_order() -> None:
    baskets = pl.Series([["A", "B", "C", "D"]] * 3 + [["E"]])
    r, _ = mine.mine(baskets, 0.5, 2)
    keys = [(row["consequent"], row["antecedent"][0]) for row in r.iter_rows(named=True)]
    assert keys == sorted(keys)


def test_nothing_to_mine_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="no baskets"):
        mine.mine(pl.Series("items", [], dtype=pl.List(pl.String)), 0.01, 3)


def test_benjamini_hochberg_by_hand() -> None:
    q = mine.bh(np.array([0.01, 0.04, 0.03, 0.2]))
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert mine.bh(np.array([])).size == 0


def test_min_count_is_exact_at_the_edges() -> None:
    assert mine.min_count(1000, 0.002) == 2
    assert mine.min_count(27810, 0.002) == 56  # 55.62 rounds up
    assert mine.min_count(100, 0.07) == 7  # 0.07 * 100 is 7.000000000000001 in floats
    assert mine.min_count(5, 0.01) == 1


@pytest.mark.parametrize("seed", [2, 3])
def test_itemset_counts_match_brute_force(seed: int) -> None:
    baskets = _random_baskets(seed)
    sets = [set(b) for b in baskets.to_list()]
    b = mine.encode(baskets)
    got = {
        tuple(b.items[int(i)] for i in key if i is not None): c
        for *key, c in mine.itemsets(b, 0.04, 3).iter_rows()
    }
    need = mine.min_count(len(sets), 0.04)
    want = {}
    for k in (1, 2, 3):
        for combo in itertools.combinations(sorted(b.items), k):
            c = sum(set(combo) <= s for s in sets)
            if c >= need:
                want[combo] = c
    assert got == want


def test_rules_match_mlxtend() -> None:
    pd = pytest.importorskip("pandas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mlxtend.frequent_patterns import (  # type: ignore[import-untyped]
            apriori,
            association_rules,
        )
        from mlxtend.preprocessing import TransactionEncoder  # type: ignore[import-untyped]

    baskets = _random_baskets(4)
    lists = baskets.to_list()
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(lists).transform(lists), columns=te.columns_)
    frequent = apriori(onehot, min_support=0.05, use_colnames=True, max_len=3)
    theirs = association_rules(frequent, metric="confidence", min_threshold=0.0)
    theirs = theirs[theirs["consequents"].map(len) == 1]
    ours, n = mine.mine(baskets, 0.05, 3)
    assert n["frequent_items"] + n["frequent_pairs"] + n["frequent_triples"] == len(frequent)
    assert len(theirs) == ours.height
    for row in theirs.itertuples():
        mine_row = _rule(ours, sorted(row.antecedents), next(iter(row.consequents)))
        assert mine_row["support"] == pytest.approx(row.support)
        assert mine_row["confidence"] == pytest.approx(row.confidence)
        assert mine_row["lift"] == pytest.approx(row.lift)
        assert mine_row["leverage"] == pytest.approx(row.leverage)
        if mine_row["conviction"] is not None:
            assert mine_row["conviction"] == pytest.approx(row.conviction)


def test_the_stage_mines_every_set_and_threshold() -> None:
    cfg = config.load()
    days = pl.date_range(pl.date(2009, 12, 1), pl.date(2011, 12, 9), "3d", eager=True)
    items = _random_baskets(5, n=len(days)).to_list()
    baskets = pl.DataFrame({"day": days, "items": items})
    tables, facts = mine.run(baskets, cfg)
    assert set(tables["counts"]["set"]) == {"dev_train", "final_train", "early", "late"}
    sweep = tables["sweep"]
    assert sweep.height == 4 * len(cfg.mine.min_supports) * len(
        {*cfg.mine.min_confidences, cfg.mine.confidence_2020}
    )
    assert (sweep["rules_kept"] <= sweep["rules_confidence_only"]).all()
    assert (tables["rules"]["confidence"] >= mine.lowest_confidence(cfg)).all()
    floor = facts["saved_confidence_floor"]
    kept = mine.select(tables["rules"], "dev_train", 0.02, 0.3, fdr=cfg.mine.fdr, floor=floor)
    assert (kept["q"] <= cfg.mine.fdr).all() and (kept["confidence"] >= 0.3).all()
    assert facts["fdr"] == cfg.mine.fdr
    with pytest.raises(ValueError, match="below the saved floor"):
        mine.select(tables["rules"], "dev_train", 0.02, 0.05, fdr=None, floor=floor)
    with pytest.raises(ValueError, match="no rules were mined"):
        mine.select(tables["rules"], "dev_train", 0.03, 0.3, fdr=None, floor=floor)
    with pytest.raises(ValueError, match="no rules were mined"):
        mine.select(tables["rules"], "test", 0.02, 0.3, fdr=None, floor=floor)
