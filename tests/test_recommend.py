"""The fast position arithmetic in arm.recommend against lists built one by one."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from arm import mine, recommend

NONE = recommend.NONE


def _baskets(seed: int, n: int, items: int = 14) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    p = np.linspace(0.05, 0.45, items)
    out = []
    for _ in range(n):
        chosen = {f"I{j:02d}" for j in range(items) if rng.random() < p[j]}
        if "I02" in chosen and rng.random() < 0.8:
            chosen.add("I09")
        if {"I04", "I05"} <= chosen and rng.random() < 0.8:
            chosen.add("I01")
        out.append(sorted(chosen) or ["I13"])
    return out


def _lists(
    query: set[str], train: list[list[str]], recent_baskets: list[list[str]], rules: pl.DataFrame
) -> dict[str, list[str]]:
    """Every method's full ranked list for one query, built naively from the baskets
    (nothing reused from arm.recommend)."""
    count: dict[str, int] = {}
    together: dict[tuple[str, str], int] = {}
    for b in train:
        for c in set(b):
            count[c] = count.get(c, 0) + 1
            for d in set(b) - {c}:
                together[(c, d)] = together.get((c, d), 0) + 1
    recent_count: dict[str, int] = {}
    for b in recent_baskets:
        for c in set(b):
            recent_count[c] = recent_count.get(c, 0) + 1
    order = sorted(count, key=lambda c: (-count[c], c))
    rank = {c: i for i, c in enumerate(order)}
    pop = [c for c in order if c not in query]
    rec = sorted([c for c in pop if c in recent_count], key=lambda c: (-recent_count[c], c))
    score = {c: sum(together.get((q, c), 0) / count[q] for q in query if q in count) for c in pop}
    bought = sorted(pop, key=lambda c: (-round(score[c], 12), rank[c]))
    top = {
        c: max((together.get((q, c), 0) / count[q] for q in query if q in count), default=0.0)
        for c in pop
    }
    bought_max = sorted(pop, key=lambda c: (-round(top[c], 12), rank[c]))
    best: dict[str, tuple[float, float]] = {}
    for r in rules.iter_rows(named=True):
        if set(r["antecedent"]) <= query and r["consequent"] not in query:
            key = (r["confidence"], r["lift"])
            y = r["consequent"]
            if y not in best or key > best[y]:
                best[y] = key
    ruled = sorted(best, key=lambda c: (-best[c][0], -best[c][1], rank[c]))
    fill = ruled + [c for c in pop if c not in best]
    return {
        "popularity": pop,
        "recent": rec,
        "bought_with": bought,
        "bought_with_max": bought_max,
        "rules": ruled,
        "fill": fill,
    }


def _position(lst: list[str], item: str) -> int:
    return lst.index(item) if item in lst else NONE


@pytest.mark.parametrize(
    ("seed", "support", "conf"), [(1, 0.05, 0.1), (2, 0.08, 0.3), (3, 0.03, 0.5)]
)
def test_positions_match_lists_built_one_by_one(seed: int, support: float, conf: float) -> None:
    train = _baskets(seed, 250)
    tr = recommend.training(pl.Series(train))
    found, _ = mine.mine(pl.Series(train), support, 3)
    rules = found.filter(pl.col("confidence") >= conf)
    rs = recommend.prepare(rules, tr)
    recent = recommend.recent_rank(tr, pl.Series(train[-60:]))
    scored = [*_baskets(seed + 100, 80), ["I00", "NEW1"], ["NEW1", "NEW2"], ["I03", "I07", "NEW3"]]
    checked = 0
    for items in scored:
        hidden = np.array([tr.index.get(c, -1) for c in items], dtype=np.int64)
        basket = np.unique(hidden[hidden >= 0])
        pos = recommend.baseline_positions(hidden, basket, tr, recent)
        rp = recommend.rule_positions(hidden, basket, tr, rs)
        fill = recommend.fill_position(rp)
        top = recommend.max_pair_positions(hidden, basket, tr)
        for i, h in enumerate(items):
            lists = _lists(set(items) - {h}, train, train[-60:], rules)
            assert pos.popularity[i] == _position(lists["popularity"], h)
            assert pos.recent[i] == _position(lists["recent"], h)
            assert pos.bought_with[i] == _position(lists["bought_with"], h), (items, h)
            assert top[i] == _position(lists["bought_with_max"], h), (items, h)
            assert rp.rules[i] == _position(lists["rules"], h), (items, h)
            assert rp.length[i] == len(lists["rules"]), (items, h)
            assert fill[i] == _position(lists["fill"], h), (items, h)
            checked += 1
    assert checked > 250


def test_a_planted_rule_finds_its_item() -> None:
    train = [["A", "B"]] * 8 + [["A", "C"]] * 2 + [["D"]] * 5
    tr = recommend.training(pl.Series(train))
    found, _ = mine.mine(pl.Series(train), 0.1, 2)
    rs = recommend.prepare(found, tr)
    hidden = np.array([tr.index["A"], tr.index["B"]])
    rp = recommend.rule_positions(hidden, np.sort(hidden), tr, rs)
    assert rp.rules.tolist() == [0, 0]  # B -> A (confidence 1) and A -> B (0.8) are on top


def test_bought_with_max_uses_the_second_best_row_when_the_best_is_hidden() -> None:
    # P(C|A) = P(C|B) = 1, so A and B tie for C's top score
    train = [["A", "C"], ["B", "C"], ["D"], ["D"], ["D"]]
    tr = recommend.training(pl.Series(train))
    basket = np.array(sorted(tr.index[c] for c in ("A", "B", "C")))
    hidden = np.array([tr.index[c] for c in ("A", "B", "C")])
    pos = recommend.max_pair_positions(hidden, basket, tr)
    assert pos[2] == 0  # hiding C: A and B both point at it with share 1
    # hiding A: query {B, C}; P(A|C) = 0.5 is the highest score left, so A is first
    assert pos[0] == 0
