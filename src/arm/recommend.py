"""Leave-one-out scoring of recommenders (docs/analysis_plan.md, section 6).

For every basket with 2+ distinct items, each item is hidden in turn and the
rest is the query. A method returns up to k items not in the query; it's a hit
if the hidden item is among them. Rather than build every list, each method
works out the hidden item's position in the list it would return, so all k
are scored at once. `tests/test_recommend.py` checks every method against a
version that builds the lists one by one.

Methods (all built from the training baskets only):

- popularity: items in the most training baskets (ties: code order);
- recent: the same, counting only baskets in the `recent_days` before the
  scored period;
- bought_with: score(j) = sum over query items q of count(q, j) / count(q);
  ties, including the many zeros, go to the more popular item;
- rules: items y of rules X -> y with X inside the query and y not in it,
  ranked by the highest confidence, then lift, then popularity, of the rules
  that fire for y; may list fewer than k items;
- rules_fill: the rules' list, then popularity for the remaining places.

Added after the test (deviation 4), descriptive only:

- bought_with_max: score(j) = the highest count(q, j) / count(q) over query
  items q; ties go to the more popular item. A one-item rule list with no
  thresholds and no significance test.

Items never sold in training can't be suggested, so hiding one is always a miss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse

NONE = np.iinfo(np.int64).max  # "no rule fires" / "not ranked"; never added to
# Absolute tolerance for equal bought-with scores: sums of at most ~1,000 shares
# in [0, 1], far coarser than this.
EPS = 1e-12


@dataclass(frozen=True)
class Training:
    """Items seen in training, their popularity order, and the co-occurrence counts."""

    items: list[str]
    index: dict[str, int]
    rank: np.ndarray  # 0 = most popular; by basket count, then code
    pair: sparse.csr_array  # count(q, j) / count(q), zero diagonal

    @property
    def n(self) -> int:
        return len(self.items)


def popularity_rank(counts: np.ndarray, codes: list[str]) -> np.ndarray:
    """Rank 0 for the item in most baskets; ties go to the lower code."""
    order = sorted(range(len(codes)), key=lambda i: (-int(counts[i]), codes[i]))
    rank = np.empty(len(codes), dtype=np.int64)
    rank[order] = np.arange(len(codes))
    return rank


def training(items: pl.Series) -> Training:
    lists = [sorted(set(b)) for b in items.to_list()]
    codes = sorted({c for b in lists for c in b})
    index = {c: i for i, c in enumerate(codes)}
    rows = np.repeat(np.arange(len(lists)), [len(b) for b in lists])
    cols = np.fromiter((index[c] for b in lists for c in b), dtype=np.int64)
    x = sparse.csr_array(
        (np.ones(len(cols), dtype=np.float64), (rows, cols)), shape=(len(lists), len(codes))
    )
    co = sparse.csr_array(x.T @ x)
    counts = co.diagonal()
    co.setdiag(0)
    co.eliminate_zeros()
    pair = sparse.csr_array(sparse.diags(1.0 / np.maximum(counts, 1)) @ co)
    return Training(codes, index, popularity_rank(counts, codes), pair)


def recent_rank(tr: Training, recent: pl.Series) -> np.ndarray:
    """Popularity order over the recent baskets, for training items; NONE if absent."""
    counts = np.zeros(tr.n, dtype=np.int64)
    for basket in recent.to_list():
        for c in set(basket):
            if c in tr.index:
                counts[tr.index[c]] += 1
    present = np.flatnonzero(counts > 0)
    rank = np.full(tr.n, NONE, dtype=np.int64)
    sub = popularity_rank(counts[present], [tr.items[i] for i in present])
    rank[present] = sub
    return rank


@dataclass(frozen=True)
class Rules:
    """Rules as item indices: antecedent a1 (and a2, or -1), consequent y, and a
    dense ranking key (0 best) over (confidence desc, lift desc, popularity of y)."""

    a1: np.ndarray
    a2: np.ndarray
    y: np.ndarray
    key: np.ndarray
    indptr: np.ndarray  # rules are sorted by a1; rules of item i are indptr[i]:indptr[i+1]


def prepare(rules: pl.DataFrame, tr: Training) -> Rules:
    """Rules whose items were all seen in training (always true for rules mined on it)."""
    ant = rules["antecedent"].to_list()
    a1 = np.array([tr.index[a[0]] for a in ant], dtype=np.int64)
    a2 = np.array([tr.index[a[1]] if len(a) > 1 else -1 for a in ant], dtype=np.int64)
    y = np.array([tr.index[c] for c in rules["consequent"].to_list()], dtype=np.int64)
    conf = rules["confidence"].to_numpy()
    lift = rules["lift"].to_numpy()
    if len(y):
        triple = np.stack([-conf, -lift, tr.rank[y].astype(float)])
        _, key = np.unique(triple, axis=1, return_inverse=True)
        key = key.ravel().astype(np.int64)
    else:
        key = np.array([], dtype=np.int64)
    order = np.argsort(a1, kind="stable")
    a1, a2, y, key = a1[order], a2[order], y[order], key[order]
    indptr = np.searchsorted(a1, np.arange(tr.n + 1))
    return Rules(a1, a2, y, key, indptr)


@dataclass(frozen=True)
class Positions:
    """Per hidden item: where it lands in each method's list (NONE if not listed),
    and whether the method itself suggested anything for that query."""

    popularity: np.ndarray
    recent: np.ndarray
    bought_with: np.ndarray
    bought_with_covered: np.ndarray


def _segments(sorted_ids: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])


def baseline_positions(
    hidden: np.ndarray, basket: np.ndarray, tr: Training, recent: np.ndarray
) -> Positions:
    """Positions for popularity, recent and bought-with. `hidden` holds the basket's
    item indices (-1 if unseen); `basket` the seen ones, distinct."""
    seen = hidden >= 0
    h = np.where(seen, hidden, 0)
    out = {}
    for name, rank in (("popularity", tr.rank), ("recent", recent)):
        r_b = np.sort(rank[basket])
        r_h = rank[h]
        ok = seen & (r_h != NONE)
        above = np.searchsorted(r_b, r_h, side="left")  # basket items more popular than h
        out[name] = np.where(ok, r_h - above, NONE)

    in_b = np.zeros(tr.n, dtype=bool)
    in_b[basket] = True
    rows = tr.pair[basket].toarray() if len(basket) else np.zeros((0, tr.n))
    total = rows.sum(axis=0)
    row_of = {int(b): i for i, b in enumerate(basket)}
    outside = ~in_b
    pos = np.full(len(hidden), NONE, dtype=np.int64)
    covered = np.zeros(len(hidden), dtype=bool)
    out_total = total[outside]
    out_rank = tr.rank[outside]
    for i, item in enumerate(hidden):
        own_row = rows[row_of[int(item)]] if item >= 0 else np.zeros(tr.n)
        score = out_total - own_row[outside]
        covered[i] = bool((score > EPS).any())
        if item < 0:
            continue
        own = total[item]  # the diagonal is 0, so hiding h doesn't change its own score
        better = (score > own + EPS) | ((np.abs(score - own) <= EPS) & (out_rank < tr.rank[item]))
        pos[i] = int(better.sum())
    return Positions(out["popularity"], out["recent"], pos, covered)


def max_pair_positions(hidden: np.ndarray, basket: np.ndarray, tr: Training) -> np.ndarray:
    """Positions for bought_with_max. Hiding h removes h's row from the maximum, so each
    column keeps its best and second-best row; ties go to the more popular item."""
    pos = np.full(len(hidden), NONE, dtype=np.int64)
    in_b = np.zeros(tr.n, dtype=bool)
    in_b[basket] = True
    outside = ~in_b
    if len(basket):
        rows = tr.pair[basket].toarray()
        top_row = rows.argmax(axis=0)
        top = rows.max(axis=0)
        second = np.sort(rows, axis=0)[-2] if len(basket) > 1 else np.zeros(tr.n)
    else:
        top_row = np.full(tr.n, -1)
        top = second = np.zeros(tr.n)
    row_of = {int(b): i for i, b in enumerate(basket)}
    out_rank = tr.rank[outside]
    for i, item in enumerate(hidden):
        if item < 0:
            continue
        r = row_of[int(item)]
        score = np.where(top_row == r, second, top)
        own = score[item]
        s = score[outside]
        better = (s > own + EPS) | ((np.abs(s - own) <= EPS) & (out_rank < tr.rank[item]))
        pos[i] = int(better.sum())
    return pos


@dataclass(frozen=True)
class RulePositions:
    """Per hidden item: its place in the rules' own list (NONE if no rule names it),
    the list's length, and its place in the best-seller fill (NONE if not reached)."""

    rules: np.ndarray
    length: np.ndarray
    fill: np.ndarray


def rule_positions(
    hidden: np.ndarray, basket: np.ndarray, tr: Training, rs: Rules
) -> RulePositions:
    """Where each hidden item lands in the rules' list and in the best-seller fill.

    For a hidden item h, the query is the basket without h. Items outside the
    basket are ranked by the best key among their rules whose antecedent lies in
    the query. Computed once for the whole basket, each item's best key changes
    for h only if h is in the antecedent of that item's best rule; then its key
    becomes `alt`, the best key among its rules without h (NONE if none is left).
    So h's position = (outside items whose basket-wide best key beats h's own key)
    + (for items whose best rule needs h: [alt beats h] - [best beats h]). The
    list's length and the fill position use the same correction for items that
    lose every rule when h is hidden.
    """
    seen = hidden >= 0
    in_b = np.zeros(tr.n, dtype=bool)
    in_b[basket] = True
    # rules whose antecedent is inside the basket
    starts, ends = rs.indptr[basket], rs.indptr[basket + 1]
    lengths = ends - starts
    idx = np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
    a2 = rs.a2[idx]
    idx = idx[(a2 < 0) | in_b[np.maximum(a2, 0)]]
    y, key, a1, a2 = rs.y[idx], rs.key[idx], rs.a1[idx], rs.a2[idx]

    # the hidden item's own best rule: its antecedent can't contain it (y is never in X)
    own_key = np.full(tr.n, NONE, dtype=np.int64)
    mine = in_b[y]
    np.minimum.at(own_key, y[mine], key[mine])

    # rules for items outside the basket, grouped by item, best first
    o = ~mine
    y, key, a1, a2 = y[o], key[o], a1[o], a2[o]
    order = np.lexsort((key, y))
    y, key, a1, a2 = y[order], key[order], a1[order], a2[order]
    seg = _segments(y) if len(y) else np.array([], dtype=np.int64)
    seg_y = y[seg]
    best = key[seg]
    seg_id = np.repeat(np.arange(len(seg)), np.diff(np.r_[seg, len(y)]))

    # hiding h removes the rules whose antecedent holds h; only the best rule's
    # antecedent items (at most two per item) can change an item's best key
    rows_h, rows_best, rows_alt, rows_y = [], [], [], []
    for col in (a1, a2):
        blocker = col[seg]
        has = blocker >= 0
        contains = (a1 == blocker[seg_id]) | (a2 == blocker[seg_id])
        alt = np.minimum.reduceat(np.where(contains, NONE, key), seg) if len(seg) else best
        rows_h.append(blocker[has])
        rows_best.append(best[has])
        rows_alt.append(alt[has])
        rows_y.append(seg_y[has])
    rh, rbest, ralt, ry = (np.concatenate(v) for v in (rows_h, rows_best, rows_alt, rows_y))

    sorted_best = np.sort(best)
    sorted_pop = np.sort(tr.rank[seg_y])
    h = np.where(seen, hidden, 0)
    k_h = np.where(seen, own_key[h], NONE)
    better = np.searchsorted(sorted_best, k_h, side="left")
    # per affected (item, hidden) row: does hiding h change whether the item beats h?
    k_row = own_key[rh]
    delta = (ralt < k_row).astype(np.int64) - (rbest < k_row).astype(np.int64)
    lost = (ralt == NONE).astype(np.int64)
    lost_above = ((ralt == NONE) & (tr.rank[ry] < tr.rank[rh])).astype(np.int64)
    corr, gone, gone_above = (np.zeros(tr.n, dtype=np.int64) for _ in range(3))
    np.add.at(corr, rh, delta)
    np.add.at(gone, rh, lost)
    np.add.at(gone_above, rh, lost_above)

    rules_pos = np.where(k_h != NONE, better + corr[h], NONE)
    length = len(seg) - np.where(seen, gone[h], 0)
    length = length + (k_h != NONE)
    # fill: best-sellers not in the query and not already listed by the rules
    r_h = tr.rank[h]
    basket_above = np.searchsorted(np.sort(tr.rank[basket]), r_h, side="left")
    listed_above = np.searchsorted(sorted_pop, r_h, side="left") - gone_above[h]
    fill = np.where(seen & (k_h == NONE), length + (r_h - basket_above - listed_above), NONE)
    return RulePositions(np.where(seen, rules_pos, NONE), length, fill)


def hits(position: np.ndarray, k: int) -> np.ndarray:
    return position < k


def fill_position(rp: RulePositions) -> np.ndarray:
    """Place in the rules-then-best-sellers list."""
    return np.where(rp.rules != NONE, rp.rules, rp.fill)
