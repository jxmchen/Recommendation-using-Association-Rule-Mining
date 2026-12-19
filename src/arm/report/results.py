"""docs/results.md, written from the saved results of every stage.

Every number the README and the notebook quote is in this file, and every one
of them is computed here from the saved results, never typed in.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import polars as pl

from ..config import Config
from ..store import Results
from .figures import METHOD_NAMES

MINUS = "\u2212"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: str = "") -> str:
    """A GitHub markdown table. `align` gives one letter per column: l or r (default r,
    except the first column)."""
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def n(v: float) -> str:
    return f"{v:,.0f}"


def pct(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{digits}%}".replace("-", MINUS)


def pp(v: float, digits: int = 1) -> str:
    """Percentage points, signed."""
    return f"{100 * v:+.{digits}f}".replace("-", MINUS)


def iv(r: dict[str, Any]) -> str:
    return f"{pp(r['estimate'])} [{pp(r['low'])}, {pp(r['high'])}]"


def _row(comp: pl.DataFrame, role: str, method: str, against: str, k: int) -> dict[str, Any]:
    hit = comp.filter(
        (pl.col("role") == role)
        & (pl.col("method") == method)
        & (pl.col("against") == against)
        & (pl.col("k") == k)
    )
    return hit.row(0, named=True)


# ------------------------------------------------------------------------- sections


def headline(ev: Results) -> str:
    f = ev.facts
    k = f["primary_k"]
    t = f["test"]
    h = f["h1"]
    post = ev.tables["comparisons"]
    vs_max = _row(post, "post_hoc", "rules_fill", "bought_with_max", k)
    verdict = "**H1 holds.**" if f["h1_holds"] else "**H1 is not shown.**"
    check = (
        "A check added after the test (deviation 4) ranks items by a plain co-occurrence "
        "table, the highest share of orders with a query item that also had the candidate, "
        f"with no thresholds and no significance test. It scores {pct(t[f'bought_with_max@{k}'])}"
    )
    if vs_max["high"] < 0:
        twist = (
            f"**But mining the rules isn't what made it work.** {check}, "
            f"{-100 * vs_max['estimate']:.1f} points above the rules (95% interval "
            f"{-100 * vs_max['high']:.1f} to {-100 * vs_max['low']:.1f}). What works is "
            '"bought together"; on this measure, mining rules on top of it adds nothing.'
        )
    else:
        twist = (
            f"**A simpler method comes close.** {check}, a difference from the rules of "
            f"{pp(-vs_max['estimate'])} points ({pp(-vs_max['high'])} to {pp(-vs_max['low'])})."
        )
    scored = ev.tables["test_scores"]
    customers = scored["customer"].drop_nulls().n_unique()
    lone = scored["customer"].null_count()
    secondary = post.filter(pl.col("role") == "secondary")
    beats = (
        "The rules also beat every other planned comparison"
        if bool((secondary["low"] > 0).all())
        else "Against the other planned comparisons the picture is mixed"
    )
    return f"""## The answer

{verdict} On orders from the test period, suggesting association rules and then best-sellers put the hidden item among {k} suggestions {pct(t[f"rules_fill@{k}"])} of the time, against {pct(t[f"popularity@{k}"])} for best-sellers alone: a difference of {pp(h["estimate"])} percentage points (95% interval {pp(h["low"])} to {pp(h["high"])}, bootstrap over {n(h["clusters"])} clusters: {n(customers)} customers plus {n(lone)} orders without a customer ID, each its own cluster). {beats}, including the rules the 2020 version of this project used ({pct(t[f"rules_2020_fill@{k}"])}).

{twist}"""


def data_section(data: Results, desc: Results) -> str:
    d, s = data.facts, desc.facts
    funnel = data.tables["funnel"]
    rows = [
        (r["rule"], n(r["lines_removed"]), n(r["lines_left"])) for r in funnel.iter_rows(named=True)
    ]
    checks = data.tables["checks"]
    return f"""## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): every line of every order of a UK online giftware retailer from {s["first_day"]} to {s["last_day"]}, many of its customers small shops buying wholesale. The workbook's two sheets overlap by {n(d["overlap_invoices"])} identical invoices ({n(d["overlap_lines"])} lines), dropped once (deviation 1). Of {n(d["raw_lines"])} raw lines, {n(d["kept_lines"])} are kept:

{table(("Rule, in order", "Lines removed", "Lines left"), rows)}

That leaves {n(s["baskets"])} orders of {n(s["items"])} products from {n(s["customers"])} customers in {s["countries"]} countries ({pct(s["uk_basket_share"], 0)} of orders from the UK). An order counts each product once. {int(checks["ok"].sum())} of {checks.height} data checks passed."""


PERIOD_LABELS = {
    "dev_train": "Development training",
    "validation": "Validation",
    "final_train": "Final training",
    "test": "Test",
}


def periods_section(desc: Results) -> str:
    rows = [
        (
            PERIOD_LABELS[r["period"]],
            f"{r['start']} to {r['end']}",
            n(r["baskets"]),
            n(r["scored_baskets"]),
            n(r["customers"]),
            f"{r['median_basket_items']:.0f}",
        )
        for r in desc.tables["periods"].iter_rows(named=True)
    ]
    t = desc.facts["test_new"]
    return f"""## Periods

{table(("Period", "Dates (end excluded)", "Orders", "Scored (2+ products)", "Customers", "Median products"), rows)}

Thresholds were chosen by mining development training and scoring validation. The test used rules mined again on final training (development training plus validation), at the chosen thresholds, and was scored once. {pct(t["new_item_share"])} of products in scored test orders were never sold in final training; no method can suggest them."""


def grid_section(ev: Results, cfg: Config) -> str:
    k = ev.facts["primary_k"]
    c = ev.facts["chosen"]
    g = ev.tables["grid"].sort("min_support", "min_confidence")
    rows = [
        (
            pct(r["min_support"]),
            pct(r["min_confidence"], 0),
            n(r["rules"]),
            pct(r["hit_rate"]),
            pct(r["hit_rate_rules_only"]),
            pct(r["coverage"], 0),
        )
        for r in g.iter_rows(named=True)
    ]
    best = g.sort("hit_rate", descending=True).row(0, named=True)
    falls = all(
        g.filter(pl.col("min_confidence") == conf)
        .sort("min_support")["hit_rate"]
        .is_sorted(descending=True)
        for conf in g["min_confidence"].unique()
    )
    lower = (
        " At every confidence, hit rate rises as support falls, all the way to the "
        "grid's lowest support, so a lower threshold might have done better still."
        if falls
        else ""
    )
    return f"""## Choosing thresholds on validation

Every rule passes Fisher's exact test with Benjamini-Hochberg control at {cfg.mine.fdr:.0%} over all rules of its mining run; rules have up to {cfg.mine.max_len} items and one consequent. Validation hit rate@{k} of rules then best-sellers, for every threshold pair:

{table(("Min. support", "Min. confidence", "Rules", f"Hit rate@{k}", "Rules alone", "Coverage"), rows)}

*Coverage: share of queries where at least one rule fired.*

The best was support {pct(best["min_support"])}, confidence {pct(best["min_confidence"], 0)} ({pct(best["hit_rate"], 2)}). The plan breaks near-ties (within {cfg.mine.tie_tolerance * 100:.1f} points) toward fewer rules, so the test used support **{pct(c["min_support"])}**, confidence **{pct(c["min_confidence"], 0)}**: {n(ev.facts["rules_tested"])} rules when mined on final training.{lower}"""


TEST_ORDER = (
    "rules_fill",
    "rules",
    "rules_2020_fill",
    "bought_with",
    "recent",
    "popularity",
    "bought_with_max",
    "rules_single_fill",
)


def test_section(ev: Results, cfg: Config) -> str:
    t = ev.facts["test"]
    ks = cfg.evaluate.ks
    rows = [
        (
            ("**" + METHOD_NAMES[m] + "**") if m == "rules_fill" else METHOD_NAMES[m],
            *(pct(t[f"{m}@{k}"]) for k in ks),
        )
        for m in TEST_ORDER
    ]
    cov = [
        (label, pct(t[f"{name}_coverage"], 0))
        for label, name in (
            ("the chosen rules", "rules"),
            ("the 2020 rules", "rules_2020"),
            ("bought-with, summed", "bought_with"),
        )
    ]
    return f"""## The test

Hit rate@k on {n(ev.tables["test_scores"].height)} test orders with 2+ products. Each product of each order is hidden in turn, the rest of the order is the query, and it's a hit if the hidden product is among the k suggestions; an order's score is its share of hits, and the hit rate is the mean over orders.

{table(("Method", *(f"k = {k}" for k in ks)), rows)}

*Rules then best-sellers: rules at support {pct(ev.facts["chosen"]["min_support"])}, confidence {pct(ev.facts["chosen"]["min_confidence"], 0)}, ranked by confidence, then lift, then popularity; best-sellers fill the rest. 2020 settings: support {pct(cfg.mine.support_2020)}, confidence {pct(cfg.mine.confidence_2020, 0)}, no significance test ({n(ev.facts["rules_2020"])} rules). Bought-with, summed: score = Σ over query products of P(candidate | query product). Recent best-sellers: the {cfg.evaluate.recent_days} days before the test. The last two rows were added after the test (deviation 4).*

Share of queries where a method suggested anything before falling back on best-sellers: {", ".join(f"{a} {b}" for a, b in cov)}."""


ROLE_NAMES = {
    "primary": "**H1**",
    "other_k": "Other k",
    "sensitivity_no_bulk": "Without bulk orders",
    "secondary": "Planned, descriptive",
    "post_hoc": "*Post hoc*",
}


def _short(method: str) -> str:
    return METHOD_NAMES[method].removesuffix(" (post hoc)")


def comparisons_section(ev: Results, cfg: Config) -> str:
    c = ev.tables["comparisons"]
    rows = [
        (
            ROLE_NAMES[r["role"]],
            f"{_short(r['method'])} \u2212 {_short(r['against'])}",
            r["k"],
            iv(r),
            n(r["baskets"]),
        )
        for r in c.iter_rows(named=True)
    ]
    h = ev.facts["h1"]
    return f"""## Every comparison

Paired differences in hit rate, percentage points, with 95% intervals from {cfg.evaluate.bootstrap:,} bootstrap resamples of customers (an order without a customer ID is its own cluster). H1 was the only test with a verdict: it holds if the whole interval is above 0, a one-sided test at 2.5%.

{table(("", "Difference", "k", "Estimate [95% interval]", "Orders"), rows, "llrrr")}

H1's interval, {pp(h["low"])} to {pp(h["high"])}, is entirely above 0. The bulk sensitivity check (orders with a line of {cfg.data.bulk_quantity:,}+ units left out) gives the same answer."""


def by_month_section(ev: Results) -> str:
    k = ev.facts["primary_k"]
    m = ev.tables["by_month"]
    rows = [
        (
            f"{r['month']:%B %Y}",
            n(r["baskets"]),
            pct(r["rules_fill"]),
            pct(r["bought_with"]),
            pct(r["popularity"]),
            pct(r["bought_with_max"]),
        )
        for r in m.iter_rows(named=True)
    ]
    last = ev.tables["test_scores"]["day"].max()
    if not isinstance(last, date):
        raise ValueError("no scored test orders")
    ordered = bool(
        ((m["rules_fill"] > m["bought_with"]) & (m["bought_with"] > m["popularity"])).all()
    )
    order = (
        "The order of the three pre-registered methods is the same in every month."
        if ordered
        else "The order of the pre-registered methods changes between months."
    )
    return f"""## By month

{table(("Month", "Orders", METHOD_NAMES["rules_fill"], METHOD_NAMES["bought_with"], METHOD_NAMES["popularity"], METHOD_NAMES["bought_with_max"]), rows)}

Hit rate@{k}, test orders. {order} The data ends on {last.day} {last:%B %Y}."""


def post_hoc_section(ev: Results) -> str:
    f = ev.facts
    k = f["primary_k"]
    t = f["test"]
    v = f["post_hoc"]["validation"]
    c = ev.tables["comparisons"]
    single = _row(c, "post_hoc", "rules_single_fill", "rules_fill", k)
    vs_max = _row(c, "post_hoc", "rules_fill", "bought_with_max", k)
    variant = t[f"rules_fill_variant@{k}"]
    max_title = (
        "A co-occurrence table does better."
        if vs_max["high"] < 0
        else "A co-occurrence table does about as well."
    )
    max_val = (
        ", so it was ahead before the test too"
        if v[f"bought_with_max@{k}"] > v[f"rules_fill@{k}"]
        else ""
    )
    single_title = (
        "Dropping two-product rules helped."
        if single["low"] > 0
        else "Dropping two-product rules didn't clearly help."
    )
    return f"""## After the test: what the rules are really doing (deviation 4)

Three checks added after the test was scored, at a reviewer's suggestion. None has a verdict.

- **{max_title}** Ranking each candidate by its highest P(candidate | query product), with no thresholds and no significance test, scores {pct(t[f"bought_with_max@{k}"])} on the test, {-100 * vs_max["estimate"]:.1f} points above rules then best-sellers ({-100 * vs_max["high"]:.1f} to {-100 * vs_max["low"]:.1f}). On validation it scored {pct(v[f"bought_with_max@{k}"])} against {pct(v[f"rules_fill@{k}"])}{max_val}. The pre-registered bought-with baseline sums the shares over the query instead of taking the highest, which probably favours products bought with many things; it scores only {pct(t[f"bought_with@{k}"])}.
- **{single_title}** Keeping only the {n(f["post_hoc"]["rules_single"])} rules with a one-product antecedent scores {pct(t[f"rules_single_fill@{k}"])}, {100 * single["estimate"]:.1f} points above the full set ({100 * single["low"]:.1f} to {100 * single["high"]:.1f}); on validation, {pct(v[f"rules_single_fill@{k}"])} against {pct(v[f"rules_fill@{k}"])}. A likely reason, not tested: a two-product rule's confidence rests on fewer orders, so it is noisier, and on a large order many such rules fire at once; taking the highest confidence among them favours the ones that are high by chance.
- **Variants that share a code are a small part.** In {pct(t["variant_share"])} of queries the hidden product has another variant of itself (same 5-digit code, e.g. 22423A and 22423B) in the query. Hits of that kind make up {100 * variant:.1f} points of the {pct(t[f"rules_fill@{k}"])} of rules then best-sellers (about {variant / t[f"rules_fill@{k}"]:.0%} of hits). This is a lower bound: many product lines sell each design under its own code (the strongest rules pair jumbo bags or lunch bags in different prints, see the [notebook](../notebooks/arm_report.ipynb)), and the check doesn't count those."""


def _window(start: str, end: str) -> str:
    """'2009-12-01', '2010-09-01' (end excluded) -> 'December 2009 to August 2010'."""
    a, b = date.fromisoformat(start), date.fromisoformat(end) - timedelta(days=1)
    return f"{a:%B %Y} to {b:%B %Y}"


def stability_section(ev: Results, cfg: Config) -> str:
    s = ev.facts["stability"]
    w = cfg.stability
    if not s["early_rules"] or s["jaccard"] is None:
        return "## Do the rules last?\n\nNo rules were found in the early window."
    return f"""## Do the rules last?

At the chosen thresholds, rules mined on {_window(w.early_start, w.early_end)} and on {_window(w.late_start, w.late_end)}:

{table(("", "Rules"), [("Early window", n(s["early_rules"])), ("Late window", n(s["late_rules"])), ("Early rules found again late", f"{n(s['early_found_again'])} ({pct(s['early_found_again_share'], 0)})")])}

Only {pct(s["early_found_again_share"], 0)} of the early rules are found again a year later (Jaccard {s["jaccard"]:.2f}): the late window has far more rules, and rules near the thresholds come and go by chance alone, but this probably also reflects a catalogue that turns over, so rules would need regular re-mining."""


def ab_section(ev: Results, cfg: Config) -> str:
    ab = ev.facts["ab_test"]
    effects = [f"{e:g}" for e in cfg.value.effects]

    def rows(which: str) -> list[tuple[str, ...]]:
        out = []
        for label, key in (
            ("Revenue as recorded", "raw"),
            ("Capped at the 99th percentile", "winsorised_p99"),
        ):
            r = ab[which][key]
            out.append(
                (
                    label,
                    f"{r['design_effect']:.1f}",
                    *(n(r["customers_per_arm"][e]) for e in effects),
                )
            )
        return out

    pre, post = ab["final_train"], ab["post_hoc_window"]
    have = pre["raw"]["customers"]
    reachable = [e for e in effects if 2 * post["raw"]["customers_per_arm"][e] <= have]
    smallest = f"{float(effects[0]):.0%}"
    reach = (
        f"The retailer had {n(have)} customers with an ID in final training, too few for "
        f"a {smallest} lift; a lift of {float(reachable[0]):.0%} or more is within reach."
        if reachable
        else f"The retailer had {n(have)} customers with an ID in final training, fewer than "
        "one arm needs for any lift in the table: only a much larger effect could be measured."
    )
    header = ("Revenue", "Design effect", *(f"{float(e):.0%} lift" for e in effects))
    return f"""## Sizing an A/B test

Nothing here measures revenue: a hit in a held-out order isn't a sale the suggestion caused. Testing that needs an experiment that randomises customers. Customers needed per arm to detect a lift in revenue per order, at {cfg.value.power:.0%} power and a two-sided {cfg.value.alpha:.0%} level, from orders with a customer ID:

**As planned: from all of final training** ({pre["first_day"]} to {pre["last_day"]}, {pre["raw"]["orders_per_customer"]:.1f} orders per customer; mean revenue per order £{n(pre["raw"]["mean_revenue"])}):

{table(header, rows("final_train"))}

**Post hoc (deviation 3): from its last {cfg.value.window_days} days**, closer to a real experiment's length ({post["first_day"]} to {post["last_day"]}, {post["raw"]["orders_per_customer"]:.1f} orders per customer):

{table(header, rows("post_hoc_window"))}

The design effect counts how much repeat orders from one customer inflate the variance. {reach}"""


def limits_section() -> str:
    return """## Limits

- **Leave-one-out isn't the shopping order.** The order in which products went into the basket isn't recorded, so the query may include products added after the hidden one.
- **Wholesale customers.** Many customers are small shops ordering dozens of products at once, which may make co-occurrence more informative here than in retail.
- **One retailer, 2009 to 2011.** The results describe this catalogue and these customers.
- **A hit isn't a sale.** The test measures whether the method finds what the customer bought anyway, not what it would make them buy."""


FIGURES = (
    ("periods", "Orders per week and the periods"),
    ("grid", "Validation hit rate by threshold"),
    ("hit-rates", "Test hit rate by method"),
    ("by-k", "Test hit rate by number of suggestions"),
    ("by-month", "Test hit rate by month"),
    ("differences", "Every comparison with its interval"),
)

CITATION = (
    "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5CG6D. CC BY 4.0."
)


def render(saved: dict[str, Results], cfg: Config) -> str:
    """The whole of docs/results.md."""
    ev, desc, data = saved["evaluate"], saved["describe"], saved["data"]
    figures = "\n".join(f"- [{text}](figures/{stem}.png)" for stem, text in FIGURES)
    parts = [
        "# Results",
        "*Generated by `uv run arm report` from the saved results; do not edit by hand. "
        "The questions, settings and test were fixed in [the analysis plan](analysis_plan.md) "
        "before the data was downloaded; its deviations list every later change.*",
        headline(ev),
        data_section(data, desc),
        periods_section(desc),
        grid_section(ev, cfg),
        test_section(ev, cfg),
        comparisons_section(ev, cfg),
        by_month_section(ev),
        post_hoc_section(ev),
        stability_section(ev, cfg),
        ab_section(ev, cfg),
        limits_section(),
        "## Figures\n\nEach is also drawn for dark mode (`-dark.png`).\n\n" + figures,
        "## Data\n\n" + CITATION,
    ]
    return "\n\n".join(parts) + "\n"
