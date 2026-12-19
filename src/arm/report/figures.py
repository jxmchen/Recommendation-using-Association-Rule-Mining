"""Charts for the README and the notebook, each drawn for light and dark GitHub themes.

Design rules, the same in every chart:
- Color follows the method: blue for association rules (the method under test
  and its one-item variant), orange for the post-hoc co-occurrence baseline
  (deviation 4), aqua for bought-with counts as pre-registered, gray for
  best-sellers and other references. In the comparisons chart, blue marks
  pre-registered comparisons and orange post-hoc ones; the grid outline is
  drawn in the text color. The palette is the one used across these rebuilds, checked
  for color-vision deficiency in both themes. Lines carry markers and direct
  labels, so color is never the only cue, and every number is also in
  docs/results.md.
- One x- and one y-axis per panel, 2px lines, >= 8px markers, a recessive grid.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator

from ..store import Results


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    blue: str
    orange: str
    aqua: str
    reference: str
    band: str  # background shading for periods


LIGHT = Theme(
    "light",
    "#ffffff",
    "#191919",
    "#666666",
    "#e7e7e7",
    "#c2c2c2",
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
    "#f3f3f3",
)
DARK = Theme(
    "dark",
    "#191919",
    "#efefef",
    "#9c9c9c",
    "#303030",
    "#474747",
    "#338ced",
    "#e76624",
    "#00a888",
    "#7a7a7a",
    "#242424",
)
THEMES = (LIGHT, DARK)
DPI = 200  # the notebook lowers this to keep its file small

METHOD_NAMES = {
    "rules_fill": "Rules, then best-sellers",
    "rules": "Rules only",
    "rules_2020_fill": "2020 settings, then best-sellers",
    "bought_with": "Bought-with, summed",
    "recent": "Recent best-sellers",
    "popularity": "Best-sellers",
    "bought_with_max": "Bought-with, highest share (post hoc)",
    "rules_single_fill": "One-item rules, then best-sellers (post hoc)",
}
PERIOD_NAMES = {
    "dev_train": "Development\ntraining",
    "validation": "Validation",
    "test": "Test",
}


def minus(text: str) -> str:
    """Typographic minus signs before numbers; hyphens in words and ranges stay."""
    return re.sub(r"(?<![\w])-(?=\d)", "\u2212", text)


def _color(theme: Theme, method: str) -> str:
    if method in ("rules_fill", "rules_single_fill"):
        return theme.blue
    if method == "bought_with_max":
        return theme.orange
    if method == "bought_with":
        return theme.aqua
    return theme.reference


@contextmanager
def _figure(
    theme: Theme, width: float = 8.0, height: float = 4.2, ncols: int = 1
) -> Iterator[tuple[Figure, Any]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "text.parse_math": False,
        }
    ):
        fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
        for ax in np.atleast_1d(axes):
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        try:
            yield fig, axes
        finally:
            plt.close(fig)


def _title(fig: Figure, ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot."""
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        note = ax.annotate(
            minus(text),
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )
        note.set_in_layout(False)


def _label(ax: Axes, theme: Theme, text: str, xy: tuple[Any, float], **kw: Any) -> None:
    style: dict[str, Any] = {
        "xytext": (6, 0),
        "textcoords": "offset points",
        "va": "center",
        "fontsize": 9,
        "color": theme.text,
    }
    ax.annotate(minus(text), xy, **(style | kw))


def _save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / (f"{stem}.png" if theme.name == "light" else f"{stem}-dark.png")
    fig.savefig(path, dpi=DPI)
    return path


def _pct(x: float, _: object = None) -> str:
    return minus(f"{100 * x:.0f}%")


def _spread(values: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so none is closer than `gap`, keeping their order."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for a, b in itertools.pairwise(order):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return [float(v) for v in out]


# --- the data -------------------------------------------------------------------------


def periods_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    w = describe.tables["weekly"].sort("week")
    periods = describe.tables["periods"]
    with _figure(theme, height=4.0) as (fig, ax):
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        for row in periods.iter_rows(named=True):
            if row["period"] not in PERIOD_NAMES:
                continue
            lo, hi = row["start"], row["end"]
            if row["period"] != "dev_train":
                ax.axvspan(lo, hi, color=theme.band, zorder=0, linewidth=0)
            ax.axvline(lo, color=theme.baseline, linewidth=1, zorder=1)
            ax.annotate(
                f"{PERIOD_NAMES[row['period']]}\n{row['baskets']:,}"
                + ("\norders" if row["period"] != "dev_train" else " orders"),
                (lo, 1),
                xycoords=("data", "axes fraction"),
                xytext=(5, -4),
                textcoords="offset points",
                va="top",
                fontsize=8.5,
                color=theme.text_secondary,
            )
        # the last week is partial (the data ends on a Friday); leave it out
        w = w.head(w.height - 1)
        ax.plot(w["week"], w["baskets"], color=theme.blue, linewidth=2)
        ax.set_ylim(0, float(w["baskets"].to_numpy().max()) * 1.3)
        ax.set_ylabel("Orders per week")
        locator: Any = mdates.MonthLocator(bymonth=(1, 4, 7, 10))  # type: ignore[no-untyped-call]
        formatter: Any = mdates.DateFormatter("%b\n%Y")  # type: ignore[no-untyped-call]
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        _title(
            fig,
            ax,
            theme,
            "Orders per week, and the periods each step used",
            "Thresholds chosen on validation, from rules mined on development training. "
            "Test rules: mined on both.",
        )
        return _save(fig, out_dir, "periods", theme)


# --- choosing thresholds --------------------------------------------------------------


def grid_chart(ev: Results, out_dir: Path, theme: Theme) -> Path:
    g = ev.tables["grid"]
    supports = sorted(g["min_support"].unique().to_list())
    confs = sorted(g["min_confidence"].unique().to_list())
    values = np.zeros((len(supports), len(confs)))
    rules = np.zeros_like(values)
    for row in g.iter_rows(named=True):
        i, j = supports.index(row["min_support"]), confs.index(row["min_confidence"])
        values[i, j] = row["hit_rate"]
        rules[i, j] = row["rules"]
    chosen = ev.facts["chosen"]
    ci = supports.index(chosen["min_support"]), confs.index(chosen["min_confidence"])
    low = theme.band if theme is LIGHT else "#2e3a48"
    cmap = LinearSegmentedColormap.from_list(f"seq-{theme.name}", [low, theme.blue])
    with _figure(theme, width=7.6, height=4.2) as (fig, ax):
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.imshow(values, cmap=cmap, vmin=0, vmax=float(values.max()), aspect="auto")
        for i in range(len(supports)):
            for j in range(len(confs)):
                rgb = to_rgb(cmap(values[i, j] / values.max()))
                dark_cell = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45
                color = "#ffffff" if dark_cell else "#191919"
                n = rules[i, j]
                count = f"{n / 1000:,.0f}k" if n >= 10_000 else f"{n:,.0f}"
                ax.text(
                    j,
                    i,
                    f"{100 * values[i, j]:.1f}%\n{count} rules",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=color,
                )
        ax.add_patch(
            Rectangle(
                (ci[1] - 0.47, ci[0] - 0.47),
                0.94,
                0.94,
                fill=False,
                edgecolor=theme.text,
                linewidth=2.5,
            )
        )
        ax.set_xticks(range(len(confs)), [f"{c:.0%}" for c in confs])
        ax.set_yticks(range(len(supports)), [f"{s:.1%}" for s in supports])
        ax.set_xlabel("Minimum confidence")
        ax.set_ylabel("Minimum support")
        k = ev.facts["primary_k"]
        _title(
            fig,
            ax,
            theme,
            f"Validation hit rate@{k} of rules then best-sellers, by threshold",
            "Rules mined on development training, tested on validation orders. "
            "Outlined: the setting chosen for the test.",
        )
        return _save(fig, out_dir, "grid", theme)


# --- the test -------------------------------------------------------------------------

BAR_ORDER = (
    "bought_with_max",
    "rules_single_fill",
    "rules_fill",
    "rules_2020_fill",
    "bought_with",
    "recent",
    "popularity",
)


def hit_rates_chart(ev: Results, out_dir: Path, theme: Theme) -> Path:
    k = ev.facts["primary_k"]
    t = ev.facts["test"]
    names = sorted(BAR_ORDER, key=lambda m: t[f"{m}@{k}"])
    with _figure(theme, width=8.0, height=4.0) as (fig, ax):
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        y = np.arange(len(names))
        values = [t[f"{m}@{k}"] for m in names]
        colors = [_color(theme, m) for m in names]
        ax.barh(y, values, height=0.62, color=colors, edgecolor=theme.surface, linewidth=2)
        for yi, v in zip(y, values, strict=True):
            _label(ax, theme, f"{100 * v:.1f}%", (v, float(yi)), fontsize=9)
        ax.set_yticks(y, [METHOD_NAMES[m] for m in names])
        for tick, m in zip(ax.get_yticklabels(), names, strict=True):
            if m == "rules_fill":
                tick.set_fontweight("bold")
                tick.set_color(theme.text)
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(FuncFormatter(_pct))
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_xlabel(f"Hidden items among the {k} suggestions (test orders)")
        _title(
            fig,
            ax,
            theme,
            f"Test hit rate@{k}: rules far ahead of best-sellers, a little behind co-occurrence",
            "Each item of each order hidden in turn; the rest of the order is the query. "
            "Rows marked post hoc were added after the test.",
        )
        return _save(fig, out_dir, "hit-rates", theme)


LINE_METHODS = ("rules_fill", "bought_with_max", "bought_with", "popularity")


def _lines_labelled(
    ax: Axes,
    theme: Theme,
    xs: list[Any],
    series: dict[str, list[float]],
    fmt: Callable[[float], str],
) -> None:
    for m, ys in series.items():
        ax.plot(
            xs,
            ys,
            color=_color(theme, m),
            linewidth=2,
            linestyle=(0, (4, 2)) if m == "bought_with_max" else "-",
            marker="o",
            markersize=7,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
            zorder=4 if m == "rules_fill" else 3,
        )
    lo, hi = ax.get_ylim()
    ends = [ys[-1] for ys in series.values()]
    placed = _spread(ends, gap=(hi - lo) * 0.08)
    for m, v, yv in zip(series, ends, placed, strict=True):
        ax.annotate(
            minus(f"{METHOD_NAMES[m]}  {fmt(v)}"),
            xy=(xs[-1], yv),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=theme.text,
            annotation_clip=False,
        )


def by_k_chart(ev: Results, out_dir: Path, theme: Theme) -> Path:
    t = ev.facts["test"]
    ks = sorted({int(c.split("@")[1]) for c in t if c.startswith("popularity@")})
    series = {m: [t[f"{m}@{k}"] for k in ks] for m in LINE_METHODS}
    with _figure(theme, width=8.0, height=4.2) as (fig, ax):
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        ax.set_ylim(0, max(max(v) for v in series.values()) * 1.12)
        ax.set_xlim(0.5, ks[-1] + 0.4)
        _lines_labelled(ax, theme, ks, series, lambda v: f"{100 * v:.1f}%")
        ax.set_xticks(ks)
        ax.yaxis.set_major_formatter(FuncFormatter(_pct))
        ax.set_xlabel("Number of suggestions (k)")
        ax.set_ylabel("Test hit rate")
        _title(
            fig,
            ax,
            theme,
            "Test hit rate by number of suggestions",
            "Dashed: a baseline added after the test (deviation 4). "
            "These four keep the same order at every k.",
        )
        return _save(fig, out_dir, "by-k", theme)


def by_month_chart(ev: Results, out_dir: Path, theme: Theme) -> Path:
    k = ev.facts["primary_k"]
    scores = ev.tables["test_scores"]
    m = (
        scores.group_by(month=pl.col("day").dt.truncate("1mo"))
        .agg(pl.len().alias("orders"), *[pl.col(f"{x}@{k}").mean().alias(x) for x in LINE_METHODS])
        .sort("month")
    )
    months = m["month"].to_list()
    xs = list(range(len(months)))
    series = {x: m[x].to_list() for x in LINE_METHODS}
    with _figure(theme, width=8.0, height=4.2) as (fig, ax):
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        ax.set_ylim(0, max(max(v) for v in series.values()) * 1.15)
        ax.set_xlim(-0.3, len(xs) - 1 + 0.3)
        _lines_labelled(ax, theme, xs, series, lambda v: f"{100 * v:.1f}%")
        ax.set_xticks(
            xs,
            [f"{d:%b %Y}\n{n:,} orders" for d, n in zip(months, m["orders"], strict=True)],
        )
        ax.yaxis.set_major_formatter(FuncFormatter(_pct))
        ax.set_ylabel(f"Test hit rate@{k}")
        _title(
            fig,
            ax,
            theme,
            f"Test hit rate@{k} by month",
            "The order of methods holds in every month of the test; December has "
            "only its first nine days.",
        )
        return _save(fig, out_dir, "by-month", theme)


def differences_chart(ev: Results, out_dir: Path, theme: Theme) -> Path:
    c = ev.tables["comparisons"]
    rows = c.to_dicts()

    def label(r: dict[str, Any]) -> str:
        a, b, k = METHOD_NAMES[r["method"]], METHOD_NAMES[r["against"]], r["k"]
        if r["role"] == "primary":
            return f"H1: {a} \u2212 {b}, k={k}"
        if r["role"] == "sensitivity_no_bulk":
            return f"Same, orders without bulk lines, k={k}"
        if r["role"] == "other_k":
            return f"Same, k={k}"
        return f"{a.replace(' (post hoc)', '')} \u2212 {b.replace(' (post hoc)', '')}, k={k}"

    groups = (("primary", "other_k", "sensitivity_no_bulk"), ("secondary",), ("post_hoc",))
    ordered = [r for g in groups for r in rows if r["role"] in g]
    with _figure(theme, width=9.0, height=5.0) as (fig, ax):
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.axvline(0, color=theme.baseline, linewidth=1)
        y = np.arange(len(ordered))[::-1].astype(float)
        boundary = []
        prev = None
        for yi, r in zip(y, ordered, strict=True):
            group = next(i for i, g in enumerate(groups) if r["role"] in g)
            if prev is not None and group != prev:
                boundary.append(yi + 0.5)
            prev = group
            color = theme.orange if r["role"] == "post_hoc" else theme.blue
            ax.plot([100 * r["low"], 100 * r["high"]], [yi, yi], color=color, linewidth=2.5,
                    solid_capstyle="round")  # fmt: skip
            ax.scatter([100 * r["estimate"]], [yi], s=64, color=color, edgecolor=theme.surface,
                       linewidth=1.5, zorder=3)  # fmt: skip
            _label(ax, theme, f"{100 * r['estimate']:+.1f}", (100 * r["high"], yi), fontsize=8.5)
        for b in boundary:
            ax.axhline(b, color=theme.grid, linewidth=1)
        labels = [label(r) for r in ordered]
        ax.set_yticks(y, labels, fontsize=8.5)
        for tick, r in zip(ax.get_yticklabels(), ordered, strict=True):
            if r["role"] == "primary":
                tick.set_fontweight("bold")
                tick.set_color(theme.text)
            if r["role"] == "post_hoc":
                tick.set_fontstyle("italic")
        lo = min(100 * r["low"] for r in ordered)
        hi = max(100 * r["high"] for r in ordered)
        ax.set_xlim(min(lo, 0) - 1, hi + 2.5)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: minus(f"{v:+.0f}" if v else "0")))
        ax.set_xlabel("Difference in test hit rate, percentage points")
        _title(
            fig,
            ax,
            theme,
            "Every comparison on the test, with its 95% interval",
            "Dot: estimate; line: 95% customer-bootstrap interval. Top: H1 and its checks. "
            "Middle: other planned comparisons. Orange: post hoc.",
        )
        return _save(fig, out_dir, "differences", theme)


Chart = Callable[[Results, Path, Theme], Path]

CHARTS: dict[str, tuple[Chart, ...]] = {
    "describe": (periods_chart,),
    "evaluate": (grid_chart, hit_rates_chart, by_k_chart, by_month_chart, differences_chart),
}


def draw_all(results: dict[str, Results], out_dir: Path) -> list[Path]:
    """Every chart in both themes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, charts in CHARTS.items():
        for chart in charts:
            for theme in THEMES:
                paths.append(chart(results[stage], out_dir, theme))
    return paths
