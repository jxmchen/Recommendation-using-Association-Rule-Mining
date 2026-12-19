"""Write notebooks/arm_report.ipynb from the cells below (unexecuted).

    uv run python scripts/build_notebook.py && uv run python scripts/run_notebook.py

The notebook is the working behind the README. It calls the same functions as
`arm report`, so the two can't disagree, and every number in its text is
computed from the saved results.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "arm_report.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# Association rules for "customers also bought": the full report

This notebook is the working behind the [README](../README.md). It reads the results saved by `uv run arm all` and calls the same functions as `uv run arm report`, so its tables match [docs/results.md](../docs/results.md) exactly. Every number in the text is computed from the saved results; the short notes between sections are written by hand.

The question, the methods and the test were fixed in [the analysis plan](../docs/analysis_plan.md) before the data was downloaded. Its *Deviations* section lists every later change, each dated.

By default the notebook loads saved results (`RECOMPUTE = False`). Set it to `True` to rebuild everything from the raw data first (about three minutes; the first run downloads 45 MB).""",
    ),
    (
        "code",
        """import tempfile
from pathlib import Path

import polars as pl
from IPython.display import Image, Markdown, display

from arm import cli, config, mine, store
from arm.data import clean, download
from arm.report import figures, results

RECOMPUTE = False  # True re-runs every stage from the raw data first

if RECOMPUTE:
    assert cli.main(["all", "--out", tempfile.mkdtemp()]) == 0

cfg = config.load()
STAGES = ["data", "describe", "mine", "evaluate"]
R = {s: store.load(s, cfg, inputs=download.checksums()) for s in STAGES}  # refuses stale results

figures.DPI = 100  # smaller images keep the notebook light
FIG = Path(tempfile.mkdtemp())


def show(chart, stage: str) -> None:
    display(Image(filename=str(chart(R[stage], FIG, figures.LIGHT)), width=780))


def note(text: str) -> None:
    display(Markdown(text))


def section(text: str) -> None:
    \"\"\"A results.md section without its heading (the notebook has its own).\"\"\"
    note("\\n".join(line for line in text.splitlines() if not line.startswith("## ")))


pl.Config.set_tbl_rows(30)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_fmt_str_lengths(60)
print(f"loaded {', '.join(STAGES)}; every stage built from the same raw files and code")""",
    ),
    ("md", "## 1. The answer"),
    ("code", 'section(results.headline(R["evaluate"]))'),
    (
        "md",
        """## 2. What changed since 2020

The 2020 version of this project, a course assignment kept in [`original-2020/`](../original-2020/), mined rules from an in-store register at *department* level and kept five rules at support 1% and confidence 40%. It never checked whether the rules would have predicted anything, never compared them with a baseline, and picked its thresholds by hand.

The rebuild keeps the idea and tests it:

- **Products, not departments,** from a public dataset anyone can download.
- **Rules are scored on later orders,** against best-sellers and other simple baselines.
- **Thresholds are chosen on a validation period,** and the test period was scored once.
- **Every rule passes a significance test,** with the false discovery rate controlled over all rules.""",
    ),
    ("md", "## 3. Data"),
    (
        "code",
        """section(results.data_section(R["data"], R["describe"]))
R["data"].tables["checks"].select("check", "ok", "fatal", "detail")""",
    ),
    (
        "code",
        'section(results.periods_section(R["describe"]))\nshow(figures.periods_chart, "describe")',
    ),
    (
        "md",
        """## 4. What the rules look like

The ten one-product rules backed by the most orders, mined on final training at the thresholds chosen on validation. Each pair of products is shown once, in the direction with the higher confidence. Product names are each code's most common description in that period.""",
    ),
    (
        "code",
        """p = cfg.split.periods()
chosen = R["evaluate"].facts["chosen"]
final = mine.select(
    R["mine"].tables["rules"],
    "final_train",
    chosen["min_support"],
    chosen["min_confidence"],
    fdr=cfg.mine.fdr,
    floor=mine.lowest_confidence(cfg),
)
names = clean.names(R["data"].tables["lines"], p["final_train"])
name = dict(zip(names["code"], names["name"], strict=True))
note(f"Rules mined on final training at these thresholds: {final.height:,}.")
single = final.filter(pl.col("antecedent").list.len() == 1).with_columns(
    x=pl.col("antecedent").list.first()
)
(
    single.with_columns(pair=pl.concat_list(pl.min_horizontal("x", "consequent"), pl.max_horizontal("x", "consequent")))
    .sort("n_xy", "confidence", descending=True)
    .unique("pair", keep="first", maintain_order=True)
    .head(10)
    .select(
        pl.col("x").replace_strict(name, default=None).alias("bought"),
        pl.col("consequent").replace_strict(name, default=None).alias("also bought"),
        pl.col("n_xy").alias("orders with both"),
        pl.col("confidence").round(2),
        pl.col("lift").round(1),
    )
)""",
    ),
    (
        "md",
        'Most of these pair two designs of one product line: jumbo bags, lunch bags, cake cases. Each design has its own product code, so the variant check in section 9, which only matches codes sharing a 5-digit number, doesn\'t count them. So the strongest rules are mostly "the same product in another print".',
    ),
    ("md", "## 5. Choosing thresholds on validation"),
    (
        "code",
        'section(results.grid_section(R["evaluate"], cfg))\nshow(figures.grid_chart, "evaluate")',
    ),
    ("md", "## 6. The test"),
    (
        "code",
        'section(results.test_section(R["evaluate"], cfg))\nshow(figures.hit_rates_chart, "evaluate")',
    ),
    ("code", 'show(figures.by_k_chart, "evaluate")'),
    ("md", "## 7. Every comparison"),
    (
        "code",
        'section(results.comparisons_section(R["evaluate"], cfg))\nshow(figures.differences_chart, "evaluate")',
    ),
    ("md", "## 8. By month"),
    (
        "code",
        'section(results.by_month_section(R["evaluate"]))\nshow(figures.by_month_chart, "evaluate")',
    ),
    ("md", "## 9. After the test: what the rules are really doing"),
    ("code", 'section(results.post_hoc_section(R["evaluate"]))'),
    ("md", "## 10. Do the rules last?"),
    ("code", 'section(results.stability_section(R["evaluate"], cfg))'),
    ("md", "## 11. Sizing an A/B test"),
    ("code", 'section(results.ab_section(R["evaluate"], cfg))'),
    ("md", "## 12. Limits"),
    ("code", "section(results.limits_section())"),
    (
        "md",
        """## 13. What next

The rules work because co-occurrence works, and a plain co-occurrence table did a little better with less machinery. [Beyond association rules](../docs/beyond_association_rules.md) discusses methods that use the same signal better (item-to-item models such as EASE, personalised and next-basket models, cold start from product descriptions) and a plan for a more ambitious version.

## Reproduce

```bash
uv sync
uv run arm all      # downloads the data on first run, then every stage, docs/results.md and docs/figures/
uv run python scripts/run_notebook.py
```

Every stage saves its results with a fingerprint of the settings, the source code, the library versions and the input files, and refuses to load results made from other inputs.""",
    ),
]


def build() -> nbformat.NotebookNode:
    nb = new_notebook()  # type: ignore[no-untyped-call]
    for kind, source in CELLS:
        cell = new_markdown_cell(source) if kind == "md" else new_code_cell(source)  # type: ignore[no-untyped-call]
        nb.cells.append(cell)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


if __name__ == "__main__":
    NOTEBOOK.parent.mkdir(exist_ok=True)
    nbformat.write(build(), NOTEBOOK)  # type: ignore[no-untyped-call]
    # the cells follow the project's formatting, so CI's format check passes
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(NOTEBOOK)], check=True)  # noqa: S603
    print(f"wrote {NOTEBOOK.name} ({len(CELLS)} cells, not executed)")
