"""Command line: `arm <stage>`.

Each stage reads the typed config (configs/default.toml), so every run uses
the same settings unless a flag overrides them. `arm all` runs every stage in
order. Stages are added step by step; see docs/analysis_plan.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl

from . import config, describe, evaluate, mine, store, tracking
from .data import DataError, checks, clean, download

Command = Callable[[config.Config, argparse.Namespace], int]


def _cmd_config(cfg: config.Config, _: argparse.Namespace) -> int:
    print(json.dumps(cfg.as_dict(), indent=2))
    return 0


def _cmd_download(cfg: config.Config, args: argparse.Namespace) -> int:
    with tracking.track("download", cfg) as run:
        run.inputs = download.download(force=args.force)
    for name, digest in run.inputs.items():
        print(f"{name}: sha256 {digest[:12]}...")
    print(f"-> {download.raw_dir()}")
    return 0


def _cmd_data(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("data", cfg) as run:
        run.inputs = download.download()  # fetches only if missing or changed
        raw = pl.read_parquet(download.raw_dir() / download.LINES_NAME)
        c = clean.clean(raw, cfg)
        baskets = clean.baskets(c.lines)
        found = checks.run(c, baskets, cfg, expected_raw=checks.EXPECTED_RAW_LINES)
        run.log(checks=[k.name for k in found], failed=[k.name for k in checks.failed(found)])
        # saved only if no fatal check failed, so no later stage reads failed data
        checks.enforce(found)
        path = store.save(
            "data",
            cfg,
            {
                "lines": c.lines.select(
                    "invoice", "code", "description", "day", "quantity", "price", "bulk"
                ),
                "baskets": baskets.drop("n_times", "n_days", "n_customers", "n_countries"),
                "funnel": c.funnel,
                "non_products": c.non_products,
                "checks": checks.table(found),
            },
            c.notes,
            inputs=run.inputs,
        )
        run.output(path)
        run.log(baskets=baskets.height, kept_lines=c.lines.height)
    passed = sum(k.ok for k in found)
    print(
        f"{c.lines.height:,} of {c.notes['raw_lines']:,} lines kept, {baskets.height:,} "
        f"baskets; {passed} of {len(found)} checks passed"
    )
    for k in found:
        if not k.fatal:
            print(f"  note: {k.name}: {k.detail}")
    return 0


def _data(cfg: config.Config, run: tracking.Run) -> store.Results:
    """The cleaned tables, refused if the data on disk changed since they were built."""
    run.inputs = download.checksums()
    return store.load("data", cfg, inputs=run.inputs)


def _cmd_describe(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("describe", cfg) as run:
        b = _data(cfg, run).tables["baskets"]
        facts = describe.facts(b, cfg)
        periods = describe.period_table(b, cfg)
        path = store.save(
            "describe",
            cfg,
            {
                "periods": periods,
                "sizes": describe.sizes(b),
                "weekly": describe.weekly(b),
                "popularity": describe.popularity(
                    clean.in_period(b, cfg.split.periods()["final_train"])
                ),
                "countries": describe.countries(b),
            },
            facts,
            inputs=run.inputs,
        )
        run.output(path)
        run.log(baskets=facts["baskets"], items=facts["items"])
    print(
        f"{facts['baskets']:,} baskets, {facts['items']:,} items, {facts['customers']:,} "
        f"customers in {facts['countries']} countries"
    )
    for row in periods.iter_rows(named=True):
        print(
            f"  {row['period']}: {row['baskets']:,} baskets ({row['scored_baskets']:,} with 2+ "
            f"items), median {row['median_basket_items']:.0f} items"
        )
    print(
        f"  test items never seen in final train: {facts['test_new']['new_item_share']:.1%} "
        "of item slots"
    )
    return 0


def _cmd_mine(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("mine", cfg) as run:
        b = _data(cfg, run).tables["baskets"]
        tables, facts = mine.run(b, cfg)
        path = store.save("mine", cfg, tables, facts, inputs=run.inputs)
        run.output(path)
        run.log(rules_saved=tables["rules"].height)
    sweep = tables["sweep"].filter(pl.col("min_confidence") == min(cfg.mine.min_confidences))
    for row in tables["counts"].iter_rows(named=True):
        kept = sweep.filter(
            (pl.col("set") == row["set"]) & (pl.col("min_support") == row["min_support"])
        ).row(0, named=True)
        print(
            f"{row['set']} @ support {row['min_support']:g}: {row['frequent_items']:,} items, "
            f"{row['frequent_pairs']:,} pairs, {row['frequent_triples']:,} triples; "
            f"{kept['rules_kept']:,} rules kept at confidence {kept['min_confidence']:g} "
            f"({kept['removed_by_test']:,} removed by the test)"
        )
    return 0


def _cmd_evaluate(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("evaluate", cfg) as run:
        b = _data(cfg, run).tables["baskets"]
        rules_table = store.load("mine", cfg, inputs=run.inputs).tables["rules"]
        tables, facts = evaluate.run(b, rules_table, cfg)
        path = store.save("evaluate", cfg, tables, facts, inputs=run.inputs)
        run.output(path)
        run.log(h1=facts["h1"], chosen=facts["chosen"])
    k = cfg.evaluate.primary_k
    ch = facts["chosen"]
    print(
        f"chosen on validation: support {ch['min_support']:g}, confidence "
        f"{ch['min_confidence']:g}; {facts['rules_tested']:,} rules tested"
    )
    for name in evaluate.METHODS:
        print(f"  test hit rate@{k} {name}: {facts['test'][f'{name}@{k}']:.4f}")
    ab = facts["ab_test"]["post_hoc_window"]["raw"]["customers_per_arm"]
    print(f"  A/B test, customers per arm (3-month window, post hoc): {ab}")
    h = facts["h1"]
    verdict = "holds" if facts["h1_holds"] else "not shown"
    print(
        f"H1 (rules then best-sellers - best-sellers, hit rate@{k}): {h['estimate']:+.4f} "
        f"[{h['low']:+.4f}, {h['high']:+.4f}] -> {verdict}"
    )
    return 0


def _cmd_report(cfg: config.Config, args: argparse.Namespace) -> int:
    from .report import figures, results

    out = args.out if getattr(args, "out", None) else config.REPORT_DIR
    inputs = download.checksums()
    saved = {
        name: store.load(name, cfg, inputs=inputs) for name in ("data", "describe", "evaluate")
    }
    paths = figures.draw_all(saved, out / "figures")
    (out / "results.md").write_text(results.render(saved, cfg), encoding="utf-8")
    print(f"{len(paths)} figures -> {out / 'figures'}; results -> {out / 'results.md'}")
    return 0


# Stages run by `arm all`, in order.
PIPELINE: tuple[str, ...] = ("data", "describe", "mine", "evaluate", "report")


def _cmd_all(cfg: config.Config, args: argparse.Namespace) -> int:
    for name in PIPELINE:
        print(f"== {name}")
        code = STAGES[name][0](cfg, args)
        if code:
            return code
    return 0


STAGES: dict[str, tuple[Command, str]] = {
    "config": (_cmd_config, "print the resolved settings"),
    "download": (_cmd_download, "fetch UCI Online Retail II and check its checksum"),
    "data": (_cmd_data, "clean the lines into baskets and check them"),
    "describe": (_cmd_describe, "basket sizes, volume, popularity and periods"),
    "mine": (_cmd_mine, "itemsets and rules for every period and threshold"),
    "evaluate": (_cmd_evaluate, "choose thresholds on validation, then the pre-registered test"),
    "report": (_cmd_report, "figures (light and dark) and docs/results.md"),
    "all": (_cmd_all, "run every stage in order"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arm",
        description="Association rules for online-retail cross-selling, tested on later orders",
    )
    p.add_argument("--config", type=Path, default=config.CONFIG_FILE, help="settings file")
    sub = p.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, help_text) in STAGES.items():
        sp = sub.add_parser(name, help=help_text)
        if name == "download":
            sp.add_argument("--force", action="store_true", help="download again")
        if name in {"report", "all"}:
            sp.add_argument(
                "--out", type=Path, help="write the report here instead of docs/ (tests use this)"
            )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = config.load(args.config)
        return STAGES[args.stage][0](cfg, args)
    except (config.ConfigError, store.StaleResultsError, DataError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
