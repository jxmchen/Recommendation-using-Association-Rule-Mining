from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from arm import cli, config, describe, store
from arm.data import clean, download

from . import rawdata


def _baskets() -> pl.DataFrame:
    return clean.baskets(clean.clean(rawdata.raw_frame(), config.load()).lines)


def test_new_items_are_counted_against_training() -> None:
    train = pl.DataFrame({"items": [["A", "B"]], "n_items": [2]})
    scored = pl.DataFrame({"items": [["A", "C"], ["C", "D"], ["E"]], "n_items": [2, 2, 1]})
    got = describe.new_items(train, scored)
    assert got["new_item_share"] == pytest.approx(3 / 4)  # single-item basket left out
    assert got["all_new_basket_share"] == pytest.approx(1 / 2)


def test_popularity_ranks_and_accumulates() -> None:
    pop = describe.popularity(_baskets())
    assert pop["rank"].to_list() == list(range(1, pop.height + 1))
    assert pop["baskets"].is_sorted(descending=True)
    assert pop["cumulative_share"][-1] == pytest.approx(1.0)
    assert pop.filter(pl.col("code") == "85048")["baskets"].item() == 5


def test_period_table_matches_the_config() -> None:
    t = describe.period_table(_baskets(), config.load())
    assert t["period"].to_list() == ["dev_train", "validation", "final_train", "test"]
    test = t.filter(pl.col("period") == "test").row(0, named=True)
    assert (test["start"], test["end"]) == (date(2011, 9, 1), date(2011, 12, 10))
    assert test["baskets"] == 3
    assert test["scored_baskets"] == 2  # 536371 holds one item twice


def test_the_pipeline_runs_on_synthetic_data(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rawdata.install(monkeypatch)
    monkeypatch.setattr("arm.data.checks.EXPECTED_RAW_LINES", rawdata.raw_frame().height)
    assert cli.main(["all", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results.md").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 12
    out = capsys.readouterr().out
    assert "10 baskets" in out
    cfg = config.load()
    data = store.load("data", cfg, inputs=download.checksums())
    assert data.tables["baskets"].height == 10
    d = store.load("describe", cfg, inputs=download.checksums())
    assert d.facts["items"] == 6
    assert set(data.inputs) == {"retail", "lines"}
    m = store.load("mine", cfg, inputs=download.checksums())
    assert set(m.tables["counts"]["set"]) == {"dev_train", "final_train", "early", "late"}
    assert "rules kept at confidence" in out
    # 4 item slots in the 2 test baskets with 2+ items; 99999 was never sold before
    assert d.facts["test_new"]["new_item_share"] == pytest.approx(1 / 4)
