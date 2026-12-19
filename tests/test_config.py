from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from arm import config


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def _replaced(old: str, new: str) -> str:
    text = config.CONFIG_FILE.read_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _refused(tmp_path: Path, old: str, new: str, match: str) -> None:
    with pytest.raises(config.ConfigError, match=match):
        config.load(_write(tmp_path, _replaced(old, new)))


def test_the_default_config_loads() -> None:
    cfg = config.load()
    assert cfg.evaluate.primary_k in cfg.evaluate.ks
    assert cfg.as_dict()["mine"]["min_supports"] == [0.002, 0.005, 0.01, 0.02]
    assert isinstance(cfg.mine.min_confidences[0], float)


def test_periods_are_half_open_and_in_order() -> None:
    p = config.load().split.periods()
    assert list(p) == ["dev_train", "validation", "final_train", "test"]
    assert p["dev_train"][1] == p["validation"][0]
    assert p["validation"][1] == p["test"][0] == p["final_train"][1]
    assert p["test"] == (date(2011, 9, 1), date(2011, 12, 10))


def test_the_product_pattern_keeps_products_and_drops_fees() -> None:
    pattern = re.compile(config.load().data.product_code_pattern)
    for code in ["85123A", "22423", "84029G", "15056BL"]:
        assert pattern.fullmatch(code), code
    dropped = ["POST", "DOT", "M", "D", "BANK CHARGES", "AMAZONFEE", "C2", "TEST001"]
    dropped += ["DCGS0058", "GIFT_0001_10", "PADS", "ADJUST", "B", "S", "85123A\n", "851234"]
    for code in dropped:
        assert not pattern.fullmatch(code), code


def test_a_missing_key_is_named(tmp_path: Path) -> None:
    _refused(tmp_path, "recent_days = 90\n", "", r"missing \['recent_days'\]")


def test_an_unknown_key_is_named(tmp_path: Path) -> None:
    _refused(tmp_path, "recent_days = 90\n", "recent_days = 90\nrecnet_days = 3\n", "recnet_days")


def test_an_unknown_section_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text() + "\n[extra]\nx = 1\n"
    with pytest.raises(config.ConfigError, match="unknown sections"):
        config.load(_write(tmp_path, text))


def test_a_wrong_type_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path, "recent_days = 90\n", 'recent_days = "90"\n', "wrong type")


def test_a_bool_is_not_an_int(tmp_path: Path) -> None:
    _refused(tmp_path, "seed = 2011", "seed = true", "wrong type")


def test_invalid_toml_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="valid TOML"):
        config.load(_write(tmp_path, "[run\n"))


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('test_start = "2011-09-01"', 'test_start = "2011-05-01"', "validation_start < test_start"),
        ('test_end = "2011-12-10"', 'test_end = "2012-01-31"', "test_end can be at most"),
        ('first_day = "2009-12-01"', 'first_day = "2009-01-01"', "days must be within"),
        ('test_end = "2011-12-10"', 'test_end = "2011-13-40"', "YYYY-MM-DD"),
        ('test_end = "2011-12-10"', 'test_end = "20111210"', "YYYY-MM-DD"),
        ('late_end = "2011-09-01"', 'late_end = "2011-10-01"', "end by test_start"),
        ('late_start = "2010-12-01"', 'late_start = "2010-08-01"', "not overlap"),
        ("power = 0.8", "power = 1.0", "power must be in"),
        ("effects = [0.01, 0.02, 0.05]", "effects = [0.01, 1.5]", "effects must be in"),
        ("tie_tolerance = 0.001", "tie_tolerance = -0.1", "tie_tolerance"),
        ("primary_k = 5", "primary_k = 4", "primary_k must be one of ks"),
        ("max_len = 3", "max_len = 1", "max_len must be 2 or 3"),
        ("fdr = 0.05", "fdr = 1.5", "fdr must be in"),
        ("bootstrap = 2000", "bootstrap = 10", "at least 100"),
        ("min_supports = [0.002, 0.005, 0.01, 0.02]", "min_supports = [0.0, 0.01]", "(0, 1)"),
        ("ks = [1, 3, 5, 10]", "ks = [1, 5, 3, 10]", "increasing order"),
        ("ks = [1, 3, 5, 10]", "ks = [1, 3, 3, 5, 10]", "can't repeat"),
        ('"^[0-9]{5}[A-Z]{0,2}$"', '"^[0-9"', "valid pattern"),
    ],
)
def test_impossible_values_are_refused(tmp_path: Path, old: str, new: str, match: str) -> None:
    _refused(tmp_path, old, new, re.escape(match))


def test_overrides_are_checked() -> None:
    cfg = config.load()
    assert cfg.with_overrides("evaluate", primary_k=10).evaluate.primary_k == 10
    assert cfg.with_overrides("mine", fdr=0.1).mine.fdr == 0.1
    with pytest.raises(config.ConfigError, match="primary_k must be one of ks"):
        cfg.with_overrides("evaluate", primary_k=7)
    with pytest.raises(config.ConfigError, match="unknown"):
        cfg.with_overrides("evaluate", primary=5)
    with pytest.raises(config.ConfigError, match="unknown section"):
        cfg.with_overrides("allocate", k=1)
    with pytest.raises(config.ConfigError, match="wrong type"):
        cfg.with_overrides("evaluate", primary_k=5.0)
    swept = cfg.with_overrides("mine", min_supports=[0.01, 0.05])
    assert swept.mine.min_supports == (0.01, 0.05)


def test_the_config_is_frozen() -> None:
    cfg = config.load()
    with pytest.raises(AttributeError):
        cfg.evaluate.primary_k = 3  # type: ignore[misc]
