"""Settings: read from configs/default.toml into typed, frozen objects.

The TOML file is the single source of truth. Loading checks every key, its
type and its range, so a typo or an impossible value fails at start-up
instead of halfway through a run. Overrides go through the same checks.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# environment overrides, for CI's smoke run and for trying other settings without
# touching the saved results under data/
CONFIG_FILE = Path(os.environ.get("ARM_CONFIG", PROJECT_ROOT / "configs" / "default.toml"))
DATA_DIR = Path(os.environ.get("ARM_DATA_DIR", PROJECT_ROOT / "data"))
RUNS_DIR = DATA_DIR / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"
REPORT_DIR = DOCS_DIR  # where `arm report` writes by default; tests point it elsewhere
# The dates UCI Online Retail II covers.
DATA_START = date(2009, 12, 1)
DATA_END = date(2011, 12, 9)


class ConfigError(ValueError):
    """The settings file is missing a key, has a wrong type, or an impossible value."""


@dataclass(frozen=True)
class RunConfig:
    seed: int


@dataclass(frozen=True)
class DataConfig:
    first_day: str
    last_day: str
    product_code_pattern: str
    bulk_quantity: int


@dataclass(frozen=True)
class SplitConfig:
    """Half-open periods: development train and validation, then the final test."""

    train_start: str
    validation_start: str
    test_start: str
    test_end: str

    def periods(self) -> dict[str, tuple[date, date]]:
        """[start, end) by name: what each phase mines on and what it is scored on."""
        train, val, test, end = (
            _iso(self.train_start),
            _iso(self.validation_start),
            _iso(self.test_start),
            _iso(self.test_end),
        )
        return {
            "dev_train": (train, val),
            "validation": (val, test),
            "final_train": (train, test),
            "test": (test, end),
        }


@dataclass(frozen=True)
class StabilityConfig:
    """Two seasonally matched mining windows, half-open."""

    early_start: str
    early_end: str
    late_start: str
    late_end: str


@dataclass(frozen=True)
class MineConfig:
    min_supports: tuple[float, ...]
    min_confidences: tuple[float, ...]
    support_2020: float
    confidence_2020: float
    max_len: int
    fdr: float
    tie_tolerance: float


@dataclass(frozen=True)
class EvaluateConfig:
    ks: tuple[int, ...]
    primary_k: int
    recent_days: int
    bootstrap: int
    confidence: float


@dataclass(frozen=True)
class ValueConfig:
    effects: tuple[float, ...]
    power: float
    alpha: float
    window_days: int


@dataclass(frozen=True)
class Config:
    run: RunConfig
    data: DataConfig
    split: SplitConfig
    stability: StabilityConfig
    mine: MineConfig
    evaluate: EvaluateConfig
    value: ValueConfig

    def with_overrides(self, section: str, **values: Any) -> Config:
        """A checked copy with some values in one section replaced."""
        names = {f.name for f in fields(self)}
        if section not in names:
            raise ConfigError(f"unknown section [{section}]")
        current = getattr(self, section)
        cls = type(current)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown [{section}] settings: {sorted(unknown)}")
        for name, value in values.items():
            _check_type(cls, section, name, value)
        converted = {k: _convert(cls, k, v) for k, v in values.items()}
        cfg = replace(self, **{section: replace(current, **converted)})
        _check_ranges(cfg)
        return cfg

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            section.name: {
                f.name: _plain(getattr(getattr(self, section.name), f.name))
                for f in fields(getattr(self, section.name))
            }
            for section in fields(self)
        }


ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _iso(text: str) -> date:
    if not ISO_DATE.fullmatch(text):
        raise ValueError(f"not YYYY-MM-DD: {text!r}")
    return date.fromisoformat(text)


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check_type(cls: type, section: str, name: str, value: Any) -> None:
    hint = get_type_hints(cls)[name]
    ok: bool
    if hint is int:
        ok = _is_int(value)
    elif hint is float:
        ok = _is_number(value)
    elif hint is str:
        ok = isinstance(value, str)
    elif hint == tuple[float, ...]:
        ok = isinstance(value, list | tuple) and all(_is_number(v) for v in value)
    elif hint == tuple[int, ...]:
        ok = isinstance(value, list | tuple) and all(_is_int(v) for v in value)
    else:  # pragma: no cover - a new field type needs a rule here
        raise TypeError(f"no type rule for {hint}")
    if not ok:
        raise ConfigError(f"[{section}] {name} = {value!r} has the wrong type ({hint})")


def _convert(cls: type, name: str, value: Any) -> Any:
    hint = get_type_hints(cls)[name]
    if hint is float:
        return float(value)
    if hint == tuple[float, ...]:
        return tuple(float(v) for v in value)
    if hint == tuple[int, ...]:
        return tuple(value)
    return value


def _section(cls: type, raw: dict[str, Any], name: str) -> Any:
    if name not in raw:
        raise ConfigError(f"config is missing the [{name}] section")
    values = raw[name]
    if not isinstance(values, dict):
        raise ConfigError(f"[{name}] must be a section, not {values!r}")
    expected = {f.name for f in fields(cls)}
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ConfigError(f"[{name}]: missing {sorted(missing)}, unknown {sorted(extra)}")
    for key, value in values.items():
        _check_type(cls, name, key, value)
    return cls(**{k: _convert(cls, k, v) for k, v in values.items()})


def _date_problems(d: DataConfig, s: SplitConfig, st: StabilityConfig) -> list[str]:
    texts = [d.first_day, d.last_day, s.train_start, s.validation_start, s.test_start, s.test_end]
    texts += [st.early_start, st.early_end, st.late_start, st.late_end]
    try:
        first, last, train, val, test, end, e0, e1, l0, l1 = (_iso(t) for t in texts)
    except ValueError:
        return ["[data], [split] and [stability] dates must be YYYY-MM-DD"]
    problems = []
    if not DATA_START <= first <= last <= DATA_END:
        problems.append(f"[data] days must be within {DATA_START} to {DATA_END}, in order")
    if not first <= train < val < test < end:
        problems.append(
            "[split] first_day <= train_start < validation_start < test_start < test_end "
            "is required"
        )
    if (end - last).days > 1:
        problems.append("[split] test_end can be at most the day after last_day")
    if not first <= e0 < e1 <= l0 < l1 <= test:
        problems.append("[stability] windows must be in order, not overlap, and end by test_start")
    return problems


def _check_ranges(cfg: Config) -> None:
    d, m, e, v = cfg.data, cfg.mine, cfg.evaluate, cfg.value
    problems = _date_problems(d, cfg.split, cfg.stability)
    try:
        re.compile(d.product_code_pattern)
    except re.error as err:
        problems.append(f"[data] product_code_pattern isn't a valid pattern: {err}")
    grids = (m.min_supports, m.min_confidences, e.ks, v.effects)
    problems += [
        msg
        for bad, msg in [
            (not 0 <= cfg.run.seed < 2**32, "[run] seed must be in [0, 2**32)"),
            (d.bulk_quantity < 1, "[data] bulk_quantity must be positive"),
            (
                not m.min_supports or not all(0 < v < 1 for v in m.min_supports),
                "[mine] min_supports must be in (0, 1)",
            ),
            (
                not m.min_confidences or not all(0 < v < 1 for v in m.min_confidences),
                "[mine] min_confidences must be in (0, 1)",
            ),
            (not 0 < m.support_2020 < 1, "[mine] support_2020 must be in (0, 1)"),
            (not 0 < m.confidence_2020 < 1, "[mine] confidence_2020 must be in (0, 1)"),
            (not 2 <= m.max_len <= 3, "[mine] max_len must be 2 or 3"),
            (not 0 < m.fdr < 1, "[mine] fdr must be in (0, 1)"),
            (not 0 <= m.tie_tolerance < 0.05, "[mine] tie_tolerance must be in [0, 0.05)"),
            (not e.ks or not all(1 <= k <= 50 for k in e.ks), "[evaluate] ks must be 1 to 50"),
            (e.primary_k not in e.ks, "[evaluate] primary_k must be one of ks"),
            (not 7 <= e.recent_days <= 365, "[evaluate] recent_days must be 7 to 365"),
            (e.bootstrap < 100, "[evaluate] bootstrap needs at least 100 resamples"),
            (not 0.5 < e.confidence < 1, "[evaluate] confidence must be in (0.5, 1)"),
            (
                not v.effects or not all(0 < x < 1 for x in v.effects),
                "[value] effects must be in (0, 1)",
            ),
            (not 0.5 <= v.power < 1, "[value] power must be in [0.5, 1)"),
            (not 0 < v.alpha < 0.5, "[value] alpha must be in (0, 0.5)"),
            (not 28 <= v.window_days <= 365, "[value] window_days must be 28 to 365"),
            (
                any(len(set(v)) != len(v) for v in grids),
                "lists can't repeat a value",
            ),
            (
                any(list(v) != sorted(v) for v in grids),
                "lists must be in increasing order",
            ),
        ]
        if bad
    ]
    if problems:
        raise ConfigError("implausible settings: " + "; ".join(problems))


def load(path: Path = CONFIG_FILE) -> Config:
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} isn't valid TOML: {e}") from e
    sections = {f.name: get_type_hints(Config)[f.name] for f in fields(Config)}
    extra = set(raw) - set(sections)
    if extra:
        raise ConfigError(f"unknown sections: {sorted(extra)}")
    cfg = Config(**{name: _section(cls, raw, name) for name, cls in sections.items()})
    _check_ranges(cfg)
    return cfg
