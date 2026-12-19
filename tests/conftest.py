"""Shared fixtures."""

from __future__ import annotations

import pytest

from arm import config


@pytest.fixture(autouse=True)
def _outputs_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Run records, data and saved results from tests never land in the project's data/."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path_factory.mktemp("runs"))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path_factory.mktemp("data"))
    # the committed docs/ is read by tests but never written by them
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path_factory.mktemp("docs"))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test downloads anything: the real file is fetched only by `arm download`."""
    import socket
    import urllib.request

    def refuse(*_: object) -> None:
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr(urllib.request, "build_opener", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
