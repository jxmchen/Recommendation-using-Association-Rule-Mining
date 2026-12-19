from __future__ import annotations

import json
from collections.abc import Iterator

import polars as pl
import pytest

from arm.data import DataError, download

from . import rawdata


def _serve(payload: bytes, calls: list[str]) -> download.Fetch:
    def fetcher(url: str) -> Iterator[bytes]:
        calls.append(url)
        yield payload[:100]
        yield payload[100:]

    return fetcher


def test_download_checks_extracts_and_records(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = rawdata.zip_bytes()
    rawdata.pin(monkeypatch, payload)
    calls: list[str] = []
    got = download.download(fetcher=_serve(payload, calls))
    assert got == {
        "retail": download.ZIP_SHA256,
        "lines": download.sha256(download.raw_dir() / download.LINES_NAME),
    }
    assert calls == [download.URL]
    lines = pl.read_parquet(download.raw_dir() / download.LINES_NAME)
    assert lines.equals(rawdata.raw_frame())
    assert download.checksums() == got
    # already there and unchanged: nothing is fetched again
    download.download(fetcher=_serve(payload, calls))
    assert len(calls) == 1


def test_a_changed_file_is_refused_and_leaves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = rawdata.zip_bytes()
    rawdata.pin(monkeypatch, payload)
    with pytest.raises(DataError, match="not the pinned"):
        download.download(fetcher=_serve(payload + b"x", []))
    assert not list(download.raw_dir().glob("*"))


def test_stages_refuse_missing_or_changed_data(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(DataError, match="arm download"):
        download.checksums()
    path = rawdata.install(monkeypatch)
    download.download(fetcher=_serve(b"", []))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(DataError, match="pinned checksum"):
        download.checksums()


def test_parquet_from_another_zip_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    rawdata.install(monkeypatch)
    download.download(fetcher=_serve(b"", []))
    record = download.raw_dir() / "checksums.json"
    record.write_text(json.dumps({"retail": "something else"}))
    with pytest.raises(DataError, match="isn't the recorded extraction"):
        download.checksums()


def test_an_edited_parquet_is_refused_then_rebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    rawdata.install(monkeypatch)
    first = download.download(fetcher=_serve(b"", []))
    lines = download.raw_dir() / download.LINES_NAME
    pl.read_parquet(lines).head(3).write_parquet(lines)
    with pytest.raises(DataError, match="isn't the recorded extraction"):
        download.checksums()
    assert download.download(fetcher=_serve(b"", [])) == first


def test_a_new_extraction_version_rebuilds(monkeypatch: pytest.MonkeyPatch) -> None:
    rawdata.install(monkeypatch)
    download.download(fetcher=_serve(b"", []))
    monkeypatch.setattr(download, "EXTRACT_VERSION", download.EXTRACT_VERSION + 1)
    with pytest.raises(DataError, match="isn't the recorded extraction"):
        download.checksums()
    download.download(fetcher=_serve(b"", []))
    assert download.checksums()["retail"] == download.ZIP_SHA256


def test_an_oversized_download_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = rawdata.zip_bytes()
    rawdata.pin(monkeypatch, payload)
    monkeypatch.setattr(download, "MAX_DOWNLOAD_BYTES", 50)
    with pytest.raises(DataError, match="larger than expected"):
        download.download(fetcher=_serve(payload, []))
    assert not list(download.raw_dir().glob("*"))


def test_a_member_that_doesnt_match_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    rawdata.install(monkeypatch)
    monkeypatch.setattr(download, "MEMBER_SHA256", "0" * 64)
    with pytest.raises(DataError, match=r"online_retail_II\.xlsx doesn't match"):
        download.download(fetcher=_serve(b"", []))
    assert not (download.raw_dir() / download.LINES_NAME).exists()


def test_only_https_is_fetched() -> None:
    with pytest.raises(DataError, match="non-https"):
        next(download.fetch("http://archive.ics.uci.edu/x.zip"))


def test_a_redirect_to_http_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    import io
    import urllib.request

    seen: list[str] = []

    class Opener:
        def __init__(self, handler: urllib.request.HTTPRedirectHandler) -> None:
            self.handler = handler

        def open(self, request: urllib.request.Request, timeout: int) -> object:
            seen.append(request.full_url)
            self.handler.redirect_request(
                request,
                io.BytesIO(),
                302,
                "Found",
                http.client.HTTPMessage(),
                "http://evil.example/x",
            )
            raise AssertionError("not reached")

    def build(handler: type[urllib.request.HTTPRedirectHandler]) -> Opener:
        return Opener(handler())

    monkeypatch.setattr(urllib.request, "build_opener", build)
    with pytest.raises(DataError, match="non-https"):
        next(download.fetch(download.URL))
    assert seen == [download.URL]
