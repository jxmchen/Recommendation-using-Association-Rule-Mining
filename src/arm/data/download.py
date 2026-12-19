"""Downloads UCI Online Retail II into data/raw/ and converts it to parquet.

The zip streams to a temporary file while it is hashed and must match the
pinned SHA-256 before it is renamed into place, so an interrupted or changed
download never leaves a wrong file behind. The workbook inside is read once,
both sheets as text, into data/raw/lines.parquet; later stages read that.
data/raw/checksums.json records the zip's checksum, the parquet's own checksum
and the extraction version, so an edited, truncated or outdated parquet is
rebuilt by `download` and refused by `checksums`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl

from .. import config
from . import DataError

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_NAME = "online_retail_II.zip"
ZIP_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
MEMBER = "online_retail_II.xlsx"
MEMBER_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
MAX_MEMBER_BYTES = 200 << 20
MAX_DOWNLOAD_BYTES = 100 << 20  # the zip is 45.6 MB
# Bump when read_workbook or the parquet layout changes, so old parquets are rebuilt.
EXTRACT_VERSION = 1
SHEETS = ("Year 2009-2010", "Year 2010-2011")
COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
LINES_NAME = "lines.parquet"
USER_AGENT = "recommendation-arm/0.2"
CHUNK = 1 << 20
Fetch = Callable[[str], Iterator[bytes]]


def raw_dir() -> Path:
    return config.DATA_DIR / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def fetch(url: str) -> Iterator[bytes]:
    """The body at an https URL, in chunks (urllib follows redirects; each must be https)."""

    class _HttpsOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: object,
            code: int,
            msg: str,
            headers: object,
            newurl: str,
        ) -> urllib.request.Request | None:
            if urllib.parse.urlsplit(newurl).scheme != "https":
                raise DataError(f"refusing a redirect to a non-https URL: {newurl}")
            return super().redirect_request(req, fp, code, msg, headers, newurl)  # type: ignore[arg-type]

    if urllib.parse.urlsplit(url).scheme != "https":
        raise DataError(f"refusing a non-https URL: {url}")
    opener = urllib.request.build_opener(_HttpsOnly)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - https only
    try:
        with opener.open(request, timeout=300) as response:
            while block := response.read(CHUNK):
                yield block
    except (urllib.error.URLError, TimeoutError) as e:
        raise DataError(f"download failed ({e}): {url}") from e


def _download_zip(fetcher: Fetch, path: Path, expected: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    try:
        size = 0
        with tmp.open("wb") as out:
            for block in fetcher(URL):
                size += len(block)
                if size > MAX_DOWNLOAD_BYTES:
                    raise DataError(f"{path.name}: download larger than expected; stopped")
                h.update(block)
                out.write(block)
        digest = h.hexdigest()
        if digest != expected:
            raise DataError(
                f"{path.name}: checksum {digest[:12]}... is not the pinned {expected[:12]}...; "
                "the download is damaged or UCI changed the file"
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_workbook(xlsx: Path) -> pl.DataFrame:
    """Both sheets as text, with the sheet's position (0, 1) in `sheet`."""
    frames = []
    for i, name in enumerate(SHEETS):
        try:
            sheet = pl.read_excel(xlsx, sheet_name=name, engine="calamine", infer_schema_length=0)
        except Exception as e:  # calamine raises its own error types
            raise DataError(f"{xlsx.name}: can't read sheet {name!r}: {e}") from e
        missing = [c for c in COLUMNS if c not in sheet.columns]
        if missing:
            raise DataError(f"{xlsx.name} sheet {name!r}: no columns {missing}")
        frames.append(
            sheet.select(pl.col(c).cast(pl.String) for c in COLUMNS).with_columns(
                sheet=pl.lit(i, pl.Int8)
            )
        )
    return pl.concat(frames)


def _extract_lines(zip_path: Path, out: Path, member_sha: str) -> None:
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as tmp_dir:
        try:
            info = z.getinfo(MEMBER)
        except KeyError as e:
            raise DataError(f"{zip_path.name} has no {MEMBER}") from e
        if info.file_size > MAX_MEMBER_BYTES:
            raise DataError(f"{MEMBER} is implausibly large ({info.file_size:,} bytes)")
        xlsx = Path(tmp_dir) / "book.xlsx"  # fixed name: nothing from the zip becomes a path
        with z.open(info) as src, xlsx.open("wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)
        if sha256(xlsx) != member_sha:
            raise DataError(f"{MEMBER} doesn't match its pinned checksum")
        lines = read_workbook(xlsx)
    tmp = out.with_name(out.name + ".part")
    try:
        lines.write_parquet(tmp)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def _record() -> Path:
    return raw_dir() / "checksums.json"


def _recorded() -> dict[str, object]:
    try:
        data = json.loads(_record().read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _lines_ok(lines: Path) -> bool:
    """lines.parquet is the one recorded: from the pinned zip, this extraction, unchanged."""
    r = _recorded()
    return (
        lines.exists()
        and r.get("retail") == ZIP_SHA256
        and r.get("extract_version") == EXTRACT_VERSION
        and r.get("lines") == sha256(lines)
    )


def download(*, fetcher: Fetch = fetch, force: bool = False) -> dict[str, str]:
    """Makes sure the zip and lines.parquet are on disk and as recorded; returns checksums."""
    zip_path, lines = raw_dir() / ZIP_NAME, raw_dir() / LINES_NAME
    if force or not zip_path.exists() or sha256(zip_path) != ZIP_SHA256:
        _download_zip(fetcher, zip_path, ZIP_SHA256)
    if force or not _lines_ok(lines):
        _extract_lines(zip_path, lines, MEMBER_SHA256)
        record = {"retail": ZIP_SHA256, "lines": sha256(lines), "extract_version": EXTRACT_VERSION}
        tmp = _record().with_name(_record().name + ".part")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        tmp.replace(_record())
    return checksums()


def checksums() -> dict[str, str]:
    """Checksums of the zip and of lines.parquet, refused if missing, changed or outdated.

    Stages record both as their inputs, so saved results made from another file,
    or from another extraction of the same file, are refused as stale.
    """
    zip_path, lines = raw_dir() / ZIP_NAME, raw_dir() / LINES_NAME
    if not zip_path.exists() or not lines.exists():
        raise DataError("the data isn't downloaded: run `uv run arm download`")
    if sha256(zip_path) != ZIP_SHA256:
        raise DataError(f"{ZIP_NAME} doesn't match its pinned checksum: run `arm download --force`")
    if not _lines_ok(lines):
        raise DataError(
            f"{LINES_NAME} isn't the recorded extraction of the pinned file: run `arm download`"
        )
    return {"retail": ZIP_SHA256, "lines": sha256(lines)}
