"""A small synthetic copy of the raw workbook, with the real file's quirks.

Cells are typed as in the published file: quantities are integers, prices and
customer IDs are numbers, dates are Excel date-times. Baskets fall in every
period of the default config. The quirks:

- an invoice and a cancellation repeated identically in both yearly sheets;
- a cancellation, a non-C line with a negative quantity, a zero price;
- non-product codes (POST, M) and an "A" invoice with code B;
- a lower-case code and a code with a trailing space;
- a line dated before the data's first day;
- a bulk-sized line, a repeated line, a line without a description;
- a basket without a customer, and an invoice whose lines are minutes apart.
"""

from __future__ import annotations

import functools
import hashlib
import io
import tempfile
import zipfile
from pathlib import Path

import polars as pl
import pytest

from arm.data import download

# invoice, date-time, customer, stock code, quantity, price, description
Row = tuple[str, str, float | None, str, int, float, str | None]
KEPT: list[Row] = [
    ("489434", "2009-12-01 07:45:00", 13085, "85048", 12, 6.95, "ITEM 85048"),
    ("489434", "2009-12-01 07:48:00", 13085, "79323P", 12, 6.75, "ITEM 79323P"),
    ("489435", "2010-03-02 10:00:00", 13085, "85048", 6, 6.95, "ITEM 85048"),
    ("489435", "2010-03-02 10:00:00", 13085, "22423", 1, 12.75, "ITEM 22423"),
    ("489436", "2010-06-03 11:00:00", None, "22423", 2, 12.75, "ITEM 22423"),
    ("489436", "2010-06-03 11:00:00", None, "85123a", 6, 2.55, "ITEM 85123A"),
    ("536365", "2010-12-01 08:26:00", 17850, "85123A", 6, 2.55, "ITEM 85123A"),
    ("536365", "2010-12-01 08:26:00", 17850, "71053", 6, 3.39, "ITEM 71053"),
    ("536366", "2011-02-01 09:00:00", 17850, "85123A", 1200, 2.0, "ITEM 85123A"),
    ("536367", "2011-06-10 09:00:00", 12583, "85048", 3, 6.95, "ITEM 85048"),
    ("536367", "2011-06-10 09:00:00", 12583, "71053 ", 2, 3.39, None),
    ("536368", "2011-07-11 09:00:00", 12583, "22423", 1, 12.75, "ITEM 22423"),
    ("536368", "2011-07-11 09:00:00", 12583, "85048", 1, 6.95, "ITEM 85048"),
    ("536369", "2011-09-12 09:00:00", 13085, "85123A", 6, 2.55, "ITEM 85123A"),
    ("536369", "2011-09-12 09:00:00", 13085, "22423", 1, 12.75, "ITEM 22423"),
    ("536370", "2011-11-13 09:00:00", 17850, "71053", 6, 3.39, "ITEM 71053"),
    ("536370", "2011-11-13 09:00:00", 17850, "99999", 1, 1.0, "ITEM 99999"),
    ("536371", "2011-12-09 12:50:00", 12583, "85048", 6, 6.95, "ITEM 85048"),
    ("536371", "2011-12-09 12:50:00", 12583, "85048", 6, 6.95, "ITEM 85048"),
]
DROPPED: list[Row] = [
    ("489433", "2009-11-30 10:00:00", 13085, "85048", 1, 6.95, "ITEM 85048"),  # before day 1
    ("C536380", "2010-12-02 10:00:00", 17850, "71053", -1, 3.39, "ITEM 71053"),  # in both
    ("536366", "2011-02-01 09:00:00", 17850, "POST", 1, 18.0, "POSTAGE"),
    ("C536372", "2011-01-05 10:00:00", 17850, "85123A", -6, 2.55, "ITEM 85123A"),
    ("536373", "2011-01-06 10:00:00", 17850, "22423", 1, 0.0, "ITEM 22423"),
    ("536374", "2011-01-07 10:00:00", 17850, "M", 1, 5.0, "Manual"),
    ("536375", "2011-01-08 10:00:00", None, "22423", -3, 0.0, "damaged"),
    ("A536376", "2011-01-09 10:00:00", None, "B", 1, -50.0, "Adjust bad debt"),
]
BASKET_COUNT = 10
FIRST_SHEET_BEFORE = "2010-12-10"  # the first sheet runs to 2010-12-09
SECOND_SHEET_FROM = "2010-12-01"  # the second starts on 2010-12-01, as in the real file


def frame() -> pl.DataFrame:
    rows = sorted(KEPT + DROPPED, key=lambda r: (r[1], r[0]))
    return pl.DataFrame(
        [(r[0], r[3], r[6], r[4], r[1], r[5], r[2], "United Kingdom") for r in rows],
        schema={
            "Invoice": pl.String,
            "StockCode": pl.String,
            "Description": pl.String,
            "Quantity": pl.Int64,
            "InvoiceDate": pl.String,
            "Price": pl.Float64,
            "Customer ID": pl.Float64,
            "Country": pl.String,
        },
        orient="row",
    ).with_columns(pl.col("InvoiceDate").str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M:%S"))


def sheets() -> tuple[pl.DataFrame, pl.DataFrame]:
    f = frame()
    day = pl.col("InvoiceDate").dt.strftime("%Y-%m-%d")
    return f.filter(day < FIRST_SHEET_BEFORE), f.filter(day >= SECOND_SHEET_FROM)


@functools.cache
def workbook_bytes() -> bytes:
    import xlsxwriter  # type: ignore[import-untyped]

    buffer = io.BytesIO()
    with xlsxwriter.Workbook(buffer) as book:
        for sheet, name in zip(sheets(), download.SHEETS, strict=True):
            sheet.write_excel(
                book, worksheet=name, dtype_formats={pl.Datetime: "yyyy-mm-dd hh:mm:ss"}
            )
    return buffer.getvalue()


@functools.cache
def zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(download.MEMBER, workbook_bytes())
    return buffer.getvalue()


@functools.cache
def _raw() -> pl.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "book.xlsx"
        path.write_bytes(workbook_bytes())
        return download.read_workbook(path)


def raw_frame() -> pl.DataFrame:
    """The synthetic workbook as download.read_workbook reads it: every cell as text."""
    return _raw().clone()


def pin(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    """Points the download pins at a synthetic zip."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        member = z.read(download.MEMBER)
    monkeypatch.setattr(download, "ZIP_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(download, "MEMBER_SHA256", hashlib.sha256(member).hexdigest())


def install(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Writes the synthetic zip to data/raw and pins it; returns its path."""
    payload = zip_bytes()
    pin(monkeypatch, payload)
    path = download.raw_dir() / download.ZIP_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path
