"""UCI Online Retail II: download with a pinned checksum, clean into baskets, check."""

from __future__ import annotations


class DataError(RuntimeError):
    """The data file is missing, damaged, changed, or fails a check."""
