"""Reading uploaded files in the encodings spreadsheets save, and downloads that open safely in a spreadsheet."""
from __future__ import annotations

import csv
import io

import unicodedata
import re

import pandas as pd

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "\n")


def neutralise_formula(v):
    """Inspect display prefixes without changing ordinary text or numeric cells."""
    if not isinstance(v, str):
        return v
    for char in v:
        if unicodedata.normalize("NFKC", char).startswith(FORMULA_STARTS):
            if re.fullmatch(r" *[+-]\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%? *", v):
                return v
            return "'" + v
        if not char.isspace() and unicodedata.category(char) not in ("Cc", "Cf"):
            break
    return v


def safe_csv(df: pd.DataFrame) -> str:
    out = df.copy()
    for pos, (_, column) in enumerate(out.items()):
        if not pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_datetime64_any_dtype(column):
            out.isetitem(pos, column.map(neutralise_formula))
    out.columns = [neutralise_formula(str(c)) for c in out.columns]
    return out.to_csv(index=False, lineterminator="\r\n")


def read_upload(data: bytes) -> pd.DataFrame:
    """Read an uploaded CSV saved as UTF-8 (with or without the Excel marker), UTF-16 or Windows Latin.
    Column names are trimmed and lower cased so Name and name both work."""
    if not data.strip():
        raise ValueError("the file is empty")
    encodings = ["utf-16"] if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ["utf-8-sig", "cp1252"]
    last = None
    for enc in encodings:
        try:
            text = data.decode(enc)
            try:
                sep = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
            except csv.Error:  # one column, or no clear separator: read it as commas
                sep = ","
            df = pd.read_csv(io.StringIO(text), sep=sep)
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
            return df
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last = exc
    raise ValueError(f"could not read it as a CSV ({last})")
