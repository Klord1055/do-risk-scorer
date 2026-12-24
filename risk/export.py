"""Reading uploaded files in the encodings spreadsheets save, and downloads that open safely in a spreadsheet."""
from __future__ import annotations

import csv
import io

import pandas as pd

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def neutralise_formula(v):
    """A text cell a spreadsheet would run as a formula gets a leading apostrophe. Numbers stay numbers."""
    if isinstance(v, str) and v.lstrip(" ").startswith(FORMULA_STARTS):
        try:
            float(v.replace(",", "").replace("$", "").replace("%", ""))
            return v
        except ValueError:
            return "'" + v
    return v


def safe_csv(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(neutralise_formula)
    return out.to_csv(index=False)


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
