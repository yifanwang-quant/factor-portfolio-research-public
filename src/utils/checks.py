# src/utils/checks.py
from __future__ import annotations
"""
Provides reusable validation helpers for required columns, 
null checks, duplicate checks, date ordering, and coverage 
checks.
"""
import pandas as pd


def require_columns(df: pd.DataFrame, cols: list[str], context: str = "") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context} missing columns: {missing}")


def require_non_null(df: pd.DataFrame, col: str, context: str = "") -> None:
    n = int(df[col].isna().sum())
    if n > 0:
        raise ValueError(f"{context} column '{col}' has {n} nulls")

def require_non_null_cols(df: pd.DataFrame, cols: list[str], context: str = "") -> None:
    missing = {c: int(df[c].isna().sum()) for c in cols if c in df.columns}
    bad = {c: n for c, n in missing.items() if n > 0}
    if bad:
        raise ValueError(f"{context} null counts: {bad}")
    
def require_no_duplicates(df: pd.DataFrame, subset: list[str], context: str = "") -> None:
    n = int(df.duplicated(subset=subset).sum())
    if n > 0:
        raise ValueError(f"{context} found {n} duplicate rows on keys {subset}")


def require_monotonic_increasing(df: pd.DataFrame, col: str, context: str = "") -> None:
    s = pd.to_datetime(df[col], errors="coerce")
    if not s.is_monotonic_increasing:
        raise ValueError(f"{context} '{col}' is not monotonic increasing")
    

def require_coverage(df: pd.DataFrame, cols: list[str], min_coverage: float = 0.99, context: str = "") -> None:
    coverage = {c: float(df[c].notna().mean()) for c in cols}
    bad = {c: v for c, v in coverage.items() if v < min_coverage}
    if bad:
        raise ValueError(f"{context} coverage below {min_coverage:.0%}: {bad}")    