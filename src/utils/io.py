# src/utils/io.py
from __future__ import annotations
"""
Provides thin read/write wrappers around pandas 
IO functions so file access is consistent across modules.
"""
from pathlib import Path
import pandas as pd


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Thin wrapper so call sites are consistent."""
    return pd.read_csv(Path(path), **kwargs)


def read_excel(path: str | Path, sheet_name: str | int = 0, **kwargs) -> pd.DataFrame:
    """Thin wrapper around pandas read_excel."""
    return pd.read_excel(Path(path), sheet_name=sheet_name, **kwargs)


def write_csv(df: pd.DataFrame, path: str | Path, index: bool = False, **kwargs) -> None:
    """Consistent CSV writer."""
    df.to_csv(Path(path), index=index, **kwargs)