# src/utils/io.py
from __future__ import annotations

from pathlib import Path
import pandas as pd


def project_root() -> Path:
    """
    Return the project root folder (the repo root).
    Assumes this file lives at: <repo>/src/utils/io.py
    """
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """<repo>/data"""
    return project_root() / "data"


def data_path(*parts: str) -> Path:
    """
    Build a path under <repo>/data, e.g.
    data_path("raw", "Initial universe.xlsx")
    data_path("processed", "df_init_univ_daily_10y.csv")
    """
    return data_dir().joinpath(*parts)


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Thin wrapper so call sites are consistent."""
    return pd.read_csv(Path(path), **kwargs)


def read_excel(path: str | Path, sheet_name: str | int = 0, **kwargs) -> pd.DataFrame:
    """Thin wrapper around pandas read_excel."""
    return pd.read_excel(Path(path), sheet_name=sheet_name, **kwargs)


def write_csv(df: pd.DataFrame, path: str | Path, index: bool = False, **kwargs) -> None:
    """Consistent CSV writer."""
    df.to_csv(Path(path), index=index, **kwargs)
