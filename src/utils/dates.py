# src/utils/dates.py
from __future__ import annotations
"""
Provides small date-formatting and month-end sampling helpers 
shared by data preparation and reporting logic.
"""
import pandas as pd

def to_yyyymm(series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y%m")

def parse_yyyymmdd_index(idx) -> pd.DatetimeIndex:
    return pd.to_datetime(idx.astype(str), format="%Y%m%d")

def as_date(series) -> pd.Series:
    return pd.to_datetime(series).dt.date

def month_end_rows(df: pd.DataFrame, date_col: str, group_cols: list[str]) -> pd.DataFrame:
    d = pd.to_datetime(df[date_col], errors="coerce")
    yr = d.dt.year
    mo = d.dt.month
    last_idx = df.groupby([*group_cols, yr, mo])[date_col].apply(lambda g: g.index.max())
    return df.loc[last_idx].sort_values([*group_cols, date_col])
