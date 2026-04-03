"""
Data preparation utilities for universe price data and factor datasets.

Rules
-----
- No file IO here (no read_csv / read_excel / yfinance).
- Functions accept DataFrames already loaded by loaders.py.
- Deterministic transformations only.
"""

from __future__ import annotations

import pandas as pd


# -------------------------
# Helpers
# -------------------------

def ensure_ticker_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure 'Ticker' exists as a column; reset index if index name is 'Ticker'."""
    if "Ticker" in df.columns:
        return df.copy()
    if df.index.name == "Ticker":
        return df.reset_index()
    raise KeyError("Expected 'Ticker' either as a column or as index named 'Ticker'.")


def ensure_datetime_col(
    df: pd.DataFrame,
    col: str = "Date",
    normalize: bool = False,
) -> pd.DataFrame:
    """
    Ensure a column is pandas datetime64[ns] (Timestamp).
    If normalize=True, sets time to 00:00:00 for stable merges.
    """
    if col not in df.columns:
        raise KeyError(f"Expected column '{col}'.")
    out = df.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    if normalize:
        out[col] = out[col].dt.normalize()
    return out


def sort_by_ticker_date(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by Ticker then Date, with Date normalized to midnight."""
    out = ensure_ticker_column(df)
    out = ensure_datetime_col(out, "Date", normalize=True)
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def compute_return(df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
    """Compute per-ticker pct_change return from a price column."""
    if price_col not in df.columns:
        raise KeyError(f"Expected column '{price_col}'.")
    out = df.copy()
    out["Return"] = out.groupby("Ticker")[price_col].pct_change()
    return out


def add_yearmonth(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """Add YearMonth column formatted as YYYYMM string."""
    out = ensure_datetime_col(df, date_col, normalize=True)
    out["YearMonth"] = out[date_col].dt.strftime("%Y%m")
    return out


def standardize_rf_monthly(df_rf_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Return a dataframe with columns ['YearMonth', 'RF'] where YearMonth is str.
    Accepts either:
      - df_rf_monthly indexed by YearMonth, or
      - df_rf_monthly already containing a YearMonth column.
    """
    rf = df_rf_monthly.copy()

    if "RF" not in rf.columns:
        raise KeyError("Expected column 'RF' in df_rf_monthly.")

    if "YearMonth" not in rf.columns:
        rf = rf.reset_index()
        rf = rf.rename(columns={rf.columns[0]: "YearMonth"})

    rf["YearMonth"] = rf["YearMonth"].astype(str)

    return rf[["YearMonth", "RF"]].copy()


def standardize_rf_daily(df_rf_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Return a dataframe with columns ['Date', 'RF'] where Date is pandas Timestamp,
    normalized to midnight (00:00:00) for stable merging.

    This handles cases where df_rf_daily['Date'] is datetime.date objects.
    """
    rf = df_rf_daily.copy()

    if "Date" not in rf.columns:
        rf = rf.reset_index()
        if "Date" not in rf.columns:
            rf = rf.rename(columns={rf.columns[0]: "Date"})

    if not {"Date", "RF"}.issubset(rf.columns):
        raise KeyError("Expected df_rf_daily to have columns: 'Date' and 'RF'.")

    rf["Date"] = pd.to_datetime(rf["Date"], errors="coerce").dt.normalize()
    rf["RF"] = pd.to_numeric(rf["RF"], errors="coerce")

    return rf[["Date", "RF"]].copy()


# -------------------------
# Monthly universe prep
# -------------------------

def prepare_universe_monthly_10y(
    df_univ_monthly: pd.DataFrame,
    df_rf_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare monthly universe (non-destructive):
    - ensure Ticker column
    - Date -> Timestamp (normalized)
    - sort by (Ticker, Date)
    - compute Return from Close
    - drop rows where Return is NaN (first obs per ticker)
    - add YearMonth (YYYYMM str)
    - merge RF on YearMonth
    - compute Excess_return = Return - RF
    """
    df = sort_by_ticker_date(df_univ_monthly)

    df = compute_return(df, "Close")
    df = df.dropna(subset=["Return"]).copy()

    df = add_yearmonth(df, "Date")

    rf = standardize_rf_monthly(df_rf_monthly)
    df = df.merge(rf, on="YearMonth", how="left")

    df["Excess_return"] = df["Return"] - df["RF"]

    return df.reset_index(drop=True)


# -------------------------
# Daily universe prep
# -------------------------

def prepare_universe_daily_10y(
    df_init_univ_daily_10y: pd.DataFrame,
    df_rf_daily: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare daily universe (non-destructive):
    - ensure Ticker column
    - Date -> Timestamp (normalized)
    - sort by (Ticker, Date)
    - compute Return from Close
    - drop rows where Return is NaN (first obs per ticker)
    - merge RF on Date (Timestamp normalized on both sides)
    - forward-fill RF within ticker, matching existing notebook behavior
    - compute Excess_return = Return - RF
    """
    df = sort_by_ticker_date(df_init_univ_daily_10y)

    df = compute_return(df, "Close")
    df = df.dropna(subset=["Return"]).copy()

    rf = standardize_rf_daily(df_rf_daily)
    df = df.merge(rf, on="Date", how="left")

    df["RF"] = pd.to_numeric(df["RF"], errors="coerce")
    df["RF"] = df.groupby("Ticker", sort=False)["RF"].ffill()

    df["Excess_return"] = df["Return"] - df["RF"]

    return df.reset_index(drop=True)