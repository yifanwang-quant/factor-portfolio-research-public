from __future__ import annotations
"""
Loads universe and factor datasets from the project data 
folders and standardises factor labels, RF series, and 
ticker conventions.
"""
from pathlib import Path
import pandas as pd

import src.config as config_mod
from src.utils.io import read_csv

YF_SYMBOL_OVERRIDES = {
    "MMC": "MRSH",
}


PROCESSED_UNIVERSE_DIR: Path = config_mod.PROCESSED_DIR / "universe"
RAW_FACTORS_DIR: Path = config_mod.RAW_DIR / "factors"


def to_yf_ticker(ticker: str) -> str:
    return YF_SYMBOL_OVERRIDES.get(str(ticker).strip(), ticker)


# ----------------------------
# Universe loaders
# ----------------------------
def load_universe_monthly_10y() -> pd.DataFrame:
    """Monthly investable universe (10y), exactly as Cell 3 loads it."""
    return read_csv(
        PROCESSED_UNIVERSE_DIR / "df_init_univ_monthly_10y.csv",
        index_col=0,
    )


def load_universe_daily_10y() -> pd.DataFrame:
    """Daily investable universe (10y), exactly as Cell 4 loads it."""
    return read_csv(
        PROCESSED_UNIVERSE_DIR / "df_init_univ_daily_10y.csv",
        index_col=0,
    )


# ----------------------------
# Ken French style factor loaders
# ----------------------------
def _load_kf_factor_csv(filename: str, date_len: int) -> pd.DataFrame:
    """
    Load a Ken French style CSV that contains header notes and footer notes.
    Keeps only index rows whose string length equals `date_len`
    (6 for YYYYMM, 8 for YYYYMMDD).
    """
    df = read_csv(
        RAW_FACTORS_DIR / filename,
        skiprows=6,
        header=0,
        index_col=0,
    )

    idx = df.index.astype(str).str.strip()
    df.index = idx
    df = df[idx.str.len() == date_len].copy()
    return df


def _standardize_factor_df(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Standardize factor columns:
    - Extract RF (decimal) as separate df_rf
    - Drop SMB/CMA/RF if present
    - Rename WML/HML/RMW/Mkt-RF to Momentum/Value/Quality/Market
    - Convert all factors to decimals
    """
    df = df.copy()

    if "RF" not in df.columns:
        raise KeyError("RF column not found in factor dataset")
    df_rf = df[["RF"]].astype(float) / 100.0

    drop_cols = [c for c in ["SMB", "CMA", "RF"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    rename_map = {
        "WML": "Momentum",
        "HML": "Value",
        "RMW": "Quality",
        "Mkt-RF": "Market",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    df = df.astype(float) / 100.0
    return df, df_rf


def load_factors_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load monthly factors + RF and return standardized outputs:
    - df_factors_monthly (decimals, renamed)
    - df_rf_monthly (decimal)
    Index is 'YearMonth' (YYYYMM)
    """
    mom = _load_kf_factor_csv("Momentum_Factor_Monthly.csv", date_len=6)
    vq = _load_kf_factor_csv("Value and quality factors_Monthly.csv", date_len=6)

    mom.index.name = "YearMonth"
    vq.index.name = "YearMonth"
    df = mom.join(vq, how="inner")

    return _standardize_factor_df(df)


def load_factors_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load daily factors + RF.
    Returns:
      - df_factors_daily: index as datetime.date, columns renamed and in decimals
      - df_rf_daily: columns ['Date', 'RF'] where Date is datetime.date and RF is decimal
    """
    mom_8 = _load_kf_factor_csv("Momentum_Factor_Daily.csv", date_len=8)
    vq_8 = _load_kf_factor_csv("Value and quality factors_Daily.csv", date_len=8)

    if len(mom_8) > 0 and len(vq_8) > 0:
        mom = mom_8
        vq = vq_8
        mom.index = pd.to_datetime(mom.index.astype(str), format="%Y%m%d")
        vq.index = pd.to_datetime(vq.index.astype(str), format="%Y%m%d")
        mom.index.name = "Date"
        vq.index.name = "Date"
        df = mom.join(vq, how="inner")
    else:
        mom_6 = _load_kf_factor_csv("Momentum_Factor_Daily.csv", date_len=6)
        vq_6 = _load_kf_factor_csv("Value and quality factors_Daily.csv", date_len=6)
        mom_6.index.name = "Date"
        vq_6.index.name = "Date"
        df = mom_6.join(vq_6, how="inner")

    df_factors, df_rf = _standardize_factor_df(df)

    df_factors.index = pd.to_datetime(df_factors.index).date
    df_factors.index.name = "Date"

    df_rf_daily = df_rf.reset_index()
    if "Date" not in df_rf_daily.columns:
        df_rf_daily = df_rf_daily.rename(columns={df_rf_daily.columns[0]: "Date"})
    df_rf_daily["Date"] = pd.to_datetime(df_rf_daily["Date"]).dt.date

    return df_factors, df_rf_daily