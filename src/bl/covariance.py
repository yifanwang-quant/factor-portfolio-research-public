from __future__ import annotations
"""
Contains return-window, covariance, market-weight, 
risk-aversion, and equilibrium-prior calculations 
used by the Black-Litterman model.
"""
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.covariance import LedoitWolf

from src.utils.checks import require_columns


def build_bl_return_window(
    df_candidate_monthly_returns: pd.DataFrame,
    years: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Replicates the Cell 15 logic that:
    1) cleans/sorts monthly candidate returns
    2) keeps the latest `years` window
    3) pivots to wide returns indexed by YearMonth
    """
    require_columns(
        df_candidate_monthly_returns,
        ["Ticker", "Date", "Excess_return"],
        context="build_bl_return_window input",
    )

    df = df_candidate_monthly_returns.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "Ticker"])

    last_date = df["Date"].max()
    start_date = last_date - relativedelta(years=years) + relativedelta(days=1)

    mask = df["Date"].between(start_date, last_date)
    df_window = df.loc[mask].copy()

    df_window["YearMonth"] = df_window["Date"].dt.year * 100 + df_window["Date"].dt.month

    ret_wide = (
        df_window
        .pivot(index="YearMonth", columns="Ticker", values="Excess_return")
        .sort_index()
        .dropna(axis=1, how="all")
    )

    return df_window, ret_wide


def estimate_ledoit_wolf_covariance(
    ret_wide: pd.DataFrame,
    annualization_factor: float = 12.0,
) -> pd.DataFrame:
    """
    Estimate shrunk covariance matrix using Ledoit-Wolf and annualize it.
    """
    if ret_wide.empty:
        raise ValueError("ret_wide is empty in estimate_ledoit_wolf_covariance")

    X = ret_wide.to_numpy()
    lw = LedoitWolf().fit(X)
    shrunk_cov = lw.covariance_

    shrunk_cov_df = pd.DataFrame(
        shrunk_cov,
        index=ret_wide.columns,
        columns=ret_wide.columns,
    )

    return shrunk_cov_df * annualization_factor


def compute_market_cap_weights(
    df_candidates_mv: pd.DataFrame,
    tickers: list[str],
) -> pd.Series:
    """
    Build market-cap weights aligned to the covariance ticker order.
    """
    require_columns(
        df_candidates_mv,
        ["Ticker", "MV(USD)"],
        context="compute_market_cap_weights input",
    )

    caps = (
        df_candidates_mv[df_candidates_mv["Ticker"].isin(tickers)]
        .dropna(subset=["MV(USD)"])
        .copy()
    )

    w = (
        caps.set_index("Ticker")["MV(USD)"]
        .astype(float)
        .reindex(tickers)
        .fillna(0.0)
    )

    total = w.sum()
    if total <= 0:
        raise ValueError("Total market value is non-positive in compute_market_cap_weights")

    return w / total


def compute_market_portfolio_stats(
    w: pd.Series,
    df_sigma: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return:
    - aligned weight vector
    - aligned covariance matrix
    - market portfolio volatility
    """
    tickers = df_sigma.index.tolist()
    w_vec = w.reindex(tickers).astype(float).values
    sigma = df_sigma.loc[tickers, tickers].values

    sigma_mkt = np.sqrt(float(w_vec.T @ sigma @ w_vec))
    return w_vec, sigma, sigma_mkt


def compute_risk_aversion_from_market_portfolio(
    sigma_mkt: float,
    assumed_sharpe: float = 0.5,
) -> float:
    """
    Lambda = Sharpe / market volatility
    """
    if sigma_mkt <= 0:
        raise ValueError("sigma_mkt must be positive in compute_risk_aversion_from_market_portfolio")

    return assumed_sharpe / sigma_mkt


def compute_implied_equilibrium_returns(
    df_sigma: pd.DataFrame,
    w: pd.Series,
    lam: float,
) -> pd.Series:
    """
    Pi = lambda * Sigma * w
    """
    return df_sigma.dot(w) * lam