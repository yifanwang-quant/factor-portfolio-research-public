"""
Correlation-related metrics used for diversification analysis.

Extracted from Cell 6 of the original notebook.

This module only contains pure calculations:
- optional ETF exclusion
- return matrix preparation
- equal-weight construction
- weighted average pairwise correlation for the whole universe
- weighted per-security correlation
- multi-horizon correlation tables
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.utils.checks import require_columns

DEFAULT_PERIODS: Dict[str, int] = {
    "3M": 63,
    "6M": 126,
    "1Y": 252,
    "3Y": 756,
    "5Y": 1260,
    "10Y": 2520,
}

DEFAULT_PERIOD_WEIGHTS: Dict[str, float] = {
    "3M": 0.10,
    "6M": 0.15,
    "1Y": 0.20,
    "3Y": 0.20,
    "5Y": 0.15,
    "10Y": 0.20,
}


def prepare_returns_matrix(
    df_init_univ_daily_10y: pd.DataFrame,
    exclude_etfs: bool = True,
) -> pd.DataFrame:
    """
    Prepare a Date x Ticker return matrix from the daily universe dataframe.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Date", "Ticker", "Return"],
        context="prepare_returns_matrix input",
    )

    df = df_init_univ_daily_10y.copy()

    if exclude_etfs and "SecurityType" in df.columns:
        security_type = df["SecurityType"].astype(str).str.upper()
        df = df.loc[security_type != "ETF"].copy()
    else:
        df = df.copy()

    df_pivot = df.pivot(index="Date", columns="Ticker", values="Return")
    df_pivot = df_pivot.sort_index()

    return df_pivot


def equal_weights(columns: pd.Index) -> pd.Series:
    """
    Create 1/N equal weights for a given ticker index.
    """
    if len(columns) == 0:
        return pd.Series(dtype=float)

    return pd.Series(1.0 / len(columns), index=columns, dtype=float)


def weighted_avg_pairwise_corr(
    df_returns: pd.DataFrame,
    weights: pd.Series,
    lookback_days: int,
) -> float:
    """
    Compute weighted average pairwise correlation (excluding self-correlation).
    """
    if df_returns.empty:
        return np.nan

    corr_matrix = df_returns.tail(lookback_days).corr()
    w = weights.reindex(corr_matrix.index).fillna(0.0).values

    weighted_corr = 0.0
    total_weight = 0.0
    tickers = corr_matrix.index

    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            pair_weight = w[i] * w[j]
            corr_ij = corr_matrix.iloc[i, j]

            if pd.notna(corr_ij):
                weighted_corr += corr_ij * pair_weight
                total_weight += pair_weight

    return weighted_corr / total_weight if total_weight > 0 else np.nan


def weighted_corr_per_security(
    df_returns: pd.DataFrame,
    weights: pd.Series,
    lookback_days: int,
) -> pd.Series:
    """
    Compute per-security weighted correlation (excluding self-correlation).
    """
    if df_returns.empty:
        return pd.Series(dtype=float)

    corr_matrix = df_returns.tail(lookback_days).corr().copy()

    for i in range(len(corr_matrix)):
        corr_matrix.iat[i, i] = np.nan

    aligned_weights = weights.reindex(corr_matrix.columns).fillna(0.0)
    denominator = aligned_weights.sum() - aligned_weights

    weighted_corrs = (corr_matrix * aligned_weights).sum(axis=1) / denominator
    return weighted_corrs


def compute_universe_weighted_corr_results(
    df_returns: pd.DataFrame,
    weights: pd.Series,
    periods: Dict[str, int] | None = None,
) -> Dict[str, float]:
    """
    Compute whole-universe weighted average pairwise correlations for each horizon.
    """
    periods = periods or DEFAULT_PERIODS

    return {
        period: weighted_avg_pairwise_corr(df_returns, weights, days)
        for period, days in periods.items()
    }


def compute_universe_composite_weighted_corr(
    weighted_corr_results: Dict[str, float],
    period_weights: Dict[str, float] | None = None,
) -> float:
    """
    Compute the period-weighted composite pairwise correlation
    for the whole universe.
    """
    period_weights = period_weights or DEFAULT_PERIOD_WEIGHTS

    return sum(
        weighted_corr_results[p] * period_weights[p]
        for p in weighted_corr_results
    )


def compute_security_correlation_table(
    df_returns: pd.DataFrame,
    weights: pd.Series,
    periods: Dict[str, int] | None = None,
    period_weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Compute the multi-horizon weighted correlation table per security
    and the composite weighted correlation.
    """
    periods = periods or DEFAULT_PERIODS
    period_weights = period_weights or DEFAULT_PERIOD_WEIGHTS

    security_weighted_corr_dict = {
        period: weighted_corr_per_security(df_returns, weights, days)
        for period, days in periods.items()
    }

    security_corr_df = pd.DataFrame(security_weighted_corr_dict)

    security_corr_df["Composite"] = sum(
        security_corr_df[p] * period_weights[p]
        for p in periods
    )

    return security_corr_df