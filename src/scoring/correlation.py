from __future__ import annotations
"""
Builds the diversification score by measuring each 
security’s weighted average correlation to the rest of 
the universe.
"""
import numpy as np
import pandas as pd

from src.metrics.correlation import (
    DEFAULT_PERIODS,
    DEFAULT_PERIOD_WEIGHTS,
    prepare_returns_matrix,
    equal_weights,
    compute_universe_weighted_corr_results,
    compute_universe_composite_weighted_corr,
    compute_security_correlation_table,
)
from src.utils.checks import require_columns


def compute_correlation_score(
    df_init_univ_daily_10y: pd.DataFrame,
    exclude_etfs: bool = True,
    periods: dict | None = None,
    period_weights: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, float], float, pd.DataFrame]:
    """
    Replicate notebook Cell 6: stock selection by pairwise correlations.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Date", "Ticker", "Return"],
        context="compute_correlation_score input",
    )

    periods = periods or DEFAULT_PERIODS
    period_weights = period_weights or DEFAULT_PERIOD_WEIGHTS

    df_returns = prepare_returns_matrix(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        exclude_etfs=exclude_etfs,
    )

    if df_returns.empty or len(df_returns.columns) == 0:
        empty_rank = pd.DataFrame(
            columns=["Ticker", "Composite_Weighted_Corr", "Rank"]
        )
        empty_security = pd.DataFrame(
            columns=list(periods.keys()) + ["Composite"]
        )
        return empty_rank, {}, np.nan, empty_security

    weights = equal_weights(df_returns.columns)

    weighted_corr_results = compute_universe_weighted_corr_results(
        df_returns=df_returns,
        weights=weights,
        periods=periods,
    )

    composite_weighted_corr = compute_universe_composite_weighted_corr(
        weighted_corr_results=weighted_corr_results,
        period_weights=period_weights,
    )

    security_corr_df = compute_security_correlation_table(
        df_returns=df_returns,
        weights=weights,
        periods=periods,
        period_weights=period_weights,
    )

    df_corr_comp_score = (
        security_corr_df["Composite"]
        .sort_values(ascending=False)
        .reset_index()
    )
    df_corr_comp_score.columns = ["Ticker", "Composite_Weighted_Corr"]

    df_corr_comp_score = (
        df_corr_comp_score.assign(
            Rank=df_corr_comp_score["Composite_Weighted_Corr"]
            .rank(ascending=True, method="min")
            .astype(int)
        )
        .sort_values(by="Rank")
        .reset_index(drop=True)
    )

    return (
        df_corr_comp_score,
        weighted_corr_results,
        composite_weighted_corr,
        security_corr_df,
    )