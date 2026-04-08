from __future__ import annotations

from functools import reduce

import numpy as np
import pandas as pd

from src.utils.checks import require_columns


def _cross_sectional_zscore(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> pd.Series:
    """
    Cross-sectional z-score by group_col.
    Uses ddof=0 and falls back to divisor=1 if std == 0,
    matching the original notebook logic.
    """
    return df.groupby(group_col)[value_col].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else 1)
    )


def compute_time_weighted_score(
    df: pd.DataFrame,
    value_col: str,
    decay: float = 0.8,
) -> pd.DataFrame:
    """
    Compute exponentially time-weighted score per ticker for one column.
    Matches the original notebook logic.
    """
    scores = []

    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date")
        n = len(group)
        weights = np.array([decay ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()
        score = np.sum(group[value_col].values * weights)
        scores.append((ticker, score))

    return pd.DataFrame(scores, columns=["Ticker", f"{value_col}_score"])


def compute_factor_exposure_score(
    rolling_results_quarterly_all: pd.DataFrame,
    rolling_results_qtrly_single: pd.DataFrame,
    decay: float = 0.8,
) -> pd.DataFrame:
    """
    Reproduce original notebook Cell 12 exactly.
    """
    require_columns(
        rolling_results_quarterly_all,
        ["Ticker", "Date", "Alpha", "Beta_Market", "Beta_Quality"],
        context="compute_factor_exposure_score combined input",
    )
    require_columns(
        rolling_results_qtrly_single,
        [
            "Ticker",
            "Date",
            "Alpha_Market",
            "Alpha_Value",
            "Alpha_Momentum",
            "Alpha_Quality",
        ],
        context="compute_factor_exposure_score single-factor input",
    )

    df_all = pd.merge(
        rolling_results_quarterly_all,
        rolling_results_qtrly_single,
        on=["Ticker", "Date"],
        how="inner",
    ).copy()

    alpha_cols = [
        "Alpha",
        "Alpha_Market",
        "Alpha_Value",
        "Alpha_Momentum",
        "Alpha_Quality",
    ]

    for col in alpha_cols:
        df_all[f"{col}_z"] = _cross_sectional_zscore(df_all, "Date", col)

    beta_market_col = "Beta_Market_x" if "Beta_Market_x" in df_all.columns else "Beta_Market"
    beta_quality_col = "Beta_Quality_x" if "Beta_Quality_x" in df_all.columns else "Beta_Quality"

    df_all["Beta_Market_z"] = _cross_sectional_zscore(df_all, "Date", beta_market_col)
    df_all["Beta_Quality_z"] = _cross_sectional_zscore(df_all, "Date", beta_quality_col)

    alpha_score_z = {
        col: compute_time_weighted_score(df_all, f"{col}_z", decay=decay)
        for col in alpha_cols
    }

    alpha_score_df = reduce(
        lambda left, right: pd.merge(left, right, on="Ticker"),
        alpha_score_z.values(),
    )

    beta_mkt_score = compute_time_weighted_score(df_all, "Beta_Market_z", decay=decay)
    beta_qlt_score = compute_time_weighted_score(df_all, "Beta_Quality_z", decay=decay)
    beta_scores = pd.merge(beta_mkt_score, beta_qlt_score, on="Ticker")

    df_factor_comp_score = pd.merge(alpha_score_df, beta_scores, on="Ticker")

    df_factor_comp_score["CompositeScore"] = (
        0.5 * df_factor_comp_score["Alpha_z_score"]
        + 0.3
        * df_factor_comp_score[
            [
                "Alpha_Market_z_score",
                "Alpha_Value_z_score",
                "Alpha_Momentum_z_score",
                "Alpha_Quality_z_score",
            ]
        ].mean(axis=1)
        - 0.2 * df_factor_comp_score["Beta_Market_z_score"]
        + 0.2 * df_factor_comp_score["Beta_Quality_z_score"]
    )

    df_factor_comp_score = (
        df_factor_comp_score.sort_values("CompositeScore", ascending=False)
        .reset_index(drop=True)
    )

    df_factor_comp_score = (
        df_factor_comp_score.assign(
            Rank=df_factor_comp_score["CompositeScore"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        .sort_values(by="Rank")
        .reset_index(drop=True)
    )

    return df_factor_comp_score