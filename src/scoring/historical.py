from __future__ import annotations

"""
Historical risk-return scoring utilities.

This module reproduces the notebook logic used to rank securities from
multi-horizon performance metrics such as return, Sharpe, Sortino,
and max drawdown.
"""

import numpy as np
import pandas as pd

from src.metrics.perf import (
    cumulative_return,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from src.utils.checks import require_columns


def compute_risk_return_score(df_init_univ_daily_10y: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the historical risk-return composite score from notebook Cell 5.

    Parameters
    ----------
    df_init_univ_daily_10y : pd.DataFrame
        Daily universe dataframe containing at least:
        - Ticker
        - Date
        - Return
        - Excess_return

    Returns
    -------
    pd.DataFrame
        Ticker-level score table containing metric ranks, composite score,
        normalised composite score, and final rank.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Ticker", "Date", "Return", "Excess_return"],
        context="compute_risk_return_score input",
    )

    periods = {
        "3M": 63,
        "6M": 126,
        "1Y": 252,
        "3Y": 756,
        "5Y": 1260,
        "10Y": 2520,
    }
    period_weights = {
        "3M": 0.10,
        "6M": 0.15,
        "1Y": 0.20,
        "3Y": 0.20,
        "5Y": 0.15,
        "10Y": 0.20,
    }
    metric_weights = {
        "Annualized Return": 0.30,
        "Sharpe Ratio": 0.30,
        "Sortino Ratio": 0.20,
        "Max Drawdown": 0.20,
    }

    df = df_init_univ_daily_10y.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"])

    metrics_data = []
    for ticker, df_ticker in df.groupby("Ticker"):
        for period_name, window in periods.items():
            recent = df_ticker[-window:] if len(df_ticker) > 0 else np.array([])
            if len(recent) == 0:
                continue

            metrics_data.append(
                {
                    "Ticker": ticker,
                    "Period": period_name,
                    "Annualized Return": cumulative_return(recent["Return"], True),
                    "Sharpe Ratio": sharpe_ratio(recent["Excess_return"], True),
                    "Sortino Ratio": sortino_ratio(recent["Excess_return"], True),
                    "Max Drawdown": max_drawdown(recent["Return"]),
                }
            )

    metrics_df = pd.DataFrame(metrics_data)

    if metrics_df.empty:
        return pd.DataFrame(
            columns=[
                "Ticker",
                "Annualized Return",
                "Sharpe Ratio",
                "Sortino Ratio",
                "Max Drawdown",
                "Composite Score",
                "Composite Score Normalized",
                "Rank",
            ]
        )

    z_scores = metrics_df.copy()

    # Standardise each metric within each lookback horizon.
    for metric in metric_weights:
        for period_name in periods:
            mask = metrics_df["Period"] == period_name
            mean_val = metrics_df.loc[mask, metric].mean()
            std_val = metrics_df.loc[mask, metric].std(ddof=1)

            metrics_df.loc[mask, f"{metric}_mean"] = mean_val
            metrics_df.loc[mask, f"{metric}_std"] = std_val

            z_scores.loc[mask, metric] = (
                metrics_df.loc[mask, metric] - mean_val
            ) / (std_val + 1e-9)

    metric_scores = []
    for metric in metric_weights:
        for ticker in z_scores["Ticker"].unique():
            df_ticker = z_scores[z_scores["Ticker"] == ticker]

            weighted_z = 0.0
            for period_name, weight in period_weights.items():
                value = df_ticker.loc[df_ticker["Period"] == period_name, metric]

                # Match notebook fallback for missing horizons.
                score = -3.0 if value.empty else value.mean()
                weighted_z += score * weight

            metric_scores.append(
                {"Ticker": ticker, "Metric": metric, "Weighted Z": weighted_z}
            )

    metric_scores_df = pd.DataFrame(metric_scores)

    metric_scores_pivot = (
        metric_scores_df.pivot(index="Ticker", columns="Metric", values="Weighted Z")
        .reset_index()
    )
    df_hist_comp_score = metric_scores_pivot.copy()

    df_hist_comp_score["Annualized Return"] = df_hist_comp_score[
        "Annualized Return"
    ].rank(ascending=False, method="first")
    df_hist_comp_score["Sharpe Ratio"] = df_hist_comp_score[
        "Sharpe Ratio"
    ].rank(ascending=False, method="first")
    df_hist_comp_score["Sortino Ratio"] = df_hist_comp_score[
        "Sortino Ratio"
    ].rank(ascending=False, method="first")
    df_hist_comp_score["Max Drawdown"] = df_hist_comp_score[
        "Max Drawdown"
    ].rank(ascending=False, method="first")

    for metric, weight in metric_weights.items():
        df_hist_comp_score[metric] = df_hist_comp_score[metric] * weight

    df_hist_comp_score["Composite Score"] = df_hist_comp_score[
        list(metric_weights.keys())
    ].sum(axis=1)

    score_range = (
        df_hist_comp_score["Composite Score"].max()
        - df_hist_comp_score["Composite Score"].min()
    )

    if score_range == 0:
        df_hist_comp_score["Composite Score Normalized"] = 100.0
    else:
        df_hist_comp_score["Composite Score Normalized"] = 100 * (
            (
                df_hist_comp_score["Composite Score"]
                - df_hist_comp_score["Composite Score"].min()
            )
            / score_range
        )

    df_hist_comp_score["Rank"] = (
        df_hist_comp_score["Composite Score Normalized"]
        .rank(ascending=False)
        .astype(int)
    )

    df_hist_comp_score = (
        df_hist_comp_score.sort_values("Rank", ascending=True).reset_index(drop=True)
    )

    return df_hist_comp_score