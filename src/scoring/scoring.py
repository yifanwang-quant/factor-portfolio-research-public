import numpy as np
import pandas as pd

from src.metrics.perf import (
    cumulative_return,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
)
from src.utils.checks import require_columns


def compute_risk_return_score(df_init_univ_daily_10y: pd.DataFrame) -> pd.DataFrame:
    """
    Replicate notebook Cell 5: risk return metrics composite scoring.

    Parameters
    ----------
    df_init_univ_daily_10y : pd.DataFrame
        Expected to contain at least:
        - Ticker
        - Date
        - Return
        - Excess_return

    Returns
    -------
    pd.DataFrame
        Risk-return composite score dataframe with columns:
        - Ticker
        - Annualized Return
        - Sharpe Ratio
        - Sortino Ratio
        - Max Drawdown
        - Composite Score
        - Composite Score Normalized
        - Rank
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Ticker", "Date", "Return", "Excess_return"],
        context="compute_risk_return_score input",
    )

    # --- Periods and weights ---
    periods = {
        "3M": 63,
        "6M": 126,
        "1Y": 252,
        "3Y": 756,
        "5Y": 1260,
        "10Y": 2520,
    }
    period_weights = {
        "3M": 0.1,
        "6M": 0.15,
        "1Y": 0.2,
        "3Y": 0.2,
        "5Y": 0.15,
        "10Y": 0.2,
    }
    metric_weights = {
        "Annualized Return": 0.3,
        "Sharpe Ratio": 0.3,
        "Sortino Ratio": 0.2,
        "Max Drawdown": 0.2,
    }

    # --- Step 1: Compute metrics for each ticker & period ---
    df = df_init_univ_daily_10y.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"])

    metrics_data = []
    for ticker, df_t in df.groupby("Ticker"):
        for period_name, window in periods.items():
            recent = df_t[-window:] if len(df_t) > 0 else np.array([])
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

    # --- Step 2: Z-score normalization per period ---
    z_scores = metrics_df.copy()
    for metric in metric_weights.keys():
        for period_name in periods.keys():
            mask = metrics_df["Period"] == period_name
            mean_val = metrics_df.loc[mask, metric].mean()
            std_val = metrics_df.loc[mask, metric].std(ddof=1)

            metrics_df.loc[mask, metric + "_mean"] = mean_val
            metrics_df.loc[mask, metric + "_std"] = std_val

            # Preserve notebook behavior exactly
            if period_name == "6M":
                df_sr = metrics_df.loc[mask, :]

            z_scores.loc[mask, metric] = (
                metrics_df.loc[mask, metric] - mean_val
            ) / (std_val + 1e-9)

    # --- Step 3: Period-weighted Z-score for each metric ---
    metric_scores = []
    for metric in metric_weights.keys():
        for ticker in z_scores["Ticker"].unique():
            df_t = z_scores[z_scores["Ticker"] == ticker]

            weighted_z = 0
            for p, w in period_weights.items():
                val = df_t.loc[df_t["Period"] == p, metric]
                if val.empty:
                    score = -3.0
                else:
                    score = val.mean()

                weighted_z += score * w

            metric_scores.append(
                {"Ticker": ticker, "Metric": metric, "Weighted Z": weighted_z}
            )

    metric_scores_df = pd.DataFrame(metric_scores)

    # --- Step 4: Rank each metric across universe ---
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

    # --- Step 5: Compute composite score and rank ---
    for metric in metric_weights.keys():
        df_hist_comp_score[metric] = (
            df_hist_comp_score[metric] * metric_weights[metric]
        )

    df_hist_comp_score["Composite Score"] = df_hist_comp_score[
        list(metric_weights.keys())
    ].sum(axis=1)

    # Normalize to 0-100
    df_hist_comp_score["Composite Score Normalized"] = 100 * (
        (
            df_hist_comp_score["Composite Score"]
            - df_hist_comp_score["Composite Score"].min()
        )
        / (
            df_hist_comp_score["Composite Score"].max()
            - df_hist_comp_score["Composite Score"].min()
        )
    )

    # Final composite rank (1 = best)
    df_hist_comp_score["Rank"] = (
        df_hist_comp_score["Composite Score Normalized"]
        .rank(ascending=False)
        .astype(int)
    )

    # Sort by best composite rank
    df_hist_comp_score = (
        df_hist_comp_score.sort_values("Rank", ascending=True).reset_index(drop=True)
    )

    return df_hist_comp_score