import numpy as np
import pandas as pd
from functools import reduce

from src.utils.checks import require_columns


from src.metrics.perf import (
    cumulative_return,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
)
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

    for metric in metric_weights.keys():
        df_hist_comp_score[metric] = (
            df_hist_comp_score[metric] * metric_weights[metric]
        )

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


def compute_correlation_score(
    df_init_univ_daily_10y: pd.DataFrame,
    exclude_etfs: bool = True,
    periods: dict | None = None,
    period_weights: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, float], float, pd.DataFrame]:
    """
    Replicate notebook Cell 6: stock selection by pairwise correlations.

    Parameters
    ----------
    df_init_univ_daily_10y : pd.DataFrame
        Expected to contain at least:
        - Date
        - Ticker
        - Return
        - SecurityType (optional, only needed if exclude_etfs=True and present)
    exclude_etfs : bool, default True
        If True and SecurityType exists, exclude ETFs.
    periods : dict, optional
        Lookback periods. Defaults to notebook values.
    period_weights : dict, optional
        Weights across periods. Defaults to notebook values.

    Returns
    -------
    tuple
        (
            df_corr_comp_score,
            weighted_corr_results,
            composite_weighted_corr,
            security_corr_df,
        )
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

#================

def _cross_sectional_zscore(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    """
    Cross-sectional z-score by group_col.
    Uses ddof=0 and falls back to divisor=1 if std == 0,
    matching the original notebook logic.
    """
    return df.groupby(group_col)[value_col].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else 1)
    )


def compute_time_weighted_score(df: pd.DataFrame, value_col: str, decay: float = 0.8) -> pd.DataFrame:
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
    Reproduce original notebook Cell 12:
    - merge combined and single-factor rolling regression results
    - compute cross-sectional z-scores by Date
    - compute exponentially time-weighted scores by Ticker
    - compute composite factor exposure score
    - rank descending

    Returns
    -------
    pd.DataFrame
        Equivalent to original df_factor_comp_score.
    """

    require_columns(
        rolling_results_quarterly_all,
        ["Ticker", "Date", "Alpha", "Beta_Market", "Beta_Quality"],
    )
    require_columns(
        rolling_results_qtrly_single,
        ["Ticker", "Date", "Alpha_Market", "Alpha_Value", "Alpha_Momentum", "Alpha_Quality"],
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

    # Cross-sectional z-scores for alpha columns
    for col in alpha_cols:
        df_all[f"{col}_z"] = _cross_sectional_zscore(df_all, "Date", col)

    # Handle beta column names after merge.
    # Original notebook used Beta_Market_x and Beta_Quality_x.
    # This preserves behavior if merge creates suffixes, but also works if not.
    beta_market_col = "Beta_Market_x" if "Beta_Market_x" in df_all.columns else "Beta_Market"
    beta_quality_col = "Beta_Quality_x" if "Beta_Quality_x" in df_all.columns else "Beta_Quality"

    df_all["Beta_Market_z"] = _cross_sectional_zscore(df_all, "Date", beta_market_col)
    df_all["Beta_Quality_z"] = _cross_sectional_zscore(df_all, "Date", beta_quality_col)

    # Time-weighted alpha z-score scores
    alpha_score_z = {
        col: compute_time_weighted_score(df_all, f"{col}_z", decay=decay)
        for col in alpha_cols
    }

    alpha_score_df = reduce(
        lambda left, right: pd.merge(left, right, on="Ticker"),
        alpha_score_z.values(),
    )

    # Time-weighted beta z-score scores
    beta_mkt_score = compute_time_weighted_score(df_all, "Beta_Market_z", decay=decay)
    beta_qlt_score = compute_time_weighted_score(df_all, "Beta_Quality_z", decay=decay)
    beta_scores = pd.merge(beta_mkt_score, beta_qlt_score, on="Ticker")

    # Final merge
    df_factor_comp_score = pd.merge(alpha_score_df, beta_scores, on="Ticker")

    # Composite score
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

    # Final sorting and ranking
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

# ==============

def compute_final_composite_score(
    df_hist_comp_score: pd.DataFrame,
    df_corr_comp_score: pd.DataFrame,
    df_factor_comp_score: pd.DataFrame,
    historical_perf_weight: float = 0.45,
    factor_exposure_weight: float = 0.35,
    pairwise_corr_weight: float = 0.20,
) -> pd.DataFrame:
    """
    Reproduce original notebook Cell 13 exactly:
    - merge component ranks by Ticker
    - compute weighted average rank
    - compute final rank from weighted average rank
    """

    rank_perf = df_hist_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_HistoricalPerf"}
    )

    rank_factor = df_factor_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_FactorExposure"}
    )

    rank_corr = df_corr_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_PairwiseCorr"}
    )

    df_final_comp_score = (
        rank_perf
        .merge(rank_factor, on="Ticker", how="inner")
        .merge(rank_corr, on="Ticker", how="inner")
    )

    df_final_comp_score["Weighted_Avg_Rank"] = (
        df_final_comp_score["Rank_HistoricalPerf"] * historical_perf_weight
        + df_final_comp_score["Rank_FactorExposure"] * factor_exposure_weight
        + df_final_comp_score["Rank_PairwiseCorr"] * pairwise_corr_weight
    )

    df_final_comp_score = df_final_comp_score.assign(
        Final_Rank=df_final_comp_score["Weighted_Avg_Rank"]
        .rank(ascending=True, method="min")
        .astype(int)
    ).sort_values(by="Final_Rank").reset_index(drop=True)

    return df_final_comp_score