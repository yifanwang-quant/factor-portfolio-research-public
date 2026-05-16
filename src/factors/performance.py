from __future__ import annotations
"""
Prepares factor return datasets and calculates factor-level
performance, rolling risk/return metrics, and market-factor 
rolling regressions.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from src.metrics.perf import cumulative_return, sharpe_ratio, volatility, max_drawdown
from src.utils.checks import require_columns


DEFAULT_FACTORS = ["Momentum", "Market", "Value", "Quality"]


def prepare_factor_return_data(
    df_factors_daily: pd.DataFrame,
    df_rf_daily: pd.DataFrame,
    factors: list[str] | None = None,
    period_days: int = 2520,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare factor total returns and factor excess returns.

    Keeps notebook behavior:
    - if Date is index, reset it
    - use trailing period_days rows
    - Market total return = Market excess return + RF
    """
    if factors is None:
        factors = DEFAULT_FACTORS.copy()

    factors_df = df_factors_daily.copy()
    rf_df = df_rf_daily.copy()

    if "Date" not in factors_df.columns:
        factors_df = factors_df.reset_index()

    if "Date" not in rf_df.columns:
        rf_df = rf_df.reset_index()

    require_columns(
        factors_df,
        ["Date", *factors],
        context="prepare_factor_return_data factors",
    )
    require_columns(
        rf_df,
        ["Date", "RF"],
        context="prepare_factor_return_data rf",
    )

    factor_returns = (
        factors_df[-period_days:]
        .merge(rf_df, on="Date")
        .assign(Market=lambda x: x["Market"] + x["RF"])
        .drop(columns=["RF"])
        .set_index("Date")
    )

    factor_excess_returns = factor_returns.merge(rf_df, on="Date")
    factor_excess_returns.loc[:, factors] = (
        factor_excess_returns.loc[:, factors]
        .sub(factor_excess_returns["RF"], axis=0)
    )
    factor_excess_returns = (
        factor_excess_returns
        .drop(columns="RF")
        .set_index("Date")
    )

    return factor_returns, factor_excess_returns


def compute_cumulative_factor_returns(factor_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative returns for factor portfolios.
    """
    return (1 + factor_returns).cumprod() - 1


def compute_factor_performance_report(
    factor_returns: pd.DataFrame,
    factor_excess_returns: pd.DataFrame,
    factors: list[str] | None = None,
) -> pd.DataFrame:
    """
    Replicate notebook factor performance report.
    """
    if factors is None:
        factors = DEFAULT_FACTORS.copy()

    report_data = []
    for col in factors:
        ann_ret = cumulative_return(factor_returns[col], True)
        ann_vol = volatility(factor_returns[col], True)
        sharpe = sharpe_ratio(factor_excess_returns[col], True)
        mdd = max_drawdown(factor_returns[col])
        report_data.append([ann_ret, ann_vol, sharpe, mdd])

    return pd.DataFrame(
        report_data,
        index=factors,
        columns=["Ann. Return", "Ann. Vol", "Ann. Sharpe Ratio", "Max Drawdown"],
    )


def rolling_factor_metrics(
    df_returns: pd.DataFrame,
    window: int = 252 * 5,
    ann_factor: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Rolling annualized return / vol / Sharpe.
    """
    rolling_mean = df_returns.rolling(window).mean() * ann_factor
    rolling_vol = df_returns.rolling(window).std() * np.sqrt(ann_factor)
    rolling_sharpe = rolling_mean / rolling_vol
    return rolling_mean.dropna(), rolling_vol.dropna(), rolling_sharpe.dropna()


def rolling_alpha_beta_sm(
    y: pd.Series,
    x: pd.Series,
    w: int,
    full_index: pd.Index,
    market_col: str = "Market",
) -> tuple[pd.Series, pd.Series]:
    """
    Rolling alpha/beta helper using statsmodels RollingOLS.
    """
    tmp = pd.concat([y, x], axis=1).dropna()
    y_clean = tmp.iloc[:, 0]
    X = sm.add_constant(tmp.iloc[:, 1])

    rols = RollingOLS(y_clean, X, window=w)
    res = rols.fit(params_only=True)
    params = res.params

    alpha = params["const"].reindex(full_index)
    beta = params[market_col].reindex(full_index)
    return alpha, beta


def compute_factor_market_rolling_regression(
    factor_excess_returns: pd.DataFrame,
    window: int = 252,
    annualize_alpha: bool = True,
    periods_per_year: int = 252,
    sample_quarter_end: bool = True,
    market_col: str = "Market",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Rolling factor regression against the market factor.

    Returns:
    - alphas_df: daily rolling alpha series
    - betas_df: daily rolling beta series
    - alphas_plot: sampled output for plotting
    - betas_plot: sampled output for plotting
    """
    df = factor_excess_returns.copy().sort_index()
    df = df.asfreq("B")

    factor_cols = [c for c in df.columns if c != market_col]

    alphas: dict[str, pd.Series] = {}
    betas: dict[str, pd.Series] = {}

    for factor in factor_cols:
        a, b = rolling_alpha_beta_sm(
            df[factor].rename(factor),
            df[market_col],
            window,
            full_index=df.index,
            market_col=market_col,
        )
        if annualize_alpha:
            a = a * periods_per_year
        alphas[factor] = a
        betas[factor] = b

    alphas_df = pd.DataFrame(alphas, index=df.index)
    betas_df = pd.DataFrame(betas, index=df.index)

    if sample_quarter_end:
        alphas_plot = alphas_df.resample("QE").last().dropna(how="all")
        betas_plot = betas_df.resample("QE").last().dropna(how="all")
    else:
        alphas_plot = alphas_df
        betas_plot = betas_df

    return alphas_df, betas_df, alphas_plot, betas_plot