from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from src.utils.checks import require_columns


DEFAULT_FACTORS = ["Market", "Value", "Momentum", "Quality"]


def _sample_to_rebalance(
    group: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    sampled = []
    for d in rebalance_dates:
        eligible = group[group["Date"] <= d]
        if not eligible.empty:
            sampled.append(eligible.iloc[-1])
    return pd.DataFrame(sampled)


def sample_to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sample each ticker to the last available row on or before each quarter end.
    """
    require_columns(df, ["Ticker", "Date"], context="sample_to_quarterly input")

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])

    rebalance_dates = pd.date_range(
        start=out["Date"].min(),
        end=out["Date"].max(),
        freq="QE",
    )

    sampled = []
    for ticker, grp in out.groupby("Ticker", sort=False):
        grp = grp.sort_values("Date")
        sampled_grp = _sample_to_rebalance(grp, rebalance_dates)
        if not sampled_grp.empty:
            sampled.append(sampled_grp)

    if not sampled:
        return pd.DataFrame(columns=out.columns)

    return pd.concat(sampled, ignore_index=True)


def prepare_equity_factor_data(
    df_init_univ_daily_10y: pd.DataFrame,
    df_factors_daily: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge daily universe data with factor data and filter out ETFs.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Date", "Ticker", "SecurityType", "Excess_return"],
        context="daily universe input",
    )
    require_columns(
        df_factors_daily,
        ["Date", "Momentum", "Market", "Value", "Quality"],
        context="daily factor input",
    )

    factors_df = df_factors_daily.copy().reset_index(drop=True)
    universe_df = df_init_univ_daily_10y.copy()

    factors_df["Date"] = pd.to_datetime(factors_df["Date"])
    universe_df["Date"] = pd.to_datetime(universe_df["Date"])

    merged = pd.merge(
        universe_df,
        factors_df,
        on="Date",
        how="left",
    )

    merged = merged.dropna(subset=["Momentum", "Market", "Value", "Quality"])
    merged["Date"] = pd.to_datetime(merged["Date"])
    merged = merged.sort_values(["Ticker", "Date"])

    return merged[merged["SecurityType"] != "ETF"].copy()


def rolling_fama_french_daily(
    group: pd.DataFrame,
    ticker: str,
    factors: list[str],
    window: int = 252,
    step: int = 1,
) -> pd.DataFrame:
    """
    Rolling multi-factor OLS regression for one ticker.
    """
    group = group[["Date", "Excess_return", *factors]].copy()

    results = []
    returns = group["Excess_return"].values
    x = group[factors].values
    dates = group["Date"].values

    x_const = sm.add_constant(x)

    for start in range(0, len(group) - window + 1, step):
        end = start + window
        y_win = returns[start:end]
        x_win = x_const[start:end]

        model = sm.OLS(y_win, x_win).fit()

        row = {
            "Ticker": ticker,
            "Date": dates[end - 1],
            "Alpha": model.params[0] * 252,
            "R2": model.rsquared,
        }

        for i, factor in enumerate(factors, start=1):
            row[f"Beta_{factor}"] = model.params[i]

        results.append(row)

    return pd.DataFrame(results)


def run_factor_regression_combined(
    df_eqy_holding_factor_daily_10y: pd.DataFrame,
    factors: list[str] | None = None,
    window: int = 252,
    step: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run rolling multi-factor regression for all tickers.
    Returns:
    - daily rolling results
    - quarter-end sampled results
    """
    if factors is None:
        factors = DEFAULT_FACTORS.copy()

    require_columns(
        df_eqy_holding_factor_daily_10y,
        ["Ticker", "Date", "Excess_return", *factors],
        context="combined factor regression input",
    )

    df = df_eqy_holding_factor_daily_10y.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"])

    results = []
    for ticker, g in df.groupby("Ticker", sort=False):
        out = rolling_fama_french_daily(
            group=g.copy(),
            ticker=ticker,
            factors=factors,
            window=window,
            step=step,
        )
        if not out.empty:
            results.append(out)

    if results:
        rolling_results_daily_all = pd.concat(results, ignore_index=True)
    else:
        rolling_results_daily_all = pd.DataFrame()

    if rolling_results_daily_all.empty:
        rolling_results_quarterly_all = pd.DataFrame()
    else:
        rolling_results_quarterly_all = sample_to_quarterly(rolling_results_daily_all)

    return rolling_results_daily_all, rolling_results_quarterly_all


def rolling_single_factor_regression_wide(
    df: pd.DataFrame,
    factors: list[str],
    return_col: str = "Excess_return",
    window: int = 252,
    step: int = 1,
) -> pd.DataFrame:
    """
    Rolling single-factor regressions for each ticker and factor, wide output.
    """
    require_columns(
        df,
        ["Ticker", "Date", return_col, *factors],
        context="single factor regression input",
    )

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values(["Ticker", "Date"])

    results = []

    for ticker, grp in out.groupby("Ticker", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        dates = grp["Date"].values
        y_all = grp[return_col].values.reshape(-1, 1)

        for start in range(0, len(grp) - window + 1, step):
            end = start + window
            date_end = dates[end - 1]

            row = {"Date": date_end, "Ticker": ticker}

            for factor in factors:
                x_win = grp[factor].iloc[start:end].values.reshape(-1, 1)
                y_win = y_all[start:end]

                reg = LinearRegression(fit_intercept=True).fit(x_win, y_win)
                row[f"Alpha_{factor}"] = reg.intercept_[0]
                row[f"Beta_{factor}"] = reg.coef_[0][0]

            results.append(row)

    return pd.DataFrame(results)


def run_single_factor_regression(
    df: pd.DataFrame,
    factors: list[str],
    return_col: str = "Excess_return",
    window: int = 252,
    step: int = 1,
) -> pd.DataFrame:
    """
    Backward-compatible wrapper used by the notebook.
    """
    return rolling_single_factor_regression_wide(
        df=df,
        factors=factors,
        return_col=return_col,
        window=window,
        step=step,
    )


def run_factor_regression_separate(
    df_eqy_holding_factor_daily_10y: pd.DataFrame,
    factors: list[str] | None = None,
    return_col: str = "Excess_return",
    window: int = 252,
    step: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run rolling single-factor regressions for all tickers.
    Returns:
    - daily results
    - quarter-end sampled results
    """
    if factors is None:
        factors = DEFAULT_FACTORS.copy()

    rolling_results_daily_single = rolling_single_factor_regression_wide(
        df=df_eqy_holding_factor_daily_10y,
        factors=factors,
        return_col=return_col,
        window=window,
        step=step,
    )

    rolling_results_qtrly_single = sample_to_quarterly(rolling_results_daily_single)

    return rolling_results_daily_single, rolling_results_qtrly_single