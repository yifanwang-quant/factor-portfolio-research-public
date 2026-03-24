import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from src.utils.checks import require_columns


def _sample_to_rebalance(group: pd.DataFrame, rebalance_dates: pd.DatetimeIndex) -> pd.DataFrame:
    sampled = []
    for d in rebalance_dates:
        eligible = group[group["Date"] <= d]
        if not eligible.empty:
            sampled.append(eligible.iloc[-1])
    return pd.DataFrame(sampled)


def sample_to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sample each ticker's time series to the last available observation
    on or before each quarter end.
    """
    require_columns(df, ["Ticker", "Date"], context="quarterly sampling input")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    rebalance_dates = pd.date_range(
        start=df["Date"].min(),
        end=df["Date"].max(),
        freq="QE",
    )

    sampled = []
    for ticker, grp in df.groupby("Ticker"):
        grp = grp.sort_values("Date")
        for date in rebalance_dates:
            subset = grp[grp["Date"] <= date]
            if not subset.empty:
                sampled.append(subset.iloc[-1])

    return pd.DataFrame(sampled).reset_index(drop=True)


def prepare_equity_factor_data(
    df_init_univ_daily_10y: pd.DataFrame,
    df_factors_daily: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge daily holding data with factor data and filter out ETFs.
    Keeps behavior close to the original notebook.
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

    df_factors_daily = df_factors_daily.copy().reset_index(drop=True)
    df_init_univ_daily_10y = df_init_univ_daily_10y.copy()

    df_factors_daily["Date"] = pd.to_datetime(df_factors_daily["Date"])
    df_init_univ_daily_10y["Date"] = pd.to_datetime(df_init_univ_daily_10y["Date"])

    df_holding_factor_daily_10y = pd.merge(
        df_init_univ_daily_10y,
        df_factors_daily,
        on="Date",
        how="left",
    )

    df_holding_factor_daily_10y = df_holding_factor_daily_10y.dropna(
        subset=["Momentum", "Market", "Value", "Quality"]
    )

    df_holding_factor_daily_10y["Date"] = pd.to_datetime(df_holding_factor_daily_10y["Date"])
    df_holding_factor_daily_10y = df_holding_factor_daily_10y.sort_values(["Ticker", "Date"])

    df_eqy_holding_factor_daily_10y = df_holding_factor_daily_10y[
        df_holding_factor_daily_10y["SecurityType"] != "ETF"
    ].copy()

    return df_eqy_holding_factor_daily_10y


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
    group = group[["Date", "Excess_return"] + factors].copy()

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
    Run rolling multi-factor regression for all tickers and return:
    1) daily rolling regression results
    2) quarter-end sampled results
    """
    if factors is None:
        factors = ["Market", "Value", "Momentum", "Quality"]

    require_columns(
        df_eqy_holding_factor_daily_10y,
        ["Ticker", "Date", "Excess_return"] + factors,
        context="combined factor regression input",
    )

    df = df_eqy_holding_factor_daily_10y.copy()

    # print("STEP 1")
    # print("df columns:", df.columns.tolist())
    # print("df index names:", df.index.names)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"])

    # print(df.columns)
    # print(df.index.names)

    results = []

    for ticker, g in df.groupby("Ticker", sort=False):
        # print("STEP 2 ticker:", ticker)
        # print("group columns:", g.columns.tolist())
        g = g.copy()
        out = rolling_fama_french_daily(
            group=g,
            ticker=ticker,
            factors=factors,
            window=window,
            step=step,
        )
        # print("STEP 3 output columns:", out.columns.tolist())
        results.append(out)

    rolling_results_daily_all = pd.concat(results, ignore_index=True)

    # print("STEP 4")
    # print("rolling_results_daily_all columns:", rolling_results_daily_all.columns.tolist())

    if rolling_results_daily_all.empty:
        rolling_results_quarterly_all = pd.DataFrame()
    else:
        rebalance_dates = pd.date_range(
            start=rolling_results_daily_all["Date"].min(),
            end=rolling_results_daily_all["Date"].max(),
            freq="QE",
        )

        quarterly_results = []

        for ticker, g in rolling_results_daily_all.groupby("Ticker", sort=False):
            g = g.copy()
            sampled = _sample_to_rebalance(g, rebalance_dates)
            if not sampled.empty:
                quarterly_results.append(sampled)

        if quarterly_results:
            rolling_results_quarterly_all = pd.concat(quarterly_results, ignore_index=True)
        else:
            rolling_results_quarterly_all = pd.DataFrame()

    return rolling_results_daily_all, rolling_results_quarterly_all


def rolling_single_factor_regression_wide(
    df: pd.DataFrame,
    factors: list[str],
    return_col: str = "Excess_return",
    window: int = 252,
    step: int = 1,
) -> pd.DataFrame:
    """
    Rolling single-factor regressions for each ticker and each factor,
    returned in wide format.
    """
    require_columns(
        df,
        ["Ticker", "Date", return_col] + factors,
        context="single factor regression input",
    )

    df = df.sort_values(["Ticker", "Date"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])

    results = []

    for ticker, grp in df.groupby("Ticker"):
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
                alpha = reg.intercept_[0]
                beta = reg.coef_[0][0]

                row[f"Alpha_{factor}"] = alpha
                row[f"Beta_{factor}"] = beta

            results.append(row)

    return pd.DataFrame(results)


def run_factor_regression_separate(
    df_eqy_holding_factor_daily_10y: pd.DataFrame,
    factors: list[str] | None = None,
    return_col: str = "Excess_return",
    window: int = 252,
    step: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run rolling single-factor regressions for all tickers and return:
    1) daily results
    2) quarter-end sampled results
    """
    if factors is None:
        factors = ["Market", "Value", "Momentum", "Quality"]

    rolling_results_daily_single = rolling_single_factor_regression_wide(
        df=df_eqy_holding_factor_daily_10y,
        factors=factors,
        return_col=return_col,
        window=window,
        step=step,
    )

    rolling_results_qtrly_single = sample_to_quarterly(rolling_results_daily_single)

    return rolling_results_daily_single, rolling_results_qtrly_single

def run_single_factor_regression(
    df,
    factors,
    return_col="Excess_return",
    window=252,
    step=1,
):
    df = df.sort_values(["Ticker", "Date"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])

    results = []

    for ticker, grp in df.groupby("Ticker"):
        grp = grp.sort_values("Date").reset_index(drop=True)

        for start in range(0, len(grp) - window + 1, step):
            end = start + window
            date_end = grp["Date"].iloc[end - 1]

            row = {"Date": date_end, "Ticker": ticker}

            for factor in factors:
                X = grp[factor].iloc[start:end].values.reshape(-1, 1)
                y = grp[return_col].iloc[start:end].values.reshape(-1, 1)

                reg = LinearRegression().fit(X, y)

                row[f"Alpha_{factor}"] = reg.intercept_[0]
                row[f"Beta_{factor}"] = reg.coef_[0][0]

            results.append(row)

    return pd.DataFrame(results)


def sample_to_quarterly(df):
    rebalance_dates = pd.date_range(
        start=df["Date"].min(),
        end=df["Date"].max(),
        freq="QE",
    )

    sampled = []

    for ticker, grp in df.groupby("Ticker"):
        grp = grp.sort_values("Date")

        for date in rebalance_dates:
            subset = grp[grp["Date"] <= date]
            if not subset.empty:
                sampled.append(subset.iloc[-1])

    return pd.DataFrame(sampled)