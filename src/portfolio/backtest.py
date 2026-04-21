from __future__ import annotations

"""
Backtest helpers for turning optimised portfolio weights into return series.

The functions in this module are intentionally lightweight and notebook-aligned:
they build the selected return panel, create a fixed weight schedule, and
compute portfolio excess returns from those inputs.
"""

from dateutil.relativedelta import relativedelta
import numpy as np
import pandas as pd


def filter_weighted_tickers(
    df_bl_rtn_wgt: pd.DataFrame,
    weight_col: str = "Optimal Weight(W_Opt)",
    min_weight: float = 0.005,
) -> pd.DataFrame:
    """
    Keep only securities whose optimised weight meets the minimum threshold.

    Assumes the ticker is the dataframe index, matching the notebook output.
    """
    return df_bl_rtn_wgt[df_bl_rtn_wgt[weight_col] >= min_weight].copy()


def build_return_panel(
    df_init_univ_daily_10y: pd.DataFrame,
    tickers,
    lookback_years: int = 5,
    ticker_col: str = "Ticker",
    date_col: str = "Date",
    return_col: str = "Excess_return",
) -> pd.DataFrame:
    """
    Build a wide daily excess-return panel for selected tickers over the
    trailing lookback window.
    """
    df_candidate_daily_returns = (
        df_init_univ_daily_10y[df_init_univ_daily_10y[ticker_col].isin(tickers)]
        .loc[:, [ticker_col, date_col, return_col]]
        .copy()
    )

    df_candidate_daily_returns[date_col] = pd.to_datetime(
        df_candidate_daily_returns[date_col]
    )
    df_candidate_daily_returns = df_candidate_daily_returns.sort_values(
        [date_col, ticker_col]
    )

    last_date = df_candidate_daily_returns[date_col].max()
    start_date = last_date - relativedelta(years=lookback_years) + relativedelta(days=1)

    mask = df_candidate_daily_returns[date_col].between(start_date, last_date)
    df_hist = df_candidate_daily_returns.loc[mask].copy()

    ret_wide = (
        df_hist.pivot(index=date_col, columns=ticker_col, values=return_col)
        .sort_index()
    )

    # Missing daily returns are treated as zero only after the panel is formed.
    ret_wide = ret_wide.dropna(axis=1, how="all").fillna(0.0)

    return ret_wide


def build_fixed_weight_schedule(
    df_bl_rtn_wgt: pd.DataFrame,
    ret_wide: pd.DataFrame,
    weight_col: str = "Optimal Weight(W_Opt)",
) -> pd.DataFrame:
    """
    Create a fixed weight schedule starting on the first return date and then
    forward-filled across the full return-panel index.
    """
    w_fixed = df_bl_rtn_wgt[weight_col].reindex(ret_wide.columns).fillna(0.0)

    w_reb = pd.DataFrame([w_fixed], index=[ret_wide.index[0]])
    w_reb = w_reb.reindex(ret_wide.index, method="ffill")

    return w_reb


def expand_daily_weights(
    w_reb: pd.DataFrame,
    ret_wide: pd.DataFrame,
) -> pd.DataFrame:
    """
    Forward-fill weights from each rebalance date to the next date in ret_wide.

    This preserves fixed weights between rebalance dates rather than assuming
    continuous daily re-optimisation.
    """
    w_reb = w_reb.reindex(columns=ret_wide.columns).fillna(0.0)
    w_daily = w_reb.reindex(ret_wide.index.union(w_reb.index)).sort_index().ffill()
    w_daily = w_daily.reindex(ret_wide.index).fillna(0.0)

    return w_daily


def portfolio_returns_from_weights(
    ret_wide: pd.DataFrame,
    w_reb: pd.DataFrame,
) -> pd.Series:
    """
    Compute the daily portfolio excess-return series from a return panel and
    rebalance-weight schedule.

    Missing returns are treated as zero contribution.
    """
    w_daily = expand_daily_weights(w_reb=w_reb, ret_wide=ret_wide)
    returns_filled = ret_wide.fillna(0.0)

    port_ret = pd.Series(
        np.einsum("ij,ij->i", returns_filled.values, w_daily.values),
        index=returns_filled.index,
        name="PortExcess",
    )
    return port_ret


def build_backtest_inputs(
    df_bl_rtn_wgt: pd.DataFrame,
    df_init_univ_daily_10y: pd.DataFrame,
    weight_col: str = "Optimal Weight(W_Opt)",
    min_weight: float = 0.005,
    lookback_years: int = 5,
):
    """
    Build the standard backtest inputs used in notebook Cell 20.

    Returns
    -------
    tuple
        (df_bl_wgt, ret_wide, w_reb, port_excess)
    """
    df_bl_wgt = filter_weighted_tickers(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        weight_col=weight_col,
        min_weight=min_weight,
    )

    ret_wide = build_return_panel(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        tickers=df_bl_wgt.index,
        lookback_years=lookback_years,
        ticker_col="Ticker",
        date_col="Date",
        return_col="Excess_return",
    )

    w_reb = build_fixed_weight_schedule(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        ret_wide=ret_wide,
        weight_col=weight_col,
    )

    port_excess = portfolio_returns_from_weights(
        ret_wide=ret_wide,
        w_reb=w_reb,
    )

    return df_bl_wgt, ret_wide, w_reb, port_excess