from __future__ import annotations

import numpy as np
import pandas as pd


def shift_weights_for_execution(
    weights: pd.DataFrame,
    periods: int = 1,
) -> pd.DataFrame:
    """
    Shift portfolio weights forward by `periods` to avoid lookahead bias.

    Example:
    - weights decided at t
    - returns realized over t+1
    => use weights.shift(1)

    Parameters
    ----------
    weights : pd.DataFrame
        Portfolio weights indexed by date, columns are tickers.
    periods : int
        Number of periods to shift forward.

    Returns
    -------
    pd.DataFrame
        Shifted weights dataframe.
    """
    return weights.shift(periods)


def align_weights_to_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    shift: int = 1,
    ffill: bool = True,
) -> pd.DataFrame:
    """
    Align weights to the return index and optionally shift to avoid lookahead.

    Typical workflow:
    - rebalance weights exist only on rebalance dates
    - reindex to the full return date index
    - forward-fill until next rebalance
    - shift by one period for implementation realism

    Parameters
    ----------
    weights : pd.DataFrame
        Portfolio weights indexed by date, columns are tickers.
    returns : pd.DataFrame
        Asset returns indexed by date, columns are tickers.
    shift : int
        Number of periods to shift weights after alignment.
    ffill : bool
        Whether to forward-fill between rebalance dates.

    Returns
    -------
    pd.DataFrame
        Weights aligned to the return panel.
    """
    aligned = weights.reindex(returns.index)

    if ffill:
        aligned = aligned.ffill()

    if shift != 0:
        aligned = aligned.shift(shift)

    aligned = aligned.reindex(columns=returns.columns)

    return aligned


def compute_portfolio_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    shift: int = 1,
    ffill: bool = True,
    fill_missing_weights: float = 0.0,
    fill_missing_returns: float = 0.0,
    name: str = "PortfolioReturn",
) -> pd.Series:
    """
    Compute portfolio return series from weights and asset returns.

    Parameters
    ----------
    weights : pd.DataFrame
        Portfolio weights indexed by date, columns are tickers.
    returns : pd.DataFrame
        Asset returns indexed by date, columns are tickers.
    shift : int
        Number of periods to shift weights to avoid lookahead.
    ffill : bool
        Whether to forward-fill weights between rebalance dates.
    fill_missing_weights : float
        Value used to fill missing weights after alignment/shift.
    fill_missing_returns : float
        Value used to fill missing asset returns.
    name : str
        Name of output return series.

    Returns
    -------
    pd.Series
        Portfolio return series indexed by date.
    """
    w_aligned = align_weights_to_returns(
        weights=weights,
        returns=returns,
        shift=shift,
        ffill=ffill,
    )

    w_aligned = w_aligned.fillna(fill_missing_weights)
    r_aligned = returns.reindex(columns=w_aligned.columns).fillna(fill_missing_returns)

    port_ret = (w_aligned * r_aligned).sum(axis=1)
    port_ret.name = name

    return port_ret


def compute_cumulative_returns(
    returns: pd.Series,
    initial_value: float = 1.0,
    name: str = "CumulativeReturn",
) -> pd.Series:
    """
    Convert simple return series into cumulative wealth index.

    Parameters
    ----------
    returns : pd.Series
        Periodic simple returns.
    initial_value : float
        Starting portfolio value.
    name : str
        Name of output cumulative series.

    Returns
    -------
    pd.Series
        Cumulative wealth series.
    """
    cumulative = initial_value * (1.0 + returns.fillna(0.0)).cumprod()
    cumulative.name = name
    return cumulative


def compute_turnover(
    weights: pd.DataFrame,
    shift: int = 0,
    ffill: bool = False,
    returns_index: pd.Index | None = None,
    name: str = "Turnover",
) -> pd.Series:
    """
    Compute one-way turnover as the sum of absolute weight changes.

    Formula:
        turnover_t = sum_i |w_{t,i} - w_{t-1,i}|

    Parameters
    ----------
    weights : pd.DataFrame
        Portfolio weights indexed by date, columns are tickers.
    shift : int
        Optional shift to apply before turnover calculation.
    ffill : bool
        Whether to forward-fill after reindexing to returns_index.
    returns_index : pd.Index | None
        Optional target index to align weights to before turnover calculation.
    name : str
        Name of output turnover series.

    Returns
    -------
    pd.Series
        Turnover series indexed by date.
    """
    w = weights.copy()

    if returns_index is not None:
        w = w.reindex(returns_index)
        if ffill:
            w = w.ffill()

    if shift != 0:
        w = w.shift(shift)

    turnover = w.fillna(0.0).diff().abs().sum(axis=1)
    turnover.name = name

    return turnover


def summarize_backtest(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> pd.Series:
    """
    Summarize portfolio backtest return series.

    Parameters
    ----------
    returns : pd.Series
        Portfolio periodic return series.
    periods_per_year : int
        Annualization factor, e.g. 252 for daily, 12 for monthly.

    Returns
    -------
    pd.Series
        Summary metrics.
    """
    r = returns.dropna()

    if r.empty:
        return pd.Series(
            {
                "Total Return": np.nan,
                "Annualized Return": np.nan,
                "Annualized Volatility": np.nan,
                "Sharpe": np.nan,
            }
        )

    total_return = (1.0 + r).prod() - 1.0
    ann_return = (1.0 + total_return) ** (periods_per_year / len(r)) - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(periods_per_year)

    if ann_vol == 0 or pd.isna(ann_vol):
        sharpe = np.nan
    else:
        sharpe = ann_return / ann_vol

    return pd.Series(
        {
            "Total Return": total_return,
            "Annualized Return": ann_return,
            "Annualized Volatility": ann_vol,
            "Sharpe": sharpe,
        }
    )