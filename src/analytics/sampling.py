from __future__ import annotations
"""
Provides quarter-end and as-of-date sampling utilities 
used to reduce rolling daily results to reporting frequency.
"""
from typing import Dict

import pandas as pd

from src.utils.checks import require_columns


def last_available_on_or_before(
    df: pd.DataFrame,
    as_of_date,
    date_col: str = "Date",
) -> pd.Series | None:
    """
    Return the last available row whose date is <= as_of_date.
    """
    if df.empty:
        return None

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    eligible = out[out[date_col] <= pd.to_datetime(as_of_date)]

    if eligible.empty:
        return None

    return eligible.sort_values(date_col).iloc[-1]


def sample_group_to_dates(
    group: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    date_col: str = "Date",
) -> pd.DataFrame:
    """
    For one grouped dataframe, sample the last available row on or before
    each rebalance date.
    """
    sampled = []

    out = group.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col)

    for d in rebalance_dates:
        row = last_available_on_or_before(out, d, date_col=date_col)
        if row is not None:
            sampled.append(row)

    if not sampled:
        return pd.DataFrame(columns=out.columns)

    return pd.DataFrame(sampled)


def sample_to_quarterly(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    date_col: str = "Date",
) -> pd.DataFrame:
    """
    Sample each ticker to the last available row on or before each quarter end.

    Kept identical in behavior to the former implementation in
    src.factors.regression so notebook outputs remain unchanged.
    """
    require_columns(df, [ticker_col, date_col], context="sample_to_quarterly input")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])

    rebalance_dates = pd.date_range(
        start=out[date_col].min(),
        end=out[date_col].max(),
        freq="QE",
    )

    sampled = []
    for _, grp in out.groupby(ticker_col, sort=False):
        sampled_grp = sample_group_to_dates(
            grp,
            rebalance_dates=rebalance_dates,
            date_col=date_col,
        )
        if not sampled_grp.empty:
            sampled.append(sampled_grp)

    if not sampled:
        return pd.DataFrame(columns=out.columns)

    return pd.concat(sampled, ignore_index=True)


def sample_to_quarter_end(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use the last available rolling estimate in each calendar quarter.

    Kept identical in behavior to the former implementation in
    src.portfolio.diagnostics so notebook outputs remain unchanged.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out.index = pd.to_datetime(out.index)
    return out.resample("QE").last()


def sample_univariate_results_to_quarter_end(
    uni_results: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Apply quarter-end sampling to each dataframe in the univariate results dict.
    """
    return {fc: sample_to_quarter_end(dfu) for fc, dfu in uni_results.items()}