# src/metrics/perf.py
"""
Provides lightweight portfolio and return-series performance 
metrics used across scoring, factor reports, and backtest summaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_PERIODS_PER_YEAR = 252  # keep same assumption as notebook

def cumulative_return(returns, annualization: bool = True):
    return (1 + returns).prod()**((_PERIODS_PER_YEAR if annualization else 1) / len(returns)) - 1 if len(returns) > 0 else np.nan

def sharpe_ratio(excess_returns, annualization: bool = True):
    sr = excess_returns.mean() / excess_returns.std(ddof=1)
    return sr * np.sqrt(_PERIODS_PER_YEAR) if annualization else sr

def sortino_ratio(returns, annualization: bool = True):
    downside = returns[returns < 0].std(ddof=1)
    return np.sqrt((_PERIODS_PER_YEAR if annualization else 1)) * returns.mean() / (downside + 1e-9) if len(returns) > 1 else np.nan

def volatility(returns, annualization: bool = True):
    return returns.std() * np.sqrt(_PERIODS_PER_YEAR if annualization else 1)

def max_drawdown(returns):
    cum = (1 + pd.Series(returns)).cumprod()
    peak = cum.cummax()
    drawdown = cum / peak - 1
    return drawdown.min() if len(returns) > 0 else np.nan