import pandas as pd
import numpy as np

from src.metrics.perf import (
    cumulative_return,
    sharpe_ratio,
    sortino_ratio,
    volatility,
    max_drawdown,
)
from src.utils.checks import require_columns


def compute_risk_return_score(df_init_univ_daily_10y: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the risk-return composite score from the daily universe dataframe.

    Parameters
    ----------
    df_init_univ_daily_10y : pd.DataFrame
        Daily universe dataframe used in notebook Cell 5.

    Returns
    -------
    pd.DataFrame
        Risk-return composite score dataframe.
    """
    raise NotImplementedError("To be implemented from notebook Cell 5")