# src/portfolio/diagnostics.py
from __future__ import annotations
"""
Aligns portfolio returns with factor returns and runs 
rolling joint and univariate factor diagnostics.
"""
from typing import Dict, Iterable

import pandas as pd

from src.analytics.regression import rolling_ols
from src.analytics.sampling import (
    sample_to_quarter_end,
    sample_univariate_results_to_quarter_end,
)
from src.portfolio.visualization import build_portfolio_factor_figures


def prepare_portfolio_factor_data(
    port_excess: pd.Series,
    df_factors_daily: pd.DataFrame,
    factor_cols: Iterable[str],
    date_col: str = "Date",
) -> pd.DataFrame:
    """
    Align portfolio excess returns with factor returns and return one
    regression-ready dataframe.

    Matches the notebook logic, but avoids mutating df_factors_daily in-place.
    """
    factor_cols = list(factor_cols)

    if not isinstance(port_excess, pd.Series):
        raise TypeError("port_excess must be a pandas Series.")

    port_excess = port_excess.copy()
    port_excess.index = pd.to_datetime(port_excess.index)
    port_excess.name = "PortExcess"

    factors = df_factors_daily.copy()

    if date_col in factors.columns:
        factors[date_col] = pd.to_datetime(factors[date_col])
        factors = factors.set_index(date_col)
    else:
        factors.index = pd.to_datetime(factors.index)

    missing = [c for c in factor_cols if c not in factors.columns]
    if missing:
        raise KeyError(f"Missing factor columns in df_factors_daily: {missing}")

    factors = factors.sort_index()
    port_excess = port_excess.sort_index()

    data = pd.concat([port_excess, factors[factor_cols]], axis=1).dropna()

    return data


def compute_joint_factor_regression(
    data: pd.DataFrame,
    factor_cols: Iterable[str],
    y_col: str = "PortExcess",
    window: int = 252,
    add_const: bool = True,
) -> pd.DataFrame:
    """
    Run rolling joint regression of portfolio excess returns on all factors.
    """
    factor_cols = list(factor_cols)

    return rolling_ols(
        y=data[y_col],
        X=data[factor_cols],
        window=window,
        add_const=add_const,
    )


def compute_univariate_factor_regressions(
    data: pd.DataFrame,
    factor_cols: Iterable[str],
    y_col: str = "PortExcess",
    window: int = 252,
    add_const: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run one rolling regression per factor.
    """
    factor_cols = list(factor_cols)
    uni: Dict[str, pd.DataFrame] = {}

    for fc in factor_cols:
        dfu = rolling_ols(
            y=data[y_col],
            X=data[[fc]],
            window=window,
            add_const=add_const,
        )
        uni[fc] = dfu.rename(
            columns={
                "Alpha": f"Alpha_{fc}",
                f"Beta_{fc}": f"Beta_{fc}",
            }
        )

    return uni


def run_portfolio_factor_diagnostics(
    port_excess: pd.Series,
    df_factors_daily: pd.DataFrame,
    factor_cols: Iterable[str],
    roll_window: int = 252,
    sample_to_qe: bool = True,
    add_const: bool = True,
    annualize_alpha: bool = False,
    periods_per_year: int = 252,
    date_col: str = "Date",
):
    """
    Full wrapper for portfolio factor diagnostics.

    Returns
    -------
    dict
        Keys:
        - data
        - joint
        - uni
        - joint_q
        - uni_q
        - fig_alpha_joint_q
        - fig_betas_joint_q
        - fig_alpha_uni_q
        - fig_beta_uni_q
    """
    factor_cols = list(factor_cols)

    data = prepare_portfolio_factor_data(
        port_excess=port_excess,
        df_factors_daily=df_factors_daily,
        factor_cols=factor_cols,
        date_col=date_col,
    )

    joint = compute_joint_factor_regression(
        data=data,
        factor_cols=factor_cols,
        y_col="PortExcess",
        window=roll_window,
        add_const=add_const,
    )

    uni = compute_univariate_factor_regressions(
        data=data,
        factor_cols=factor_cols,
        y_col="PortExcess",
        window=roll_window,
        add_const=add_const,
    )

    joint_q = sample_to_quarter_end(joint) if sample_to_qe else joint
    uni_q = sample_univariate_results_to_quarter_end(uni) if sample_to_qe else uni

    figs = build_portfolio_factor_figures(
        joint_q=joint_q,
        uni_q=uni_q,
        factor_cols=factor_cols,
        annualize_alpha=annualize_alpha,
        periods_per_year=periods_per_year,
    )

    return {
        "data": data,
        "joint": joint,
        "uni": uni,
        "joint_q": joint_q,
        "uni_q": uni_q,
        **figs,
    }