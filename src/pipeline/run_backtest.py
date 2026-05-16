"""
Orchestrates the portfolio backtest and factor-diagnostic 
stage after Black-Litterman optimisation has produced a 
final weight table.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import src.portfolio.backtest as portfolio_backtest
import src.portfolio.diagnostics as portfolio_diagnostics
import src.portfolio.reporting as portfolio_reporting


DEFAULT_FACTOR_COLS = ["Market", "Value", "Momentum", "Quality"]


def run_backtest_pipeline(
    df_bl_rtn_wgt: pd.DataFrame,
    df_init_univ_daily_10y: pd.DataFrame,
    df_factors_daily: pd.DataFrame,
    *,
    factor_cols: list[str] | None = None,
    weight_col: str = "Optimal Weight(W_Opt)",
    min_weight: float = 0.005,
    lookback_years: int = 5,
    roll_window: int = 252,
    sample_to_qe: bool = True,
    add_const: bool = True,
    annualize_alpha: bool = True,
    periods_per_year: int = 252,
    date_col: str = "Date",
    top_n: int | None = None,
    portfolio_name: str = "MV Optimized Portfolio",
) -> dict[str, Any]:
    """
    End-to-end portfolio backtest + diagnostics orchestration wrapper.
    """
    if factor_cols is None:
        factor_cols = DEFAULT_FACTOR_COLS.copy()

    df_BL_wgt, ret_wide, w_reb, port_excess = portfolio_backtest.build_backtest_inputs(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        weight_col=weight_col,
        min_weight=min_weight,
        lookback_years=lookback_years,
    )

    diag = portfolio_diagnostics.run_portfolio_factor_diagnostics(
        port_excess=port_excess,
        df_factors_daily=df_factors_daily,
        factor_cols=factor_cols,
        roll_window=roll_window,
        sample_to_qe=sample_to_qe,
        add_const=add_const,
        annualize_alpha=annualize_alpha,
        periods_per_year=periods_per_year,
        date_col=date_col,
    )

    report_pack = portfolio_reporting.build_portfolio_reporting_pack(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        port_excess=port_excess,
        weight_col=weight_col,
        min_weight=min_weight,
        top_n=top_n,
        portfolio_name=portfolio_name,
    )

    return {
        "df_BL_wgt": df_BL_wgt,
        "ret_wide": ret_wide,
        "w_reb": w_reb,
        "port_excess": port_excess,
        "diag": diag,
        "joint": diag["joint"],
        "uni": diag["uni"],
        "joint_q": diag["joint_q"],
        "uni_q": diag["uni_q"],
        "fig_alpha_joint_q": diag["fig_alpha_joint_q"],
        "fig_betas_joint_q": diag["fig_betas_joint_q"],
        "fig_alpha_uni_q": diag["fig_alpha_uni_q"],
        "fig_beta_uni_q": diag["fig_beta_uni_q"],
        "report_pack": report_pack,
        "holdings_summary": report_pack["holdings_summary"],
        "weight_drift": report_pack["weight_drift"],
        "backtest_summary": report_pack["backtest_summary"],
        "cumulative_return_table": report_pack["cumulative_return_table"],
    }