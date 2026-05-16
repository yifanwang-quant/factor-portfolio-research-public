from __future__ import annotations
"""
Builds holdings, active-weight, backtest summary, and 
cumulative-return reporting tables.
"""
import numpy as np
import pandas as pd

from src.metrics.perf import (
    cumulative_return,
    volatility,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
)


DEFAULT_WEIGHT_COL = "Optimal Weight(W_Opt)"


def build_holdings_summary(
    df_bl_rtn_wgt: pd.DataFrame,
    weight_col: str = DEFAULT_WEIGHT_COL,
    min_weight: float = 0.005,
    top_n: int | None = None,
    sort_desc: bool = True,
) -> pd.DataFrame:
    """
    Create a clean holdings summary table from the portfolio weight table.

    Assumes tickers are stored in the dataframe index, matching the notebook.
    Keeps only the reporting-style columns that matter for notebook display.
    """
    if weight_col not in df_bl_rtn_wgt.columns:
        raise KeyError(f"'{weight_col}' not found in df_bl_rtn_wgt")

    df = df_bl_rtn_wgt.copy()
    df = df[df[weight_col] >= min_weight].copy()

    keep_cols = [
        c
        for c in [
            "Posterior Return(E(R))",
            "Prior Return(Π)",
            "E(R) - Π",
            "Market-Cap Weight(W)",
            weight_col,
            "W_Opt - W",
        ]
        if c in df.columns
    ]

    out = df.loc[:, keep_cols].copy()
    out.index.name = "Ticker"
    out = out.sort_values(weight_col, ascending=not sort_desc)

    if top_n is not None:
        out = out.head(top_n)

    return out


def build_weight_drift_table(
    df_bl_rtn_wgt: pd.DataFrame,
    weight_col: str = DEFAULT_WEIGHT_COL,
) -> pd.DataFrame:
    """
    Build a compact active-weight summary.
    """
    required = [weight_col, "Market-Cap Weight(W)"]
    missing = [c for c in required if c not in df_bl_rtn_wgt.columns]
    if missing:
        raise KeyError(f"Missing columns for weight drift table: {missing}")

    out = df_bl_rtn_wgt.loc[:, ["Market-Cap Weight(W)", weight_col]].copy()
    out["Active Weight"] = out[weight_col] - out["Market-Cap Weight(W)"]
    out.index.name = "Ticker"

    return out.sort_values("Active Weight", ascending=False)


def compute_backtest_summary_stats(
    port_excess: pd.Series,
) -> pd.Series:
    """
    Compute notebook-ready backtest summary statistics from portfolio excess returns.
    """
    r = pd.Series(port_excess).dropna().astype(float)

    if r.empty:
        return pd.Series(
            {
                "Ann. Return": np.nan,
                "Ann. Vol": np.nan,
                "Ann. Sharpe": np.nan,
                "Ann. Sortino": np.nan,
                "Max Drawdown": np.nan,
                "Hit Rate": np.nan,
                "Observations": 0,
            },
            name="Portfolio",
        )

    stats = pd.Series(
        {
            "Ann. Return": cumulative_return(r, annualization=True),
            "Ann. Vol": volatility(r, annualization=True),
            "Ann. Sharpe": sharpe_ratio(r, annualization=True),
            "Ann. Sortino": sortino_ratio(r, annualization=True),
            "Max Drawdown": max_drawdown(r),
            "Hit Rate": float((r > 0).mean()),
            "Observations": int(r.shape[0]),
        },
        name="Portfolio",
    )

    return stats


def build_backtest_summary_table(
    port_excess: pd.Series,
    portfolio_name: str = "MV Optimized Portfolio",
) -> pd.DataFrame:
    """
    Return a one-row backtest summary table for notebook display.
    """
    stats = compute_backtest_summary_stats(port_excess=port_excess)
    return stats.to_frame().T.rename(index={"Portfolio": portfolio_name})


def build_cumulative_return_table(
    port_excess: pd.Series,
    series_name: str = "Portfolio",
) -> pd.DataFrame:
    """
    Build a daily reporting table of excess return and cumulative excess return.
    """
    r = pd.Series(port_excess).dropna().astype(float).copy()
    r.name = "Excess Return"

    out = r.to_frame()
    out["Cumulative Excess Return"] = (1.0 + out["Excess Return"]).cumprod() - 1.0
    out.index.name = "Date"

    return out.rename(
        columns={
            "Excess Return": f"{series_name} Excess Return",
            "Cumulative Excess Return": f"{series_name} Cumulative Excess Return",
        }
    )


def build_portfolio_reporting_pack(
    df_bl_rtn_wgt: pd.DataFrame,
    port_excess: pd.Series,
    weight_col: str = DEFAULT_WEIGHT_COL,
    min_weight: float = 0.005,
    top_n: int | None = None,
    portfolio_name: str = "MV Optimized Portfolio",
) -> dict[str, pd.DataFrame | pd.Series]:
    """
    Convenience wrapper for notebook use.
    """
    holdings_summary = build_holdings_summary(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        weight_col=weight_col,
        min_weight=min_weight,
        top_n=top_n,
    )

    weight_drift = build_weight_drift_table(
        df_bl_rtn_wgt=df_bl_rtn_wgt,
        weight_col=weight_col,
    )

    backtest_summary = build_backtest_summary_table(
        port_excess=port_excess,
        portfolio_name=portfolio_name,
    )

    cumulative_return_table = build_cumulative_return_table(
        port_excess=port_excess,
        series_name=portfolio_name,
    )

    return {
        "holdings_summary": holdings_summary,
        "weight_drift": weight_drift,
        "backtest_summary": backtest_summary,
        "cumulative_return_table": cumulative_return_table,
    }


def style_percent_table(
    df: pd.DataFrame,
    decimals: int = 2,
):
    """
    Simple notebook styling helper.
    Leaves integer count columns untouched.
    """
    pct_cols = [
        c for c in df.columns
        if c != "Observations" and pd.api.types.is_numeric_dtype(df[c])
    ]

    fmt = {c: f"{{:.{decimals}%}}" for c in pct_cols}

    if "Observations" in df.columns:
        fmt["Observations"] = "{:,.0f}"

    return df.style.format(fmt)