from __future__ import annotations
"""
Builds portfolio-level Plotly alpha and beta diagnostic 
figures.
"""
from typing import Dict, Iterable

import pandas as pd
import plotly.graph_objects as go


DEFAULT_FIG_WIDTH = 1000
DEFAULT_FIG_HEIGHT = 420
DEFAULT_MARGIN = dict(l=70, r=40, t=70, b=60)


def _apply_portfolio_chart_style(
    fig: go.Figure,
    title: str,
    yaxis_title: str,
    xaxis_title: str = "Quarter End",
    width: int = DEFAULT_FIG_WIDTH,
    height: int = DEFAULT_FIG_HEIGHT,
):
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
        ),
        # template="plotly_white",
        hovermode="x unified",
        width=width,
        height=height,
        margin=DEFAULT_MARGIN,
        legend=dict(
            orientation="h",
            y=-0.22,
            x=0.5,
            xanchor="center",
            yanchor="top",
        ),
    )

    fig.update_xaxes(
        title=xaxis_title,
        automargin=True,
        showgrid=True,
    )
    fig.update_yaxes(
        title=yaxis_title,
        automargin=True,
        showgrid=True,
    )

    return fig


def plot_alpha(
    series: pd.Series,
    title: str,
    annualize_alpha: bool = False,
    periods_per_year: int = 252,
) -> go.Figure:
    """
    Plot rolling alpha series.
    """
    y = series.copy()

    if annualize_alpha:
        y = y * periods_per_year
        ylab = "Rolling Alpha (annualized)"
    else:
        ylab = "Rolling Alpha (per period)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y.index,
            y=y.values,
            mode="lines",
            name="Alpha",
            line=dict(width=2.2),
        )
    )

    _apply_portfolio_chart_style(
        fig=fig,
        title=title,
        yaxis_title=ylab,
    )
    return fig


def plot_betas(
    df: pd.DataFrame,
    beta_cols,
    title: str,
    legend_names=None,
) -> go.Figure:
    """
    Plot one or more rolling beta series.
    """
    fig = go.Figure()

    for i, col in enumerate(beta_cols):
        if col in df.columns:
            name = legend_names[i] if legend_names else col.replace("Beta_", "")
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col],
                    mode="lines",
                    name=name,
                    line=dict(width=2.2),
                )
            )

    _apply_portfolio_chart_style(
        fig=fig,
        title=title,
        yaxis_title="Beta",
    )
    return fig


def build_portfolio_factor_figures(
    joint_q: pd.DataFrame,
    uni_q: Dict[str, pd.DataFrame],
    factor_cols: Iterable[str],
    annualize_alpha: bool = False,
    periods_per_year: int = 252,
):
    """
    Build all alpha/beta figures for joint and univariate regressions.
    """
    factor_cols = list(factor_cols)

    fig_alpha_joint_q = plot_alpha(
        joint_q["Alpha"],
        "Portfolio Rolling Alpha (Joint, QE)",
        annualize_alpha=annualize_alpha,
        periods_per_year=periods_per_year,
    )

    fig_betas_joint_q = plot_betas(
        joint_q,
        [f"Beta_{fc}" for fc in factor_cols],
        "Portfolio Rolling Betas (Joint, QE)",
        legend_names=factor_cols,
    )

    fig_alpha_uni_q = {}
    fig_beta_uni_q = {}

    for fc, dfu in uni_q.items():
        fig_alpha_uni_q[fc] = plot_alpha(
            dfu[f"Alpha_{fc}"],
            f"Rolling Alpha (Univariate, QE) — {fc}",
            annualize_alpha=annualize_alpha,
            periods_per_year=periods_per_year,
        )
        fig_beta_uni_q[fc] = plot_betas(
            dfu,
            [f"Beta_{fc}"],
            f"Rolling Beta (Univariate, QE) — {fc}",
            legend_names=[fc],
        )

    return {
        "fig_alpha_joint_q": fig_alpha_joint_q,
        "fig_betas_joint_q": fig_betas_joint_q,
        "fig_alpha_uni_q": fig_alpha_uni_q,
        "fig_beta_uni_q": fig_beta_uni_q,
    }