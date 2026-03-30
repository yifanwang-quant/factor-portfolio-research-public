from __future__ import annotations

from typing import Dict, Iterable

import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm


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


def rolling_ols(
    y: pd.Series,
    X: pd.DataFrame,
    window: int,
    add_const: bool = True,
) -> pd.DataFrame:
    """
    Rolling OLS over a fixed window.
    """
    y = y.astype(float)
    X = X.astype(float)

    out = []
    idx = []

    for end in range(window, len(y) + 1):
        y_win = y.iloc[end - window:end]
        X_win = X.iloc[end - window:end]
        X_reg = sm.add_constant(X_win, has_constant="add") if add_const else X_win
        res = sm.OLS(y_win.values, X_reg.values).fit()

        row = {}
        if add_const:
            row["Alpha"] = res.params[0]
            betas = res.params[1:]
            row.update({f"Beta_{c}": b for c, b in zip(X_win.columns, betas)})
        else:
            row.update({f"Beta_{c}": b for c, b in zip(X_win.columns, res.params)})

        row["R2"] = res.rsquared
        row["Resid_STD"] = res.resid.std(ddof=X_reg.shape[1])

        out.append(row)
        idx.append(y_win.index[-1])

    return pd.DataFrame(out, index=idx)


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
        uni[fc] = dfu.rename(columns={"Alpha": f"Alpha_{fc}", f"Beta_{fc}": f"Beta_{fc}"})

    return uni


def sample_to_quarter_end(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use the last available rolling estimate in each calendar quarter.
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
    fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name="Alpha"))
    fig.update_layout(
        title=title,
        xaxis_title="Quarter End",
        yaxis_title=ylab,
        hovermode="x unified",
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
            fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines", name=name))

    fig.update_layout(
        title=title,
        xaxis_title="Quarter End",
        yaxis_title="Beta",
        hovermode="x unified",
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