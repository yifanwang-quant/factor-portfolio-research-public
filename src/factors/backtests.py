import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from src.metrics.perf import cumulative_return, sharpe_ratio, volatility, max_drawdown
from src.utils.checks import require_columns


def prepare_factor_return_data(
    df_factors_daily: pd.DataFrame,
    df_rf_daily: pd.DataFrame,
    factors: list[str] | None = None,
    period_days: int = 2520,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare factor total returns and factor excess returns.

    Parameters
    ----------
    df_factors_daily : pd.DataFrame
        Must contain Date and factor columns.
    df_rf_daily : pd.DataFrame
        Must contain Date and RF.
    factors : list[str] | None
        Factor columns to keep. Default uses:
        ['Momentum', 'Market', 'Value', 'Quality']
    period_days : int
        Number of trailing daily rows to keep.

    Returns
    -------
    factor_returns : pd.DataFrame
        Total factor returns indexed by Date.
    factor_excess_returns : pd.DataFrame
        Excess factor returns indexed by Date.
    """
    # Ensure Date is a column (not index)
    if "Date" not in df_factors_daily.columns:
        df_factors_daily = df_factors_daily.reset_index()

    if "Date" not in df_rf_daily.columns:
        df_rf_daily = df_rf_daily.reset_index()
        
    if factors is None:
        factors = ["Momentum", "Market", "Value", "Quality"]

    require_columns(df_factors_daily, ["Date", *factors], context="prepare_factor_return_data factors")
    require_columns(df_rf_daily, ["Date", "RF"], context="prepare_factor_return_data rf")

    factor_returns = (
        df_factors_daily[-period_days:]
        .merge(df_rf_daily, on="Date")
        .assign(Market=lambda x: x["Market"] + x["RF"])
        .drop(columns=["RF"])
        .set_index("Date")
    )

    factor_excess_returns = factor_returns.merge(df_rf_daily, on="Date")
    factor_excess_returns.loc[:, factors] = (
        factor_excess_returns.loc[:, factors]
        .sub(factor_excess_returns["RF"], axis=0)
    )
    factor_excess_returns = factor_excess_returns.drop(columns="RF").set_index("Date")

    return factor_returns, factor_excess_returns


def compute_cumulative_factor_returns(factor_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative returns for factor portfolios.
    """
    return (1 + factor_returns).cumprod() - 1


def compute_factor_performance_report(
    factor_returns: pd.DataFrame,
    factor_excess_returns: pd.DataFrame,
    factors: list[str] | None = None,
) -> pd.DataFrame:
    """
    Replicate Cell 7 factor performance report.
    """
    if factors is None:
        factors = ["Momentum", "Market", "Value", "Quality"]

    report_data = []
    for col in factors:
        ann_ret = cumulative_return(factor_returns[col], True)
        ann_vol = volatility(factor_returns[col], True)
        sharpe = sharpe_ratio(factor_excess_returns[col], True)
        mdd = max_drawdown(factor_returns[col])
        report_data.append([ann_ret, ann_vol, sharpe, mdd])

    performance_report = pd.DataFrame(
        report_data,
        index=factors,
        columns=["Ann. Return", "Ann. Vol", "Ann. Sharpe Ratio", "Max Drawdown"],
    )

    return performance_report


def rolling_factor_metrics(
    df_returns: pd.DataFrame,
    window: int = 252 * 5,
    ann_factor: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Replicate Cell 8 rolling factor metrics.
    """
    rolling_mean = df_returns.rolling(window).mean() * ann_factor
    rolling_vol = df_returns.rolling(window).std() * np.sqrt(ann_factor)
    rolling_sharpe = rolling_mean / rolling_vol
    return rolling_mean.dropna(), rolling_vol.dropna(), rolling_sharpe.dropna()


def plot_metric(df: pd.DataFrame, title: str, label_suffix: str) -> go.Figure:
    """
    Replicate Cell 8 plot helper.
    Returns the figure instead of calling show() immediately.
    """
    fig = go.Figure()

    for col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=f"{col} {label_suffix}",
                hovertemplate=(
                    f"<b>Date</b>: %{{x|%d/%m/%Y}}<br>"
                    f"{col} {label_suffix}: %{{y:.4f}}<extra></extra>"
                ),
            )
        )

    fig.add_shape(
        type="rect",
        xref="paper",
        yref="paper",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color="black", width=1),
    )

    fig.update_layout(
        height=400,
        title=title,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=80, r=80, t=80, b=80),
    )

    fig.update_xaxes(showline=True, showgrid=True, tickformat="%b %Y")
    fig.update_xaxes(rangemode="normal")
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(
        range=[
            df.index.min() - pd.Timedelta(days=50),
            df.index.max() + pd.Timedelta(days=50),
        ]
    )

    return fig


def rolling_alpha_beta_sm(
    y: pd.Series,
    x: pd.Series,
    w: int,
    full_index: pd.Index,
    market_col: str = "Market",
) -> tuple[pd.Series, pd.Series]:
    """
    Replicate Cell 9 rolling OLS helper.
    """
    tmp = pd.concat([y, x], axis=1).dropna()
    y_clean = tmp.iloc[:, 0]
    X = sm.add_constant(tmp.iloc[:, 1])
    rols = RollingOLS(y_clean, X, window=w)
    res = rols.fit(params_only=True)
    params = res.params

    alpha = params["const"].reindex(full_index)
    beta = params[market_col].reindex(full_index)
    return alpha, beta


def compute_factor_market_rolling_regression(
    factor_excess_returns: pd.DataFrame,
    window: int = 252,
    annualize_alpha: bool = True,
    periods_per_year: int = 252,
    sample_quarter_end: bool = True,
    market_col: str = "Market",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Replicate Cell 9 rolling factor regression against market.

    Returns
    -------
    alphas_df : pd.DataFrame
        Daily rolling alphas before optional quarter-end sampling.
    betas_df : pd.DataFrame
        Daily rolling betas before optional quarter-end sampling.
    alphas_plot : pd.DataFrame
        Output prepared for plotting.
    betas_plot : pd.DataFrame
        Output prepared for plotting.
    """
    df = factor_excess_returns.copy().sort_index()
    df = df.asfreq("B")

    factor_cols = [c for c in df.columns if c != market_col]

    alphas, betas = {}, {}
    for f in factor_cols:
        a, b = rolling_alpha_beta_sm(
            df[f].rename(f),
            df[market_col],
            window,
            full_index=df.index,
            market_col=market_col,
        )
        if annualize_alpha:
            a = a * periods_per_year
        alphas[f] = a
        betas[f] = b

    alphas_df = pd.DataFrame(alphas, index=df.index)
    betas_df = pd.DataFrame(betas, index=df.index)

    if sample_quarter_end:
        alphas_plot = alphas_df.resample("QE").last().dropna(how="all")
        betas_plot = betas_df.resample("QE").last().dropna(how="all")
    else:
        alphas_plot = alphas_df
        betas_plot = betas_df

    return alphas_df, betas_df, alphas_plot, betas_plot


def style_like_example(fig: go.Figure, title_text: str) -> go.Figure:
    """
    Replicate Cell 9 styling helper.
    """
    fig.update_layout(
        template="simple_white",
        title=dict(text=title_text, x=0.0, xanchor="left", font=dict(size=22, family="Arial")),
        xaxis=dict(title="Date", showgrid=True, gridcolor="rgba(0,0,0,0.10)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.10)"),
        hovermode="x unified",
        legend=dict(
            title=None,
            orientation="v",
            x=1.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        margin=dict(l=80, r=220, t=60, b=60),
    )
    return fig


def build_alpha_beta_figures(
    alphas_plot: pd.DataFrame,
    betas_plot: pd.DataFrame,
    window: int = 252,
    annualize_alpha: bool = True,
    market_col: str = "Market",
) -> tuple[go.Figure, go.Figure]:
    """
    Replicate Cell 9 plotting section.
    """
    line_kwargs = dict(mode="lines", line=dict(width=2.5))

    fig_alpha = go.Figure()
    for c in alphas_plot.columns:
        fig_alpha.add_trace(
            go.Scatter(
                x=alphas_plot.index,
                y=alphas_plot[c],
                name=f"{c} Alpha",
                hovertemplate="%{x|%Y-%m-%d}<br>Alpha: %{y:.3%}<extra></extra>",
                **line_kwargs,
            )
        )
    y_label_alpha = "Annualized Alpha" if annualize_alpha else "Daily Alpha"
    style_like_example(fig_alpha, f"Rolling {window // 252}Y {y_label_alpha}")
    fig_alpha.update_yaxes(title=y_label_alpha)

    fig_beta = go.Figure()
    for c in betas_plot.columns:
        fig_beta.add_trace(
            go.Scatter(
                x=betas_plot.index,
                y=betas_plot[c],
                name=f"{c} Beta",
                hovertemplate="%{x|%Y-%m-%d}<br>Beta: %{y:.3f}<extra></extra>",
                **line_kwargs,
            )
        )
    style_like_example(fig_beta, f"Rolling {window // 252}Y Beta to {market_col}")
    fig_beta.update_yaxes(title="Beta")

    return fig_alpha, fig_beta