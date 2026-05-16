from __future__ import annotations
"""
Provides Plotly and ipywidgets helpers for interactive 
factor-regression dashboards in notebooks.
"""
import pandas as pd
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display


BETA_COLS = ["Beta_Market", "Beta_Value", "Beta_Momentum", "Beta_Quality"]
BETA_NAMES = ["β_Market", "β_Value", "β_Momentum", "β_Quality"]


def plot_metric(df: pd.DataFrame, title: str, label_suffix: str) -> go.Figure:
    """
    Plot rolling factor metric dataframe.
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


def style_like_example(fig: go.Figure, title_text: str) -> go.Figure:
    """
    Shared Plotly styling helper for alpha/beta charts.
    """
    fig.update_layout(
        template="simple_white",
        title=dict(
            text=title_text,
            x=0.0,
            xanchor="left",
            font=dict(size=22, family="Arial"),
        ),
        xaxis=dict(
            title="Date",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.10)",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(0,0,0,0.10)",
        ),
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
    Build factor alpha and beta figures for factor portfolios.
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


def get_regression_tickers(
    rolling_results_daily_all: pd.DataFrame,
    rolling_results_quarterly_all: pd.DataFrame,
) -> list[str]:
    daily_tickers = (
        set(rolling_results_daily_all["Ticker"])
        if not rolling_results_daily_all.empty
        else set()
    )
    quarterly_tickers = (
        set(rolling_results_quarterly_all["Ticker"])
        if not rolling_results_quarterly_all.empty
        else set()
    )
    return sorted(daily_tickers.union(quarterly_tickers))


def make_ticker_dropdown(tickers: list[str]) -> widgets.Dropdown:
    return widgets.Dropdown(
        options=tickers,
        value=tickers[0] if tickers else None,
        description="Ticker:",
        style={"description_width": "80px"},
        layout={"width": "300px"},
    )


def make_frequency_selector() -> widgets.RadioButtons:
    return widgets.RadioButtons(
        options=["Daily", "Quarterly"],
        value="Daily",
        description="Frequency:",
        style={"description_width": "80px"},
        layout={"width": "200px"},
    )


def _empty_alpha_widget() -> go.FigureWidget:
    fig = go.FigureWidget()
    fig.add_scatter(x=[], y=[], mode="lines", name="Alpha")
    fig.update_layout(
        title="Rolling Alpha",
        xaxis_title="Date",
        yaxis_title="Alpha",
        template="plotly_white",
        hovermode="x unified",
        height=400,
    )
    return fig


def _empty_beta_widget() -> go.FigureWidget:
    fig = go.FigureWidget()

    for name in BETA_NAMES:
        fig.add_scatter(x=[], y=[], mode="lines", name=name)

    fig.update_layout(
        title="Rolling Factor Betas",
        xaxis_title="Date",
        yaxis_title="Beta",
        template="plotly_white",
        hovermode="x unified",
        height=500,
    )
    return fig


def _get_source_df(
    rolling_results_daily_all: pd.DataFrame,
    rolling_results_quarterly_all: pd.DataFrame,
    frequency: str,
) -> pd.DataFrame:
    return rolling_results_daily_all if frequency == "Daily" else rolling_results_quarterly_all


def _filter_plot_df(
    df_source: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    df_plot = df_source[df_source["Ticker"] == ticker].copy()
    if not df_plot.empty:
        df_plot["Date"] = pd.to_datetime(df_plot["Date"])
        df_plot = df_plot.sort_values("Date")
    return df_plot


def _update_alpha_widget(
    fig_alpha: go.FigureWidget,
    df_plot: pd.DataFrame,
    ticker: str,
    frequency: str,
) -> None:
    with fig_alpha.batch_update():
        if df_plot.empty:
            fig_alpha.data[0].x = []
            fig_alpha.data[0].y = []
            fig_alpha.data[0].name = "Alpha"
            fig_alpha.layout.title = f"No alpha data ({frequency}) - {ticker}"
            return

        fig_alpha.data[0].x = df_plot["Date"]
        fig_alpha.data[0].y = df_plot["Alpha"]
        fig_alpha.data[0].name = f"{ticker} Alpha"
        fig_alpha.data[0].hovertemplate = (
            "<b>Date</b>: %{x|%Y-%m-%d}<br>Alpha: %{y:.4f}<extra></extra>"
        )

        fig_alpha.layout.title = f"Rolling Alpha ({frequency} Regression) - {ticker}"
        fig_alpha.layout.xaxis.title = "Date"
        fig_alpha.layout.yaxis.title = "Alpha"


def _update_beta_widget(
    fig_beta: go.FigureWidget,
    df_plot: pd.DataFrame,
    ticker: str,
    frequency: str,
    beta_cols: list[str] | None = None,
    beta_names: list[str] | None = None,
) -> None:
    if beta_cols is None:
        beta_cols = BETA_COLS
    if beta_names is None:
        beta_names = BETA_NAMES

    with fig_beta.batch_update():
        if df_plot.empty:
            for i, name in enumerate(beta_names):
                fig_beta.data[i].x = []
                fig_beta.data[i].y = []
                fig_beta.data[i].name = name
            fig_beta.layout.title = f"No beta data ({frequency}) - {ticker}"
            return

        for i, (col, name) in enumerate(zip(beta_cols, beta_names)):
            if col in df_plot.columns:
                fig_beta.data[i].x = df_plot["Date"]
                fig_beta.data[i].y = df_plot[col]
                fig_beta.data[i].name = name
                fig_beta.data[i].hovertemplate = (
                    f"<b>Date</b>: %{{x|%Y-%m-%d}}<br>{name}: %{{y:.4f}}<extra></extra>"
                )
            else:
                fig_beta.data[i].x = []
                fig_beta.data[i].y = []
                fig_beta.data[i].name = name

        fig_beta.layout.title = f"Rolling Factor Betas ({frequency} Regression) - {ticker}"
        fig_beta.layout.xaxis.title = "Date"
        fig_beta.layout.yaxis.title = "Beta"


def show_combined_regression_dashboard(
    rolling_results_daily_all: pd.DataFrame,
    rolling_results_quarterly_all: pd.DataFrame,
) -> None:
    """
    Display one dashboard instance only.
    Figures are created once and updated in place, so charts do not duplicate.
    """
    tickers = get_regression_tickers(
        rolling_results_daily_all=rolling_results_daily_all,
        rolling_results_quarterly_all=rolling_results_quarterly_all,
    )

    if not tickers:
        print("No regression results available.")
        return

    ticker_dropdown = make_ticker_dropdown(tickers)
    frequency_selector = make_frequency_selector()

    fig_alpha = _empty_alpha_widget()
    fig_beta = _empty_beta_widget()

    def render(*_args):
        ticker = ticker_dropdown.value
        frequency = frequency_selector.value

        df_source = _get_source_df(
            rolling_results_daily_all=rolling_results_daily_all,
            rolling_results_quarterly_all=rolling_results_quarterly_all,
            frequency=frequency,
        )
        df_plot = _filter_plot_df(df_source, ticker)

        _update_alpha_widget(fig_alpha, df_plot, ticker, frequency)
        _update_beta_widget(fig_beta, df_plot, ticker, frequency)

    ticker_dropdown.observe(render, names="value")
    frequency_selector.observe(render, names="value")

    controls = widgets.HBox([ticker_dropdown, frequency_selector])
    display(widgets.VBox([controls, fig_alpha, fig_beta]))

    render()


def get_single_factor_tickers(
    rolling_results_daily_single: pd.DataFrame,
    rolling_results_qtry_single: pd.DataFrame,
) -> list[str]:
    daily_tickers = (
        set(rolling_results_daily_single["Ticker"])
        if not rolling_results_daily_single.empty
        else set()
    )
    qtry_tickers = (
        set(rolling_results_qtry_single["Ticker"])
        if not rolling_results_qtry_single.empty
        else set()
    )
    return sorted(daily_tickers.union(qtry_tickers))


def make_single_factor_ticker_dropdown(tickers: list[str]) -> widgets.Dropdown:
    return widgets.Dropdown(
        options=tickers,
        value=tickers[0] if tickers else None,
        description="Ticker:",
        style={"description_width": "80px"},
        layout={"width": "300px"},
    )


def make_single_factor_frequency_selector() -> widgets.RadioButtons:
    return widgets.RadioButtons(
        options=["Daily", "Quarterly"],
        value="Daily",
        description="Frequency:",
        style={"description_width": "80px"},
        layout={"width": "200px"},
    )


def _empty_single_factor_alpha_widget(factors: list[str]) -> go.FigureWidget:
    fig = go.FigureWidget()

    for factor in factors:
        fig.add_scatter(x=[], y=[], mode="lines", name=f"{factor} Alpha")

    fig.update_layout(
        title="Rolling Alpha",
        xaxis_title="Date",
        yaxis_title="Alpha",
        template="plotly_white",
        hovermode="x unified",
        height=400,
    )
    return fig


def _empty_single_factor_beta_widget(factors: list[str]) -> go.FigureWidget:
    fig = go.FigureWidget()

    for factor in factors:
        fig.add_scatter(x=[], y=[], mode="lines", name=f"{factor} Beta")

    fig.update_layout(
        title="Rolling Beta",
        xaxis_title="Date",
        yaxis_title="Beta",
        template="plotly_white",
        hovermode="x unified",
        height=500,
    )
    return fig


def _get_single_factor_source_df(
    rolling_results_daily_single: pd.DataFrame,
    rolling_results_qtry_single: pd.DataFrame,
    frequency: str,
) -> pd.DataFrame:
    return rolling_results_daily_single if frequency == "Daily" else rolling_results_qtry_single


def _filter_single_factor_plot_df(
    df_source: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    df_plot = df_source[df_source["Ticker"] == ticker].copy()
    if not df_plot.empty:
        df_plot["Date"] = pd.to_datetime(df_plot["Date"])
        df_plot = df_plot.sort_values("Date")
    return df_plot


def _update_single_factor_alpha_widget(
    fig_alpha: go.FigureWidget,
    df_plot: pd.DataFrame,
    ticker: str,
    frequency: str,
    factors: list[str],
) -> None:
    with fig_alpha.batch_update():
        if df_plot.empty:
            for i, factor in enumerate(factors):
                fig_alpha.data[i].x = []
                fig_alpha.data[i].y = []
                fig_alpha.data[i].name = f"{factor} Alpha"
            fig_alpha.layout.title = f"No alpha data ({frequency}) - {ticker}"
            return

        for i, factor in enumerate(factors):
            col = f"Alpha_{factor}"
            if col in df_plot.columns:
                fig_alpha.data[i].x = df_plot["Date"]
                fig_alpha.data[i].y = df_plot[col]
                fig_alpha.data[i].name = f"{factor} Alpha"
                fig_alpha.data[i].hovertemplate = (
                    f"<b>Date</b>: %{{x|%Y-%m-%d}}<br>{factor} Alpha: %{{y:.4f}}<extra></extra>"
                )
            else:
                fig_alpha.data[i].x = []
                fig_alpha.data[i].y = []
                fig_alpha.data[i].name = f"{factor} Alpha"

        fig_alpha.layout.title = f"Rolling Alpha ({frequency}) - {ticker}"
        fig_alpha.layout.xaxis.title = "Date"
        fig_alpha.layout.yaxis.title = "Alpha"


def _update_single_factor_beta_widget(
    fig_beta: go.FigureWidget,
    df_plot: pd.DataFrame,
    ticker: str,
    frequency: str,
    factors: list[str],
) -> None:
    with fig_beta.batch_update():
        if df_plot.empty:
            for i, factor in enumerate(factors):
                fig_beta.data[i].x = []
                fig_beta.data[i].y = []
                fig_beta.data[i].name = f"{factor} Beta"
            fig_beta.layout.title = f"No beta data ({frequency}) - {ticker}"
            return

        for i, factor in enumerate(factors):
            col = f"Beta_{factor}"
            if col in df_plot.columns:
                fig_beta.data[i].x = df_plot["Date"]
                fig_beta.data[i].y = df_plot[col]
                fig_beta.data[i].name = f"{factor} Beta"
                fig_beta.data[i].hovertemplate = (
                    f"<b>Date</b>: %{{x|%Y-%m-%d}}<br>{factor} Beta: %{{y:.4f}}<extra></extra>"
                )
            else:
                fig_beta.data[i].x = []
                fig_beta.data[i].y = []
                fig_beta.data[i].name = f"{factor} Beta"

        fig_beta.layout.title = f"Rolling Beta ({frequency}) - {ticker}"
        fig_beta.layout.xaxis.title = "Date"
        fig_beta.layout.yaxis.title = "Beta"


def show_single_factor_dashboard(
    rolling_results_daily_single: pd.DataFrame,
    rolling_results_qtry_single: pd.DataFrame,
    factors: list[str],
) -> None:
    """
    Display one dashboard instance only.
    Figures are created once and updated in place, so charts do not duplicate.
    """
    tickers = get_single_factor_tickers(
        rolling_results_daily_single=rolling_results_daily_single,
        rolling_results_qtry_single=rolling_results_qtry_single,
    )

    if not tickers:
        print("No single-factor regression results available.")
        return

    ticker_dropdown = make_single_factor_ticker_dropdown(tickers)
    frequency_selector = make_single_factor_frequency_selector()

    fig_alpha = _empty_single_factor_alpha_widget(factors)
    fig_beta = _empty_single_factor_beta_widget(factors)

    def render(*_args):
        ticker = ticker_dropdown.value
        frequency = frequency_selector.value

        df_source = _get_single_factor_source_df(
            rolling_results_daily_single=rolling_results_daily_single,
            rolling_results_qtry_single=rolling_results_qtry_single,
            frequency=frequency,
        )
        df_plot = _filter_single_factor_plot_df(df_source, ticker)

        _update_single_factor_alpha_widget(fig_alpha, df_plot, ticker, frequency, factors)
        _update_single_factor_beta_widget(fig_beta, df_plot, ticker, frequency, factors)

    ticker_dropdown.observe(render, names="value")
    frequency_selector.observe(render, names="value")

    controls = widgets.HBox([ticker_dropdown, frequency_selector])
    display(widgets.VBox([controls, fig_alpha, fig_beta]))

    render()