import pandas as pd
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display, clear_output
from ipywidgets import interact

BETA_COLS = ["Beta_Market", "Beta_Value", "Beta_Momentum", "Beta_Quality"]
BETA_NAMES = ["β_Market", "β_Value", "β_Momentum", "β_Quality"]


def get_regression_tickers(
    rolling_results_daily_all: pd.DataFrame,
    rolling_results_quarterly_all: pd.DataFrame,
) -> list[str]:
    daily_tickers = set(rolling_results_daily_all["Ticker"]) if not rolling_results_daily_all.empty else set()
    quarterly_tickers = set(rolling_results_quarterly_all["Ticker"]) if not rolling_results_quarterly_all.empty else set()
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
    daily_tickers = set(rolling_results_daily_single["Ticker"]) if not rolling_results_daily_single.empty else set()
    qtry_tickers = set(rolling_results_qtry_single["Ticker"]) if not rolling_results_qtry_single.empty else set()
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