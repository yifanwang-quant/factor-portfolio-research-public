from __future__ import annotations
"""
Builds the market-cap and ETF-holdings inputs required 
for Black-Litterman priors, including Yahoo ticker mapping, 
market-cap retrieval, ETF holding aggregation, and 
candidate universe assembly.
"""
import numpy as np
import pandas as pd
import yfinance as yf

import src.config as config_mod
from src.utils.checks import require_columns
from src.data.loaders import to_yf_ticker

UNIVERSE_DIR = config_mod.RAW_DIR / "universe"
DEFAULT_ETF_HOLDINGS_PATH = UNIVERSE_DIR / "ETF Holdings 0630.xlsx"
DEFAULT_MAPPING_PATH = UNIVERSE_DIR / "Ticker mapping.csv"


def _clean_provider_ticker(series: pd.Series) -> pd.Series:
    """
    clean provider ticker helper used by this module. 
    """
    return (
        series.astype(str)
        .str.split()
        .str[0]
        .str.replace(".", "", regex=False)
    )


def _safe_float_close(x) -> float | None:
    """
    safe float close helper used by this module.
    """
    try:
        return float(pd.Series([x]).squeeze())
    except Exception:
        return None


def _latest_row_per_ticker(df: pd.DataFrame, ticker_col: str) -> pd.DataFrame:
    """
    latest row per ticker helper used by this module. 
    """
    return (
        df.groupby(ticker_col, as_index=False)
        .apply(lambda x: x.iloc[-1], include_groups=False)
        .reset_index(drop=True)
    )

def get_market_cap_usd(
    ticker: str,
    fx_date: str = "2025-07-29",
) -> tuple[str | None, float | None, float | None, float | None]:
    """
    Get market cap usd helper used by this module.
    """
    try:
        yf_ticker = to_yf_ticker(ticker)
        fx_date_ts = pd.to_datetime(fx_date)
        next_date = (fx_date_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        ticker_obj = yf.Ticker(yf_ticker)

        px = yf.download(
            yf_ticker,
            start=fx_date,
            end=next_date,
            progress=False,
            auto_adjust=False,
            threads=False,
        )

        if px.empty or "Close" not in px.columns.get_level_values(0) if isinstance(px.columns, pd.MultiIndex) else "Close" not in px.columns:
            return None, np.nan, np.nan, np.nan

        close_data = px["Close"]
        price = _safe_float_close(close_data.squeeze())
        if price is None:
            return None, np.nan, np.nan, np.nan

        info = ticker_obj.info
        shares = info.get("sharesOutstanding")
        currency = info.get("financialCurrency", "USD")

        if shares is None:
            return currency, np.nan, np.nan, np.nan

        market_cap_local = float(price) * float(shares)

        if currency == "USD":
            return currency, market_cap_local, market_cap_local, 1.0

        fx_pair = f"{currency}USD=X"
        fx_data = yf.download(
            fx_pair,
            start=fx_date,
            end=next_date,
            progress=False,
            auto_adjust=False,
            threads=False,
        )

        if fx_data.empty:
            return currency, market_cap_local, np.nan, np.nan

        fx_close_data = fx_data["Close"]
        fx_rate = _safe_float_close(fx_close_data.squeeze())
        if fx_rate is None:
            return currency, market_cap_local, np.nan, np.nan

        market_cap_usd = market_cap_local * float(fx_rate)
        return currency, market_cap_local, market_cap_usd, float(fx_rate)

    except Exception as e:
        print(f"Error with {ticker}: {e}")
        return None, np.nan, np.nan, np.nan
    
# def get_market_cap_usd(
#     ticker: str,
#     fx_date: str = "2025-07-29",
# ) -> tuple[str | None, float | None, float | None, float | None]:
#     """
#     Download market cap of a ticker and convert to USD using Yahoo FX on fx_date.
#     """
#     try:
#         ticker_obj = yf.Ticker(ticker)
#         info = ticker_obj.info

#         market_cap_local = info.get("marketCap")
#         currency = info.get("financialCurrency", "USD")

#         if market_cap_local is None:
#             return currency, None, None, None

#         if currency == "USD":
#             return currency, market_cap_local, market_cap_local, 1.0

#         fx_pair = f"{currency}USD=X"
#         fx_data = yf.download(
#             fx_pair,
#             start=fx_date,
#             end=(pd.to_datetime(fx_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
#             progress=False,
#             auto_adjust=False,
#         )

#         if fx_data.empty or "Close" not in fx_data.columns:
#             return currency, market_cap_local, None, None

#         fx_rate = _safe_float_close(fx_data["Close"].squeeze())
#         if fx_rate is None:
#             return currency, market_cap_local, None, None

#         market_cap_usd = market_cap_local * fx_rate
#         return currency, market_cap_local, market_cap_usd, fx_rate

#     except Exception as e:
#         print(f"❌ Error with {ticker}: {e}")
#         return None, None, None, None


def load_etf_holdings(
    etf_holdings_path=DEFAULT_ETF_HOLDINGS_PATH,
) -> dict[str, pd.DataFrame]:
    """
    Load and lightly standardize the 5 ETF holding sheets.
    """
    df_iitu_holding = (
        pd.read_excel(etf_holdings_path, sheet_name="IITU", skiprows=7)
        .iloc[:, [0, 1, 4, 11]]
        .set_axis(["Fund Ticker", "Name", "MV(USD)", "Ccy"], axis=1)
        .astype({"MV(USD)": float})
        .dropna(subset=["Fund Ticker", "MV(USD)"])
    )

    df_smh_holding = (
        pd.read_excel(etf_holdings_path, sheet_name="SMH", skiprows=2)
        .iloc[:, [1, 2, 6]]
        .set_axis(["Fund Ticker", "Name", "MV(USD)"], axis=1)
        .assign(**{
            "MV(USD)": lambda df: df["MV(USD)"].str.replace(r"[\$,]", "", regex=True).astype(float)
        })
        .dropna(subset=["Fund Ticker", "MV(USD)"])
    )

    df_iau_raw = pd.read_excel(etf_holdings_path, sheet_name="IAU")
    col0, col1, col2, col3 = df_iau_raw.columns[:4]

    snapshot_ts = pd.Timestamp("2025-06-30")

    df_iau_holding = (
        df_iau_raw
        .assign(
            **{col0: pd.to_datetime(df_iau_raw[col0]).dt.normalize()},
            **{
                "MV(USD)": pd.to_numeric(df_iau_raw[col1], errors="coerce")
                * pd.to_numeric(df_iau_raw[col3], errors="coerce")
            },
        )
        .loc[lambda df: df[col0].eq(snapshot_ts)]
        .reset_index(drop=True)
        .drop(columns=[col0, col1, col2, col3])
    )

    # df_iau_holding = (
    #     df_iau_raw
    #     .assign(
    #         **{col0: pd.to_datetime(df_iau_raw[col0])},
    #         **{
    #             "MV(USD)": pd.to_numeric(df_iau_raw[col1], errors="coerce")
    #             * pd.to_numeric(df_iau_raw[col3], errors="coerce")
    #         },
    #     )
    #     .query(f"`{col0}` == '2025-06-30'")
    #     .reset_index(drop=True)
    #     .drop(columns=[col0, col1, col2, col3])
    # )
    df_iau_holding.insert(0, "Fund Ticker", "IAU")
    df_iau_holding = df_iau_holding.dropna(subset=["Fund Ticker", "MV(USD)"])


    df_iwda_holding = (
        pd.read_excel(etf_holdings_path, sheet_name="IWAD", skiprows=7)
        .iloc[:, [0, 1, 4, 11]]
        .set_axis(["Fund Ticker", "Name", "MV(USD)", "Ccy"], axis=1)
        .astype({"MV(USD)": float})
        .dropna(subset=["Fund Ticker", "MV(USD)"])
    )

    df_vusa_holding = (
        pd.read_excel(etf_holdings_path, sheet_name="VUSA", skiprows=6)
        .iloc[:, [0, 1, 5]]
        .set_axis(["Fund Ticker", "Name", "MV(USD)"], axis=1)
        .assign(**{
            "MV(USD)": lambda df: df["MV(USD)"].str.replace(r"[\$,]", "", regex=True).astype(float)
        })
        .dropna(subset=["Fund Ticker", "MV(USD)"])
    )

    out = {
        "iitu": df_iitu_holding,
        "smh": df_smh_holding,
        "iau": df_iau_holding,
        "iwda": df_iwda_holding,
        "vusa": df_vusa_holding,
    }

    for key, df in out.items():
        df["Fund_Ticker_Clean"] = _clean_provider_ticker(df["Fund Ticker"])

    return out


def map_holdings_to_yf_tickers(
    etf_holdings_dfs: dict[str, pd.DataFrame],
    mapping_path=DEFAULT_MAPPING_PATH,
) -> dict[str, pd.DataFrame]:
    """
    Map provider tickers to Yahoo Finance tickers.
    """
    df_mapping = pd.read_csv(mapping_path)

    # iShares
    ticker_map = (
        df_mapping.drop_duplicates(subset=["iShares Ticker"])
        .set_index("iShares Ticker")["Yahoo Finance Ticker"]
    )
    for key in ["iitu", "iwda", "iau"]:
        etf_holdings_dfs[key]["YF Ticker"] = etf_holdings_dfs[key]["Fund_Ticker_Clean"].map(ticker_map)

    # Vanguard
    ticker_map = (
        df_mapping.drop_duplicates(subset=["Vanguard Ticker"])
        .set_index("Vanguard Ticker")["Yahoo Finance Ticker"]
    )
    etf_holdings_dfs["vusa"]["YF Ticker"] = etf_holdings_dfs["vusa"]["Fund_Ticker_Clean"].map(ticker_map)

    # VanEck
    ticker_map = (
        df_mapping.drop_duplicates(subset=["VanEck Ticker"])
        .set_index("VanEck Ticker")["Yahoo Finance Ticker"]
    )
    etf_holdings_dfs["smh"]["YF Ticker"] = etf_holdings_dfs["smh"]["Fund_Ticker_Clean"].map(ticker_map)

    return etf_holdings_dfs


def fetch_equity_market_caps(
    top_25_tickers: list[str],
    fx_date: str = "2025-07-29",
) -> pd.DataFrame:
    """
    Fetch market cap data for top 25 stocks.
    """
    results = {ticker: get_market_cap_usd(ticker, fx_date=fx_date) for ticker in top_25_tickers}

    df_market_cap_eqy = pd.DataFrame.from_dict(
        results,
        orient="index",
        columns=["ReportCurrency", "MarketCap_Local", "MarketCap_USD", "FX_Rate"],
    )
    df_market_cap_eqy.index.name = "YF Ticker"
    return df_market_cap_eqy


def build_top_25_market_cap_table(
    top_25_tickers: list[str],
    df_market_cap_eqy: pd.DataFrame,
    df_init_univ_daily_10y: pd.DataFrame,
    etf_holdings_dfs: dict[str, pd.DataFrame],
    snapshot_date: str = "2025-06-30",
    drop_row_5: bool = True,
) -> pd.DataFrame:
    """
    Build df_top_25 following Cell 14 logic.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Ticker", "Date", "SecurityType", "Name", "Sector", "Industry", "Country", "Currency"],
        context="build_top_25_market_cap_table input",
    )

    df_daily = df_init_univ_daily_10y.copy()
    df_daily["Date"] = pd.to_datetime(df_daily["Date"])

    df_top_25 = pd.DataFrame({"YF Ticker": top_25_tickers})

    end_date = pd.to_datetime(snapshot_date)
    start_date = end_date - pd.Timedelta(days=4)

    df_meta = df_daily[
        df_daily["Date"].between(start_date, end_date)
    ]

    df_top_25 = df_top_25.merge(
        df_meta[["Ticker", "SecurityType", "Name", "Sector", "Industry", "Country", "Currency"]],
        left_on="YF Ticker",
        right_on="Ticker",
        how="left",
    )

    df_top_25 = df_top_25.merge(
        df_market_cap_eqy.reset_index()[["YF Ticker", "ReportCurrency", "MarketCap_USD"]],
        on="YF Ticker",
        how="left",
    )

    df_top_25 = df_top_25.rename(columns={"MarketCap_USD": "MV(USD)"})
    df_top_25 = df_top_25.reset_index(drop=True).drop(columns=["Ticker"])
    df_top_25 = _latest_row_per_ticker(df_top_25, "YF Ticker")

    etf_tickers_clean = (
        pd.Series(
            df_daily.loc[
                df_daily["SecurityType"] == "ETF", "Ticker"
            ]
            .unique()
            .tolist()
        )
        .str.split(".")
        .str[0]
        .tolist()
    )

    for clean_etf in etf_tickers_clean:
        df_etf = etf_holdings_dfs[clean_etf.lower()]

        if "YF Ticker" not in df_etf.columns or "MV(USD)" not in df_etf.columns:
            raise ValueError(f"{clean_etf} holdings must contain 'YF Ticker' and 'MV(USD)'")

        mv_column_name = f"MV_{clean_etf}(USD)"
        df_top_25 = df_top_25.merge(
            df_etf[["YF Ticker", "MV(USD)"]].rename(columns={"MV(USD)": mv_column_name}),
            on="YF Ticker",
            how="left",
        )

    if drop_row_5 and len(df_top_25) > 5:
        df_top_25 = df_top_25.drop(index=df_top_25.index[5]).reset_index(drop=True)

    mv_etf_columns = [f"MV_{etf}(USD)" for etf in etf_tickers_clean]
    existing_mv_etf_columns = [col for col in mv_etf_columns if col in df_top_25.columns]

    df_top_25["AdjustedMV"] = df_top_25["MV(USD)"] - df_top_25[existing_mv_etf_columns].sum(axis=1)

    return df_top_25


def build_etf_market_value_table(
    etf_holdings_dfs: dict[str, pd.DataFrame],
    df_init_univ_daily_10y: pd.DataFrame,
    snapshot_date: str = "2025-06-30",
) -> pd.DataFrame:
    """
    Build ETF market-value table following Cell 14 logic.
    """
    require_columns(
        df_init_univ_daily_10y,
        ["Ticker", "Date", "SecurityType", "Name", "Currency"],
        context="build_etf_market_value_table input",
    )

    df_daily = df_init_univ_daily_10y.copy()
    df_daily["Date"] = pd.to_datetime(df_daily["Date"])

    end_date = pd.to_datetime(snapshot_date)
    start_date = end_date - pd.Timedelta(days=4)

    df_meta = df_daily[
        df_daily["Date"].between(start_date, end_date)
    ]

    etf_names = ["IAU", "IITU.L", "IWDA.L", "SMH", "VUSA.L"]
    etf_mvs = [
        etf_holdings_dfs["iau"]["MV(USD)"].sum(),
        etf_holdings_dfs["iitu"]["MV(USD)"].sum(),
        etf_holdings_dfs["iwda"]["MV(USD)"].sum(),
        etf_holdings_dfs["smh"]["MV(USD)"].sum(),
        etf_holdings_dfs["vusa"]["MV(USD)"].sum(),
    ]

    df_etf_mv = pd.DataFrame({
        "Ticker": etf_names,
        "MV(USD)": etf_mvs,
    })

    df_etf_mv = df_etf_mv.merge(
        df_meta[["Ticker", "SecurityType", "Name", "Currency"]],
        on="Ticker",
        how="left",
    )
    df_etf_mv = _latest_row_per_ticker(df_etf_mv, "Ticker")
    df_etf_mv = df_etf_mv.rename(columns={"Ticker": "YF Ticker"})

    return df_etf_mv


def prepare_bl_market_inputs(
    df_final_comp_score: pd.DataFrame,
    df_init_univ_daily_10y: pd.DataFrame,
    df_init_univ_monthly_10y: pd.DataFrame,
    etf_holdings_path=DEFAULT_ETF_HOLDINGS_PATH,
    mapping_path=DEFAULT_MAPPING_PATH,
    top_n: int = 25,
    snapshot_date: str = "2025-06-30",
    fx_date: str = "2025-07-29",
    drop_row_5: bool = True,
) -> dict[str, object]:
    """
    Full Cell 14 preparation pipeline.
    """
    require_columns(
        df_final_comp_score,
        ["Ticker", "Final_Rank"],
        context="prepare_bl_market_inputs final score input",
    )
    require_columns(
        df_init_univ_daily_10y,
        ["Ticker", "Date", "SecurityType"],
        context="prepare_bl_market_inputs daily universe input",
    )
    require_columns(
        df_init_univ_monthly_10y,
        ["Ticker", "Date", "Excess_return"],
        context="prepare_bl_market_inputs monthly universe input",
    )

    top_25_tickers = (
        df_final_comp_score
        .sort_values(by="Final_Rank", ascending=True)
        .head(top_n)["Ticker"]
        .tolist()
    )

    etf_tickers = (
        df_init_univ_daily_10y
        .loc[df_init_univ_daily_10y["SecurityType"] == "ETF", "Ticker"]
        .unique()
        .tolist()
    )

    combined_tickers = list(set(top_25_tickers + etf_tickers))

    etf_holdings_dfs = load_etf_holdings(etf_holdings_path=etf_holdings_path)
    etf_holdings_dfs = map_holdings_to_yf_tickers(
        etf_holdings_dfs=etf_holdings_dfs,
        mapping_path=mapping_path,
    )

    df_market_cap_eqy = fetch_equity_market_caps(
        top_25_tickers=top_25_tickers,
        fx_date=fx_date,
    )

    df_top_25 = build_top_25_market_cap_table(
        top_25_tickers=top_25_tickers,
        df_market_cap_eqy=df_market_cap_eqy,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        etf_holdings_dfs=etf_holdings_dfs,
        snapshot_date=snapshot_date,
        drop_row_5=drop_row_5,
    )

    df_etf_mv = build_etf_market_value_table(
        etf_holdings_dfs=etf_holdings_dfs,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        snapshot_date=snapshot_date,
    )

    cols = ["YF Ticker", "SecurityType", "MV(USD)"]

    df_candidates_mv = (
        pd.concat([df_etf_mv[cols], df_top_25[cols]], ignore_index=True)
        .sort_values(by="MV(USD)", ascending=False)
        .reset_index(drop=True)
    )
    df_candidates_mv = df_candidates_mv.rename(columns={"YF Ticker": "Ticker"})

    df_candidate_monthly_returns = (
        df_init_univ_monthly_10y[
            df_init_univ_monthly_10y["Ticker"].isin(df_candidates_mv["Ticker"])
        ]
        .loc[:, ["Ticker", "Date", "Excess_return"]]
    )

    return {
        "top_25_tickers": top_25_tickers,
        "etf_tickers": etf_tickers,
        "combined_tickers": combined_tickers,
        "df_market_cap_eqy": df_market_cap_eqy,
        "df_top_25": df_top_25,
        "df_etf_mv": df_etf_mv,
        "df_candidates_mv": df_candidates_mv,
        "df_candidate_monthly_returns": df_candidate_monthly_returns,
        "etf_holdings_dfs": etf_holdings_dfs,
    }