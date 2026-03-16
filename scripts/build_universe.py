from pathlib import Path
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pandas as pd
import yfinance as yf


# Get project root (parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data/raw/universe"
PROCESSED_DIR = PROJECT_ROOT / "data/processed/universe"

INPUT_FILE = RAW_DIR / "Initial universe.xlsx"
DAILY_OUTPUT = PROCESSED_DIR / "df_init_univ_daily_10y.csv"
MONTHLY_OUTPUT = PROCESSED_DIR / "df_init_univ_monthly_10y.csv"

def compute_10y_window():
    return pd.Timestamp("2015-05-31"), pd.Timestamp("2025-06-30")

# def compute_10y_window():
#     today = datetime.today()
#     same_date_last_month = today - relativedelta(months=1)
#     first_of_last_month = same_date_last_month.replace(day=1)
#     end_date = first_of_last_month - timedelta(days=1)

#     day_10y_ago = end_date - relativedelta(years=10)
#     first_of_last_month_10y_ago = day_10y_ago.replace(day=1)
#     start_date = first_of_last_month_10y_ago - timedelta(days=1)

#     return start_date, end_date


def read_universe(file_path: Path):
    df_holdings = pd.read_excel(file_path, sheet_name="Holdings")
    holding_tickers = df_holdings.iloc[:, 1].astype(str).tolist()

    df_candidates = pd.read_excel(file_path, sheet_name="Candidates")
    candidate_tickers = df_candidates.iloc[:, 1].astype(str).tolist()

    return holding_tickers + candidate_tickers


def download_ticker_data(ticker, start_date, end_date):
    yf_ticker = yf.Ticker(ticker)
    info = yf_ticker.info

    hist = yf_ticker.history(
        start=start_date,
        end=end_date + pd.Timedelta(days=1),
        interval="1d"
    )

    if hist.empty:
        return None

    hist.reset_index(inplace=True)
    hist.insert(0, "Ticker", ticker)

    hist.insert(1, "SecurityType", info.get("quoteType", ""))
    hist.insert(2, "Name", info.get("longName"))
    hist.insert(3, "Sector", info.get("sector"))
    hist.insert(4, "Industry", info.get("industry"))
    hist.insert(5, "Country", info.get("country"))
    hist.insert(6, "Currency", info.get("currency"))

    return hist


def build_universe():
    print("Reading universe...")
    tickers = read_universe(INPUT_FILE)
    start_date, end_date = compute_10y_window()

    print(f"Downloading data from {start_date.date()} to {end_date.date()}")

    all_data = []

    for t in tickers:
        try:
            print(f"Downloading {t}")
            df = download_ticker_data(t, start_date, end_date)
            if df is not None:
                all_data.append(df)
        except Exception as e:
            print(f"Error downloading {t}: {e}")

    df_daily = pd.concat(all_data, ignore_index=True)
    df_daily = df_daily.drop(columns=['Open','High','Low','Volume','Dividends','Stock Splits','Capital Gains'])

    print("Generating monthly dataset...")
    # df_daily["Date"] = pd.to_datetime(df_daily["Date"], utc=True).dt.tz_localize(None)
    df_daily['Date'] = pd.to_datetime(df_daily['Date'], utc=True).dt.tz_convert('Europe/London').dt.tz_localize(None)
    df_daily["YearMonth"] = df_daily["Date"].dt.to_period("M")
    df_daily['Date'] = df_daily['Date'].dt.strftime('%Y-%m-%d')


    df_monthly = (
        df_daily.sort_values("Date")
        .groupby(["Ticker", "YearMonth"])
        .last()
        .reset_index()
    )
    df_daily = df_daily.drop(columns=['YearMonth'])
    df_monthly = df_monthly.drop(columns=['YearMonth'])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Saving outputs...")
    df_daily.to_csv(DAILY_OUTPUT, index=False)
    df_monthly.to_csv(MONTHLY_OUTPUT, index=False)

    print("Universe build complete.")


if __name__ == "__main__":
    build_universe()
