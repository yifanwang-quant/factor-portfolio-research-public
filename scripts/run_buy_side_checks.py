from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check_weights(df: pd.DataFrame, weight_col: str) -> dict:
    w = df[weight_col].fillna(0.0).astype(float)
    return {
        "sum_weights": float(w.sum()),
        "min_weight": float(w.min()),
        "max_weight": float(w.max()),
        "n_positive_positions": int((w > 0).sum()),
        "hhi": float((w ** 2).sum()),
        "top5_weight": float(w.sort_values(ascending=False).head(5).sum()),
        "top10_weight": float(w.sort_values(ascending=False).head(10).sum()),
    }


def check_active_weights(df: pd.DataFrame, weight_col: str, market_col: str) -> dict:
    aw = (df[weight_col] - df[market_col]).fillna(0.0)
    return {
        "gross_active_share_proxy": float(np.abs(aw).sum() / 2.0),
        "max_overweight": float(aw.max()),
        "max_underweight": float(aw.min()),
    }


def check_backtest_path(df_cum: pd.DataFrame) -> dict:
    if df_cum.empty:
        return {
            "final_cum_return": np.nan,
            "worst_point": np.nan,
            "best_point": np.nan,
            "n_rows": 0,
        }

    last_col = df_cum.columns[-1]
    series = df_cum[last_col].dropna().astype(float)

    if series.empty:
        return {
            "final_cum_return": np.nan,
            "worst_point": np.nan,
            "best_point": np.nan,
            "n_rows": 0,
        }

    return {
        "final_cum_return": float(series.iloc[-1]),
        "worst_point": float(series.min()),
        "best_point": float(series.max()),
        "n_rows": int(series.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run buy-side style checks on saved CLI outputs."
    )
    parser.add_argument("--input-dir", required=True, type=str)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    df_bl = pd.read_csv(input_dir / "10_bl_return_weight_table.csv", index_col=0)
    df_backtest = pd.read_csv(input_dir / "13_backtest_summary.csv", index_col=0)
    df_cum = pd.read_csv(input_dir / "14_cumulative_return_table.csv", index_col=0)

    weight_col = "Optimal Weight(W_Opt)"
    market_col = "Market-Cap Weight(W)"

    report = {
        "weights": check_weights(df_bl, weight_col=weight_col),
        "active_weights": check_active_weights(
            df_bl,
            weight_col=weight_col,
            market_col=market_col,
        ),
        "backtest_path": check_backtest_path(df_cum),
        "backtest_summary": df_backtest.iloc[0].to_dict() if not df_backtest.empty else {},
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()