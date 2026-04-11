from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import src.config as config_mod
import src.data.loaders as data_loaders
import src.data.prep as data_prep

import src.scoring.historical as scoring_historical
import src.scoring.correlation as scoring_correlation
import src.factors.regression as factor_regression
import src.scoring.factor_exposure as scoring_factor_exposure
import src.scoring.composite as scoring_composite

import src.pipeline.run_bl as pipeline_bl
import src.pipeline.run_backtest as pipeline_backtest


DEFAULTS = {
    "top_n": 25,
    "snapshot_date": "2025-06-30",
    "fx_date": "2025-07-29",
    "years": 5,
    "assumed_sharpe": 0.5,
    "mv_etf_target": 0.10,
    "mv_band": 0.05,
    "min_weight": 0.005,
    "roll_window": 252,
    "factor_window": 252,
    "lambda_grid_start_exp": -2,
    "lambda_grid_end_exp": 1,
    "lambda_grid_points": 60,
}


def save_csv(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def save_plotly_html(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path))


def save_plotly_png(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full research pipeline from command line."
    )
    parser.add_argument("--top-n", type=int, default=DEFAULTS["top_n"])
    parser.add_argument("--snapshot-date", type=str, default=DEFAULTS["snapshot_date"])
    parser.add_argument("--fx-date", type=str, default=DEFAULTS["fx_date"])
    parser.add_argument("--years", type=int, default=DEFAULTS["years"])
    parser.add_argument(
        "--assumed-sharpe",
        type=float,
        default=DEFAULTS["assumed_sharpe"],
    )
    parser.add_argument(
        "--mv-etf-target",
        type=float,
        default=DEFAULTS["mv_etf_target"],
    )
    parser.add_argument("--mv-band", type=float, default=DEFAULTS["mv_band"])
    parser.add_argument("--min-weight", type=float, default=DEFAULTS["min_weight"])
    parser.add_argument("--roll-window", type=int, default=DEFAULTS["roll_window"])
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(config_mod.PROJECT_ROOT / "outputs" / "cli_run"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1/8 - Load monthly data")
    df_univ_monthly_raw = data_loaders.load_universe_monthly_10y()
    _, df_rf_monthly = data_loaders.load_factors_monthly()
    df_init_univ_monthly_10y = data_prep.prepare_universe_monthly_10y(
        df_univ_monthly_raw,
        df_rf_monthly,
    )

    print("Step 2/8 - Load daily data")
    df_univ_daily_raw = data_loaders.load_universe_daily_10y()
    df_factors_daily, df_rf_daily = data_loaders.load_factors_daily()
    df_init_univ_daily_10y = data_prep.prepare_universe_daily_10y(
        df_univ_daily_raw,
        df_rf_daily,
    )

    # load_factors_daily() returns factors indexed by Date and rf as a dataframe with Date column
    df_factors_daily_for_merge = df_factors_daily.reset_index()

    print("Step 3/8 - Historical performance score")
    df_hist_comp_score = scoring_historical.compute_risk_return_score(
        df_init_univ_daily_10y
    )

    print("Step 4/8 - Correlation score")
    (
        df_corr_comp_score,
        weighted_corr_results,
        composite_weighted_corr,
        security_corr_df,
    ) = scoring_correlation.compute_correlation_score(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        exclude_etfs=True,
    )

    print("Step 5/8 - Factor regressions")
    df_eqy_holding_factor_daily_10y = factor_regression.prepare_equity_factor_data(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        df_factors_daily=df_factors_daily_for_merge,
    )

    factors = ["Market", "Value", "Momentum", "Quality"]

    rolling_results_daily_all, rolling_results_quarterly_all = (
        factor_regression.run_factor_regression_combined(
            df_eqy_holding_factor_daily_10y=df_eqy_holding_factor_daily_10y,
            factors=factors,
            window=DEFAULTS["factor_window"],
            step=1,
        )
    )

    rolling_results_daily_single, rolling_results_qtrly_single = (
        factor_regression.run_factor_regression_separate(
            df_eqy_holding_factor_daily_10y=df_eqy_holding_factor_daily_10y,
            factors=factors,
            return_col="Excess_return",
            window=DEFAULTS["factor_window"],
            step=1,
        )
    )

    print("Step 6/8 - Factor exposure + final score")
    df_factor_comp_score = scoring_factor_exposure.compute_factor_exposure_score(
        rolling_results_quarterly_all=rolling_results_quarterly_all,
        rolling_results_qtrly_single=rolling_results_qtrly_single,
        decay=0.8,
    )

    df_final_comp_score = scoring_composite.compute_final_composite_score(
        df_hist_comp_score=df_hist_comp_score,
        df_corr_comp_score=df_corr_comp_score,
        df_factor_comp_score=df_factor_comp_score,
        historical_perf_weight=0.45,
        factor_exposure_weight=0.35,
        pairwise_corr_weight=0.20,
    )

    print("Step 7/8 - BL pipeline")
    bl_results = pipeline_bl.run_bl_pipeline(
        df_final_comp_score=df_final_comp_score,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        df_init_univ_monthly_10y=df_init_univ_monthly_10y,
        top_n=args.top_n,
        snapshot_date=args.snapshot_date,
        fx_date=args.fx_date,
        drop_row_5=True,
        years=args.years,
        tau=None,
        assumed_sharpe=args.assumed_sharpe,
        views=None,
        etf_names=None,
        mv_maximize=True,
        mv_long_only=True,
        mv_etf_target=args.mv_etf_target,
        mv_band=args.mv_band,
        mv_max_solver="ECOS",
        mv_min_solver="OSQP",
        sr_t_lo=1e-6,
        sr_t_hi=5.0,
        sr_tol=1e-6,
        sr_max_iters=60,
        sr_solver="ECOS",
        sr_verbose=False,
        lambda_grid=np.logspace(
            DEFAULTS["lambda_grid_start_exp"],
            DEFAULTS["lambda_grid_end_exp"],
            DEFAULTS["lambda_grid_points"],
        ),
        viz_solver="ECOS",
        viz_verbose=False,
    )

    df_BL_rtn_wgt = bl_results["df_BL_rtn_wgt"]

    print("Step 8/8 - Backtest pipeline")
    backtest_results = pipeline_backtest.run_backtest_pipeline(
        df_bl_rtn_wgt=df_BL_rtn_wgt,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        df_factors_daily=df_factors_daily_for_merge,
        factor_cols=["Market", "Value", "Momentum", "Quality"],
        weight_col="Optimal Weight(W_Opt)",
        min_weight=args.min_weight,
        lookback_years=5,
        roll_window=args.roll_window,
        sample_to_qe=True,
        add_const=True,
        annualize_alpha=True,
        periods_per_year=252,
        date_col="Date",
        top_n=None,
        portfolio_name="MV Optimized Portfolio",
    )

    print("Saving tables")
    save_csv(df_hist_comp_score, output_dir / "01_hist_score.csv", index=False)
    save_csv(df_corr_comp_score, output_dir / "02_corr_score.csv", index=False)
    save_csv(security_corr_df, output_dir / "03_security_corr_table.csv", index=True)
    save_csv(
        rolling_results_quarterly_all,
        output_dir / "04_factor_reg_combined_q.csv",
        index=False,
    )
    save_csv(
        rolling_results_qtrly_single,
        output_dir / "05_factor_reg_single_q.csv",
        index=False,
    )
    save_csv(df_factor_comp_score, output_dir / "06_factor_exposure_score.csv", index=False)
    save_csv(df_final_comp_score, output_dir / "07_final_composite_score.csv", index=False)
    save_csv(bl_results["df_priors"], output_dir / "08_bl_priors.csv", index=False)
    save_csv(bl_results["out"], output_dir / "09_bl_output_table.csv", index=True)
    save_csv(df_BL_rtn_wgt, output_dir / "10_bl_return_weight_table.csv", index=True)
    save_csv(backtest_results["holdings_summary"], output_dir / "11_holdings_summary.csv", index=True)
    save_csv(backtest_results["weight_drift"], output_dir / "12_weight_drift.csv", index=True)
    save_csv(backtest_results["backtest_summary"], output_dir / "13_backtest_summary.csv", index=True)
    save_csv(
        backtest_results["cumulative_return_table"],
        output_dir / "14_cumulative_return_table.csv",
        index=True,
    )
    save_csv(backtest_results["joint_q"], output_dir / "15_joint_factor_diag_q.csv", index=True)

    summary = {
        "top_n": args.top_n,
        "snapshot_date": args.snapshot_date,
        "fx_date": args.fx_date,
        "years": args.years,
        "assumed_sharpe": args.assumed_sharpe,
        "mv_etf_target": args.mv_etf_target,
        "mv_band": args.mv_band,
        "min_weight": args.min_weight,
        "roll_window": args.roll_window,
        "bl_closed_form_return": float(bl_results["bl_closed_form_return"]),
        "bl_closed_form_vol": float(bl_results["bl_closed_form_vol"]),
        "mv_opt_return": float(bl_results["mv_result"]["return"]),
        "mv_opt_vol": float(bl_results["mv_result"]["vol"]),
        "max_sharpe_return": float(bl_results["max_sharpe_result"]["return"]),
        "max_sharpe_vol": float(bl_results["max_sharpe_result"]["vol"]),
        "max_sharpe_ratio": float(bl_results["max_sharpe_result"]["sharpe"]),
        "output_dir": str(output_dir),
    }

    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saving charts")
    charts_dir = output_dir / "charts"

    # -------------------------
    # BL charts
    # -------------------------
    save_plotly_html(
        bl_results["fig_bl_comp"],
        charts_dir / "bl_composition_vs_vol.html",
    )
    save_plotly_html(
        bl_results["fig_bl_comp_lambda"],
        charts_dir / "bl_composition_vs_lambda.html",
    )

    # Optional PNG export (requires: pip install kaleido)
    # save_plotly_png(
    #     bl_results["fig_bl_comp"],
    #     charts_dir / "bl_composition_vs_vol.png",
    # )
    # save_plotly_png(
    #     bl_results["fig_bl_comp_lambda"],
    #     charts_dir / "bl_composition_vs_lambda.png",
    # )

    # -------------------------
    # Portfolio diagnostics charts
    # -------------------------
    save_plotly_html(
        backtest_results["fig_alpha_joint_q"],
        charts_dir / "alpha_joint_q.html",
    )
    save_plotly_html(
        backtest_results["fig_betas_joint_q"],
        charts_dir / "betas_joint_q.html",
    )

    # Optional PNG export (requires: pip install kaleido)
    # save_plotly_png(
    #     backtest_results["fig_alpha_joint_q"],
    #     charts_dir / "alpha_joint_q.png",
    # )
    # save_plotly_png(
    #     backtest_results["fig_betas_joint_q"],
    #     charts_dir / "betas_joint_q.png",
    # )

    # -------------------------
    # Univariate diagnostics charts
    # -------------------------
    for factor, fig in backtest_results["fig_alpha_uni_q"].items():
        safe_name = str(factor).lower().replace(" ", "_")
        save_plotly_html(
            fig,
            charts_dir / f"alpha_uni_{safe_name}.html",
        )

        # Optional PNG export
        # save_plotly_png(
        #     fig,
        #     charts_dir / f"alpha_uni_{safe_name}.png",
        # )

    for factor, fig in backtest_results["fig_beta_uni_q"].items():
        safe_name = str(factor).lower().replace(" ", "_")
        save_plotly_html(
            fig,
            charts_dir / f"beta_uni_{safe_name}.html",
        )

        # Optional PNG export
        # save_plotly_png(
        #     fig,
        #     charts_dir / f"beta_uni_{safe_name}.png",
        # )

    print("Done")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()