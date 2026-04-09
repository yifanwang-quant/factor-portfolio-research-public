from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import src.bl.core as bl_core
import src.bl.covariance as bl_covariance
import src.bl.market_weights as bl_market_weights
import src.bl.reporting as bl_reporting
import src.bl.views as bl_views
import src.bl.visualization as bl_visualization
import src.portfolio.optimizers as portfolio_optimizers


DEFAULT_ETF_NAMES = ["IITU.L", "IWDA.L", "SMH", "VUSA.L", "IAU"]

DEFAULT_BL_VIEWS = [
    {"type": "absolute", "asset": "IAU", "q": 0.012, "confidence": 0.7},
    {"type": "absolute", "asset": "IWDA.L", "q": 0.043, "confidence": 0.7},
    {"type": "absolute", "asset": "VUSA.L", "q": 0.039, "confidence": 0.7},
    {"type": "absolute", "asset": "HGT.L", "q": 0.071, "confidence": 0.6},
]


def run_bl_pipeline(
    df_final_comp_score: pd.DataFrame,
    df_init_univ_daily_10y: pd.DataFrame,
    df_init_univ_monthly_10y: pd.DataFrame,
    *,
    top_n: int = 25,
    snapshot_date: str = "2025-06-30",
    fx_date: str = "2025-07-29",
    drop_row_5: bool = True,
    years: int = 5,
    tau: float | None = None,
    assumed_sharpe: float = 0.5,
    views: list[dict[str, Any]] | None = None,
    etf_names: list[str] | None = None,
    mv_maximize: bool = True,
    mv_long_only: bool = True,
    mv_etf_target: float = 0.10,
    mv_band: float = 0.05,
    mv_max_solver: str = "ECOS",
    mv_min_solver: str = "OSQP",
    sr_t_lo: float = 1e-6,
    sr_t_hi: float = 5.0,
    sr_tol: float = 1e-6,
    sr_max_iters: int = 60,
    sr_solver: str = "ECOS",
    sr_verbose: bool = False,
    lambda_grid: np.ndarray | None = None,
    viz_solver: str = "ECOS",
    viz_verbose: bool = False,
) -> dict[str, Any]:
    """
    End-to-end BL orchestration wrapper.

    It intentionally keeps all math inside existing domain modules and only
    coordinates the workflow, so notebook outputs remain consistent while the
    notebook becomes thinner.
    """
    if views is None:
        views = DEFAULT_BL_VIEWS.copy()

    if etf_names is None:
        etf_names = DEFAULT_ETF_NAMES.copy()

    if tau is None:
        tau = 1 / (years * 12)

    if lambda_grid is None:
        lambda_grid = np.logspace(-2, 1, 60)

    # -------------------------------------------------------
    # Market input preparation
    # -------------------------------------------------------
    bl_market_inputs = bl_market_weights.prepare_bl_market_inputs(
        df_final_comp_score=df_final_comp_score,
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        df_init_univ_monthly_10y=df_init_univ_monthly_10y,
        top_n=top_n,
        snapshot_date=snapshot_date,
        fx_date=fx_date,
        drop_row_5=drop_row_5,
    )

    top_25_tickers = bl_market_inputs["top_25_tickers"]
    etf_tickers = bl_market_inputs["etf_tickers"]
    combined_tickers = bl_market_inputs["combined_tickers"]
    df_market_cap_eqy = bl_market_inputs["df_market_cap_eqy"]
    df_top_25 = bl_market_inputs["df_top_25"]
    df_etf_mv = bl_market_inputs["df_etf_mv"]
    df_candidates_mv = bl_market_inputs["df_candidates_mv"]
    df_candidate_monthly_returns = bl_market_inputs["df_candidate_monthly_returns"]
    etf_holdings_dfs = bl_market_inputs["etf_holdings_dfs"]

    # -------------------------------------------------------
    # BL prior / posterior
    # -------------------------------------------------------
    df5, ret_wide = bl_covariance.build_bl_return_window(
        df_candidate_monthly_returns=df_candidate_monthly_returns,
        years=years,
    )

    df_Sigma = bl_covariance.estimate_ledoit_wolf_covariance(
        ret_wide=ret_wide,
        annualization_factor=12.0,
    )

    tickers_alphabet = df_Sigma.index.tolist()

    w = bl_covariance.compute_market_cap_weights(
        df_candidates_mv=df_candidates_mv,
        tickers=tickers_alphabet,
    )

    w_vec, Sigma, sigma_mkt = bl_covariance.compute_market_portfolio_stats(
        w=w,
        df_sigma=df_Sigma,
    )

    lam = bl_covariance.compute_risk_aversion_from_market_portfolio(
        sigma_mkt=sigma_mkt,
        assumed_sharpe=assumed_sharpe,
    )

    pi_fix = bl_covariance.compute_implied_equilibrium_returns(
        df_sigma=df_Sigma,
        w=w,
        lam=lam,
    )

    pi_fix_m = bl_core.annual_to_monthly(pi_fix)

    df_priors = (
        pd.DataFrame(
            {
                "Ticker": tickers_alphabet,
                "Cap_Weight": w.reindex(tickers_alphabet).values,
                "Pi_Annual": pi_fix.reindex(tickers_alphabet).values,
            }
        )
        .dropna(subset=["Ticker", "Pi_Annual"])
        .sort_values("Pi_Annual", ascending=False)
        .reset_index(drop=True)
    )

    pi = df_priors.set_index("Ticker")["Pi_Annual"].reindex(tickers_alphabet).values

    P, q_vec, conf = bl_views.build_pick_matrix_q_confidences(
        views=views,
        ticker_list=tickers_alphabet,
    )

    Omega = bl_views.build_omega(
        P=P,
        sigma=Sigma,
        tau=tau,
        confidences=conf,
    )

    mu_bl, Sigma_bl = bl_core.compute_bl_posterior(
        pi=pi,
        sigma=Sigma,
        P=P,
        q=q_vec,
        omega=Omega,
        tau=tau,
    )

    w_bl_Sigma, w_bl_SigmaBL, w_bl_longonly = bl_core.compute_unconstrained_bl_weights(
        mu_bl=mu_bl,
        sigma=Sigma,
        sigma_bl=Sigma_bl,
        lam=lam,
    )

    cap_weight = df_priors.set_index("Ticker")["Cap_Weight"].reindex(tickers_alphabet).values
    pi = df_priors.set_index("Ticker")["Pi_Annual"].reindex(tickers_alphabet).values

    out = bl_core.build_bl_output_table(
        tickers_alphabet=tickers_alphabet,
        cap_weight=cap_weight,
        pi=pi,
        mu_bl=mu_bl,
        w_bl_sigma=w_bl_Sigma,
        w_bl_sigma_bl=w_bl_SigmaBL,
        w_bl_long_only=w_bl_longonly,
        df_priors=df_priors,
    )

    bl_closed_form_return = float(w_bl_Sigma @ mu_bl)
    bl_closed_form_var = float(w_bl_Sigma @ Sigma @ w_bl_Sigma)
    bl_closed_form_vol = float(np.sqrt(max(bl_closed_form_var, 0.0)))

    # -------------------------------------------------------
    # MV optimization
    # -------------------------------------------------------
    mv_result = portfolio_optimizers.solve_bl_mean_variance(
        mu=mu_bl,
        sigma=Sigma,
        tickers=tickers_alphabet,
        etf_names=etf_names,
        lam=lam,
        maximize=mv_maximize,
        long_only=mv_long_only,
        etf_target=mv_etf_target,
        band=mv_band,
        max_solver=mv_max_solver,
        min_solver=mv_min_solver,
    )

    w_opt = pd.Series(
        mv_result["weights"],
        index=tickers_alphabet,
        name="MV_BL_Weights",
    )
    w_mv_df = w_opt.to_frame(name="W_MV_B_L_ETF5-15")

    out = out.join(w_mv_df, how="left")
    mv_col = out.pop("W_MV_B_L_ETF5-15")
    out.insert(0, "W_MV_B_L_ETF5-15", mv_col)

    # -------------------------------------------------------
    # Max Sharpe optimization
    # -------------------------------------------------------
    is_etf = np.array([t in etf_names for t in tickers_alphabet], dtype=bool)
    is_non_etf = ~is_etf

    max_sharpe_result = portfolio_optimizers.max_sharpe_soc_bisection(
        mu=mu_bl,
        sigma=Sigma,
        is_etf=is_etf,
        is_non_etf=is_non_etf,
        t_lo=sr_t_lo,
        t_hi=sr_t_hi,
        tol=sr_tol,
        max_iters=sr_max_iters,
        solver=sr_solver,
        verbose=sr_verbose,
    )

    sr_weights = pd.Series(
        max_sharpe_result["weights"],
        index=tickers_alphabet,
        name="w*",
    )
    w_sr_df = sr_weights.to_frame(name="W_SR_B_L_ETF5-15")

    out = out.join(w_sr_df, how="left")
    sr_col = out.pop("W_SR_B_L_ETF5-15")
    out.insert(0, "W_SR_B_L_ETF5-15", sr_col)

    # -------------------------------------------------------
    # Reporting
    # -------------------------------------------------------
    df_BL_rtn_wgt = bl_reporting.build_bl_return_weight_table(
        out=out,
        posterior_col="Mu_BL",
        prior_col="Pi_prior",
        optimal_weight_col="W_MV_B_L_ETF5-15",
        market_weight_col="Cap_weight",
        sort_by="Optimal Weight(W_Opt)",
        ascending=False,
    )

    # -------------------------------------------------------
    # Charts
    # -------------------------------------------------------
    charts = bl_visualization.build_bl_lambda_composition_charts(
        tickers_alphabet=tickers_alphabet,
        etf_names=etf_names,
        pi=pi,
        sigma=Sigma,
        mu_bl=mu_bl,
        sigma_bl=Sigma_bl,
        lambdas=lambda_grid,
        solver=viz_solver,
        verbose=viz_verbose,
    )

    return {
        # market input stage
        "bl_market_inputs": bl_market_inputs,
        "top_25_tickers": top_25_tickers,
        "etf_tickers": etf_tickers,
        "combined_tickers": combined_tickers,
        "df_market_cap_eqy": df_market_cap_eqy,
        "df_top_25": df_top_25,
        "df_etf_mv": df_etf_mv,
        "df_candidates_mv": df_candidates_mv,
        "df_candidate_monthly_returns": df_candidate_monthly_returns,
        "etf_holdings_dfs": etf_holdings_dfs,
        # prior / posterior stage
        "df5": df5,
        "ret_wide": ret_wide,
        "df_Sigma": df_Sigma,
        "tickers_alphabet": tickers_alphabet,
        "w": w,
        "w_vec": w_vec,
        "Sigma": Sigma,
        "sigma_mkt": sigma_mkt,
        "lam": lam,
        "pi_fix": pi_fix,
        "pi_fix_m": pi_fix_m,
        "df_priors": df_priors,
        "pi": pi,
        "views": views,
        "P": P,
        "q": q_vec,
        "conf": conf,
        "Omega": Omega,
        "mu_bl": mu_bl,
        "Sigma_bl": Sigma_bl,
        "w_bl_Sigma": w_bl_Sigma,
        "w_bl_SigmaBL": w_bl_SigmaBL,
        "w_bl_longonly": w_bl_longonly,
        "out": out,
        "bl_closed_form_return": bl_closed_form_return,
        "bl_closed_form_vol": bl_closed_form_vol,
        # optimized stage
        "mv_result": mv_result,
        "max_sharpe_result": max_sharpe_result,
        "df_BL_rtn_wgt": df_BL_rtn_wgt,
        # chart stage
        **charts,
    }