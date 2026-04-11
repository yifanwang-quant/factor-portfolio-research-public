from __future__ import annotations

import src.data.loaders as data_loaders
import src.data.prep as data_prep
import src.scoring.historical as scoring_historical
import src.scoring.correlation as scoring_correlation
import src.factors.regression as factor_regression
import src.scoring.factor_exposure as scoring_factor_exposure
import src.scoring.composite as scoring_composite


def test_local_pipeline_until_final_score():
    df_univ_monthly_raw = data_loaders.load_universe_monthly_10y()
    _, df_rf_monthly = data_loaders.load_factors_monthly()
    df_init_univ_monthly_10y = data_prep.prepare_universe_monthly_10y(
        df_univ_monthly_raw,
        df_rf_monthly,
    )

    df_univ_daily_raw = data_loaders.load_universe_daily_10y()
    df_factors_daily, df_rf_daily = data_loaders.load_factors_daily()
    df_init_univ_daily_10y = data_prep.prepare_universe_daily_10y(
        df_univ_daily_raw,
        df_rf_daily,
    )

    assert not df_init_univ_monthly_10y.empty
    assert not df_init_univ_daily_10y.empty
    assert "Excess_return" in df_init_univ_monthly_10y.columns
    assert "Excess_return" in df_init_univ_daily_10y.columns

    df_hist_comp_score = scoring_historical.compute_risk_return_score(df_init_univ_daily_10y)
    assert not df_hist_comp_score.empty
    assert {"Ticker", "Rank"}.issubset(df_hist_comp_score.columns)

    (
        df_corr_comp_score,
        weighted_corr_results,
        composite_weighted_corr,
        security_corr_df,
    ) = scoring_correlation.compute_correlation_score(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        exclude_etfs=True,
    )

    assert not df_corr_comp_score.empty
    assert "Rank" in df_corr_comp_score.columns
    assert isinstance(weighted_corr_results, dict)

    df_eqy_holding_factor_daily_10y = factor_regression.prepare_equity_factor_data(
        df_init_univ_daily_10y=df_init_univ_daily_10y,
        df_factors_daily=df_factors_daily.reset_index(),
    )

    factors = ["Market", "Value", "Momentum", "Quality"]

    rolling_results_daily_all, rolling_results_quarterly_all = (
        factor_regression.run_factor_regression_combined(
            df_eqy_holding_factor_daily_10y=df_eqy_holding_factor_daily_10y,
            factors=factors,
            window=252,
            step=1,
        )
    )

    rolling_results_daily_single, rolling_results_qtrly_single = (
        factor_regression.run_factor_regression_separate(
            df_eqy_holding_factor_daily_10y=df_eqy_holding_factor_daily_10y,
            factors=factors,
            return_col="Excess_return",
            window=252,
            step=1,
        )
    )

    assert not rolling_results_quarterly_all.empty
    assert not rolling_results_qtrly_single.empty

    df_factor_comp_score = scoring_factor_exposure.compute_factor_exposure_score(
        rolling_results_quarterly_all=rolling_results_quarterly_all,
        rolling_results_qtrly_single=rolling_results_qtrly_single,
        decay=0.8,
    )

    assert not df_factor_comp_score.empty
    assert {"Ticker", "CompositeScore", "Rank"}.issubset(df_factor_comp_score.columns)

    df_final_comp_score = scoring_composite.compute_final_composite_score(
        df_hist_comp_score=df_hist_comp_score,
        df_corr_comp_score=df_corr_comp_score,
        df_factor_comp_score=df_factor_comp_score,
    )

    assert not df_final_comp_score.empty
    assert {"Ticker", "Final_Rank"}.issubset(df_final_comp_score.columns)
    assert df_final_comp_score["Final_Rank"].min() == 1