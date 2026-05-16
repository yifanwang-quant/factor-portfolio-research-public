from __future__ import annotations
"""
Combines historical performance, factor exposure, and 
correlation ranks into the final candidate ranking used by 
the BL pipeline.
"""
import pandas as pd


def compute_final_composite_score(
    df_hist_comp_score: pd.DataFrame,
    df_corr_comp_score: pd.DataFrame,
    df_factor_comp_score: pd.DataFrame,
    historical_perf_weight: float = 0.45,
    factor_exposure_weight: float = 0.35,
    pairwise_corr_weight: float = 0.20,
) -> pd.DataFrame:
    """
    Reproduce original notebook Cell 13 exactly:
    - merge component ranks by Ticker
    - compute weighted average rank
    - compute final rank from weighted average rank
    """
    rank_perf = df_hist_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_HistoricalPerf"}
    )

    rank_factor = df_factor_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_FactorExposure"}
    )

    rank_corr = df_corr_comp_score[["Ticker", "Rank"]].rename(
        columns={"Rank": "Rank_PairwiseCorr"}
    )

    df_final_comp_score = (
        rank_perf
        .merge(rank_factor, on="Ticker", how="inner")
        .merge(rank_corr, on="Ticker", how="inner")
    )

    df_final_comp_score["Weighted_Avg_Rank"] = (
        df_final_comp_score["Rank_HistoricalPerf"] * historical_perf_weight
        + df_final_comp_score["Rank_FactorExposure"] * factor_exposure_weight
        + df_final_comp_score["Rank_PairwiseCorr"] * pairwise_corr_weight
    )

    df_final_comp_score = df_final_comp_score.assign(
        Final_Rank=df_final_comp_score["Weighted_Avg_Rank"]
        .rank(ascending=True, method="min")
        .astype(int)
    ).sort_values(by="Final_Rank").reset_index(drop=True)

    return df_final_comp_score