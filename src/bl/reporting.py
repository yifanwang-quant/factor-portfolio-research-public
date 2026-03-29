from __future__ import annotations

import pandas as pd


DEFAULT_BL_REPORT_COLUMNS = {
    "posterior_return": "Mu_BL",
    "prior_return": "Pi_prior",
    "optimal_weight": "W_MV_B_L_ETF5-15",
    "market_cap_weight": "Cap_weight",
}


DEFAULT_DISPLAY_NAMES = {
    "Mu_BL": "Posterior Return(E(R))",
    "Pi_prior": "Prior Return(Π)",
    "W_MV_B_L_ETF5-15": "Optimal Weight(W_Opt)",
    "Cap_weight": "Market-Cap Weight(W)",
}


def build_bl_return_weight_table(
    out: pd.DataFrame,
    posterior_col: str = DEFAULT_BL_REPORT_COLUMNS["posterior_return"],
    prior_col: str = DEFAULT_BL_REPORT_COLUMNS["prior_return"],
    optimal_weight_col: str = DEFAULT_BL_REPORT_COLUMNS["optimal_weight"],
    market_weight_col: str = DEFAULT_BL_REPORT_COLUMNS["market_cap_weight"],
    sort_by: str = "Optimal Weight(W_Opt)",
    ascending: bool = False,
) -> pd.DataFrame:
    """
    Build a clean Black-Litterman reporting table comparing:
    - posterior vs prior expected return
    - optimal vs market-cap weights

    Parameters
    ----------
    out : pd.DataFrame
        BL output dataframe indexed by ticker.
    posterior_col : str
        Column name for BL posterior expected return.
    prior_col : str
        Column name for prior/implied return.
    optimal_weight_col : str
        Column name for optimized portfolio weight.
    market_weight_col : str
        Column name for market-cap weight.
    sort_by : str
        Final display sort column after renaming.
    ascending : bool
        Sort direction.

    Returns
    -------
    pd.DataFrame
        Clean reporting table.
    """
    required_cols = [
        posterior_col,
        prior_col,
        optimal_weight_col,
        market_weight_col,
    ]
    missing = [c for c in required_cols if c not in out.columns]
    if missing:
        raise KeyError(f"Missing required columns in BL output: {missing}")

    df = out.loc[:, required_cols].copy()

    rename_map = {
        posterior_col: "Posterior Return(E(R))",
        prior_col: "Prior Return(Π)",
        optimal_weight_col: "Optimal Weight(W_Opt)",
        market_weight_col: "Market-Cap Weight(W)",
    }
    df = df.rename(columns=rename_map)

    df["E(R) - Π"] = df["Posterior Return(E(R))"] - df["Prior Return(Π)"]
    df["W_Opt - W"] = df["Optimal Weight(W_Opt)"] - df["Market-Cap Weight(W)"]

    ordered_cols = [
        "Posterior Return(E(R))",
        "Prior Return(Π)",
        "E(R) - Π",
        "Optimal Weight(W_Opt)",
        "Market-Cap Weight(W)",
        "W_Opt - W",
    ]
    df = df[ordered_cols]

    df = df.sort_values(sort_by, ascending=ascending)

    return df


def style_bl_return_weight_table(
    df: pd.DataFrame,
    fmt: str = "{:.2%}",
):
    """
    Return a styled BL reporting table for notebook display.
    """
    return df.style.format(fmt)