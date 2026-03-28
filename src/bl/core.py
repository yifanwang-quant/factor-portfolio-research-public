from __future__ import annotations

import numpy as np
import pandas as pd


def annual_to_monthly(r):
    """
    Convert annual return(s) to monthly.
    Works with scalar, numpy array, or pandas Series.
    """
    return (1 + r) ** (1 / 12) - 1


def normalise(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if abs(s) > 1e-12 else w


def long_only(w: np.ndarray) -> np.ndarray:
    w2 = np.clip(w, 0, None)
    s = w2.sum()
    return w2 / s if s > 1e-12 else w2


def compute_bl_posterior(
    pi: np.ndarray,
    sigma: np.ndarray,
    P: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Black-Litterman posterior:
    mu_bl = [(tau*Sigma)^-1 + P' Omega^-1 P]^-1 [ (tau*Sigma)^-1 pi + P' Omega^-1 q ]
    Sigma_bl = Sigma + [(tau*Sigma)^-1 + P' Omega^-1 P]^-1
    """
    tau_sigma = tau * sigma
    inv_tau_sigma = np.linalg.inv(tau_sigma)

    if P.shape[0] > 0:
        inv_omega = np.linalg.inv(omega)
        middle = inv_tau_sigma + P.T @ inv_omega @ P
        rhs = inv_tau_sigma @ pi + P.T @ inv_omega @ q
    else:
        middle = inv_tau_sigma
        rhs = inv_tau_sigma @ pi

    middle_inv = np.linalg.inv(middle)
    mu_bl = middle_inv @ rhs
    sigma_bl = sigma + middle_inv

    return mu_bl, sigma_bl


def compute_unconstrained_bl_weights(
    mu_bl: np.ndarray,
    sigma: np.ndarray,
    sigma_bl: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reproduce notebook's three unconstrained/long-only weight outputs.
    """
    w_bl_sigma = (1.0 / lam) * np.linalg.solve(sigma, mu_bl)
    w_bl_sigma_bl = (1.0 / lam) * np.linalg.solve(sigma_bl, mu_bl)

    w_bl_sigma = normalise(w_bl_sigma)
    w_bl_sigma_bl = normalise(w_bl_sigma_bl)
    w_bl_long_only = long_only(w_bl_sigma)

    return w_bl_sigma, w_bl_sigma_bl, w_bl_long_only


def build_bl_output_table(
    tickers_alphabet: list[str],
    cap_weight: np.ndarray,
    pi: np.ndarray,
    mu_bl: np.ndarray,
    w_bl_sigma: np.ndarray,
    w_bl_sigma_bl: np.ndarray,
    w_bl_long_only: np.ndarray,
    df_priors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Ticker": tickers_alphabet,
            "Cap_weight": cap_weight,
            "Pi_prior": pi,
            "Mu_BL": mu_bl,
            "W_BL_on_Sigma": w_bl_sigma,
            "W_BL_on_SigmaBL": w_bl_sigma_bl,
            "W_BL_LongOnly": w_bl_long_only,
        }
    )

    if df_priors is not None and "Mkt_Weight" in df_priors.columns:
        out = out.merge(df_priors[["Ticker", "Mkt_Weight"]], on="Ticker", how="left")
        out["Tilt_vs_Mkt"] = out["W_BL_on_Sigma"] - out["Mkt_Weight"]

    return out.set_index("Ticker")