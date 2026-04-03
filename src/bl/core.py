from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp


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


def frontier_from_lambda_cvxpy(
    mu,
    sigma,
    lambdas,
    etf_mask,
    solver: str = "ECOS",
    verbose: bool = False,
):
    """
    Solve MV optimization repeatedly across a lambda grid.

    Constraints:
    - sum weights = 1
    - no shorting
    - ETF weights between 5% and 15%
    """
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float)

    n = mu.shape[0]
    if sigma.shape != (n, n):
        raise ValueError(f"Sigma must be {(n, n)}, got {sigma.shape}")

    sigma = 0.5 * (sigma + sigma.T)
    etf_mask = np.asarray(etf_mask, dtype=bool).reshape(n,)

    w = cp.Variable(n)
    cons = [
        cp.sum(w) == 1,
        w >= 0,
        w[etf_mask] >= 0.05,
        w[etf_mask] <= 0.15,
    ]

    vols_seq, rets_seq, wts_seq = [], [], []
    w.value = np.full(n, 1.0 / n)

    for lam in lambdas:
        obj = cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, sigma))
        prob = cp.Problem(obj, cons)

        try:
            prob.solve(solver=solver, verbose=verbose, warm_start=True)
            if w.value is None:
                alt = "OSQP" if solver != "OSQP" else "ECOS"
                prob.solve(solver=alt, verbose=verbose, warm_start=True)
        except Exception:
            prob.solve(solver="SCS", verbose=verbose, warm_start=True)

        if w.value is None:
            raise RuntimeError(f"CVXPY failed at λ={lam}")

        w_opt = np.array(w.value, dtype=float).ravel()
        rets_seq.append(float(w_opt @ mu))
        vols_seq.append(float(np.sqrt(max(w_opt @ sigma @ w_opt, 0.0))))
        wts_seq.append(w_opt)
        w.value = w_opt

    vols_seq = np.asarray(vols_seq)
    rets_seq = np.asarray(rets_seq)
    w_seq = np.vstack(wts_seq)

    order = np.argsort(vols_seq)
    vols_sorted = vols_seq[order]
    rets_sorted = rets_seq[order]
    wts_sorted = [wts_seq[i] for i in order]

    return vols_sorted, rets_sorted, wts_sorted, np.asarray(lambdas), w_seq


def vol_from_weights(w_matrix, sigma):
    sigma = np.asarray(sigma, dtype=float)
    w_matrix = np.asarray(w_matrix, dtype=float)
    return np.sqrt(np.maximum(np.einsum("ki,ij,kj->k", w_matrix, sigma, w_matrix), 0.0))