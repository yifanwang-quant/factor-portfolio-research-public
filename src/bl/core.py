from __future__ import annotations

"""
Core Black-Litterman maths and related optimisation helpers.

This module contains the reusable numerical building blocks used by the
pipeline, while higher-level orchestration remains outside this file.
"""

import cvxpy as cp
import numpy as np
import pandas as pd


def annual_to_monthly(r):
    """
    Convert annual return(s) to monthly return(s).

    Works with scalars, NumPy arrays, and pandas objects.
    """
    return (1 + r) ** (1 / 12) - 1


def normalise(w: np.ndarray) -> np.ndarray:
    """
    Rescale a weight vector so that it sums to 1.

    If the vector sum is effectively zero, return the input unchanged.
    """
    weight_sum = w.sum()
    return w / weight_sum if abs(weight_sum) > 1e-12 else w


def long_only(w: np.ndarray) -> np.ndarray:
    """
    Project a weight vector into a long-only fully invested vector.

    Negative weights are clipped to zero, then the remaining vector is
    renormalised if possible.
    """
    w_clipped = np.clip(w, 0, None)
    weight_sum = w_clipped.sum()
    return w_clipped / weight_sum if weight_sum > 1e-12 else w_clipped


def compute_bl_posterior(
    pi: np.ndarray,
    sigma: np.ndarray,
    P: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Black-Litterman posterior mean and covariance.

    Parameters
    ----------
    pi : np.ndarray
        Equilibrium implied expected returns.
    sigma : np.ndarray
        Prior covariance matrix.
    P : np.ndarray
        Pick matrix defining the views.
    q : np.ndarray
        View-return vector.
    omega : np.ndarray
        View uncertainty matrix.
    tau : float
        Prior uncertainty scaling parameter.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Posterior expected returns and posterior covariance matrix.
    """
    tau_sigma = tau * sigma
    inv_tau_sigma = np.linalg.inv(tau_sigma)

    if P.shape[0] > 0:
        inv_omega = np.linalg.inv(omega)
        middle = inv_tau_sigma + P.T @ inv_omega @ P
        rhs = inv_tau_sigma @ pi + P.T @ inv_omega @ q
    else:
        # No views supplied: posterior collapses to the prior structure.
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
    Compute the three unconstrained / post-processed BL weight variants.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Weights based on:
        1. posterior mean with prior covariance
        2. posterior mean with posterior covariance
        3. long-only version of the first set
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
    """
    Build the core BL output table used in downstream reporting.
    """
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
    Solve constrained mean-variance optimisation across a lambda grid.

    Constraints
    -----------
    - fully invested portfolio
    - no shorting
    - ETF weights between 5% and 15%
    """
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float)

    n_assets = mu.shape[0]
    if sigma.shape != (n_assets, n_assets):
        raise ValueError(f"Sigma must be {(n_assets, n_assets)}, got {sigma.shape}")

    # Symmetrise to reduce numerical issues in quadratic optimisation.
    sigma = 0.5 * (sigma + sigma.T)
    etf_mask = np.asarray(etf_mask, dtype=bool).reshape(n_assets)

    w = cp.Variable(n_assets)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w[etf_mask] >= 0.05,
        w[etf_mask] <= 0.15,
    ]

    vols_seq, rets_seq, wts_seq = [], [], []

    # Warm-start from equal weights to help repeated solves across lambda values.
    w.value = np.full(n_assets, 1.0 / n_assets)

    for lam in lambdas:
        objective = cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, sigma))
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=solver, verbose=verbose, warm_start=True)
            if w.value is None:
                alt_solver = "OSQP" if solver != "OSQP" else "ECOS"
                problem.solve(solver=alt_solver, verbose=verbose, warm_start=True)
        except Exception:
            problem.solve(solver="SCS", verbose=verbose, warm_start=True)

        if w.value is None:
            raise RuntimeError(f"CVXPY failed at λ={lam}")

        w_opt = np.asarray(w.value, dtype=float).ravel()
        rets_seq.append(float(w_opt @ mu))
        vols_seq.append(float(np.sqrt(max(w_opt @ sigma @ w_opt, 0.0))))
        wts_seq.append(w_opt)

        # Use the previous optimum as the next initial point.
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
    """
    Compute portfolio volatility for one or more weight vectors.
    """
    sigma = np.asarray(sigma, dtype=float)
    w_matrix = np.asarray(w_matrix, dtype=float)
    return np.sqrt(
        np.maximum(np.einsum("ki,ij,kj->k", w_matrix, sigma, w_matrix), 0.0)
    )