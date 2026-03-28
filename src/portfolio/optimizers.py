from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp


def _as_series(mu: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(mu, pd.DataFrame):
        if mu.shape[1] != 1:
            raise ValueError("mu DataFrame must have exactly one column.")
        return mu.iloc[:, 0]
    return mu.copy()


def _cov_sqrt_psd(cov: pd.DataFrame) -> np.ndarray:
    """
    Robust square root of PSD covariance matrix using eigen decomposition.
    """
    s = cov.values
    eigvals, eigvecs = np.linalg.eigh(s)
    eigvals = np.clip(eigvals, 0, None)
    sqrt_s = eigvecs @ np.diag(np.sqrt(eigvals))
    return sqrt_s.T


def solve_mean_variance_long_only(
    posterior_mean: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float,
    etf_tickers: list[str] | None = None,
    etf_min_weight: float = 0.05,
    etf_max_weight: float = 0.15,
) -> pd.Series:
    """
    Long-only constrained mean-variance optimization with per-ETF bounds.
    """
    mu = _as_series(posterior_mean)
    tickers = list(mu.index)
    s = cov.loc[tickers, tickers].values

    n = len(tickers)
    w = cp.Variable(n)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
    ]

    if etf_tickers is not None:
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}
        for etf in etf_tickers:
            if etf in ticker_to_idx:
                idx = ticker_to_idx[etf]
                constraints += [
                    w[idx] >= etf_min_weight,
                    w[idx] <= etf_max_weight,
                ]

    objective = cp.Maximize(mu.values @ w - 0.5 * risk_aversion * cp.quad_form(w, s))
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    if w.value is None:
        raise ValueError("Mean-variance optimization failed to converge.")

    out = pd.Series(np.array(w.value).ravel(), index=tickers, name="MV_OptimalWeight")
    return out


def _max_sharpe_feasible(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_sharpe: float,
    etf_tickers: list[str] | None = None,
    etf_min_weight: float = 0.05,
    etf_max_weight: float = 0.15,
) -> tuple[bool, pd.Series | None]:
    """
    Feasibility problem for Sharpe-ratio bisection:
        mu'w >= t * ||L w||_2
    s.t. sum(w)=1, w>=0, ETF bounds
    """
    tickers = list(mu.index)
    n = len(tickers)
    w = cp.Variable(n)

    L = _cov_sqrt_psd(cov.loc[tickers, tickers])

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        mu.values @ w >= target_sharpe * cp.norm(L @ w, 2),
    ]

    if etf_tickers is not None:
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}
        for etf in etf_tickers:
            if etf in ticker_to_idx:
                idx = ticker_to_idx[etf]
                constraints += [
                    w[idx] >= etf_min_weight,
                    w[idx] <= etf_max_weight,
                ]

    problem = cp.Problem(cp.Maximize(0), constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    feasible = w.value is not None and problem.status in {"optimal", "optimal_inaccurate"}
    if feasible:
        return True, pd.Series(np.array(w.value).ravel(), index=tickers, name="MaxSharpeWeight")
    return False, None


def solve_max_sharpe_long_only(
    posterior_mean: pd.Series,
    cov: pd.DataFrame,
    etf_tickers: list[str] | None = None,
    etf_min_weight: float = 0.05,
    etf_max_weight: float = 0.15,
    lower: float = 0.0,
    upper: float = 5.0,
    tol: float = 1e-4,
    max_iter: int = 50,
) -> tuple[pd.Series, float]:
    """
    Long-only constrained max-Sharpe via SOC feasibility + bisection.
    Returns (weights, sharpe_estimate).
    """
    mu = _as_series(posterior_mean)

    best_w = None
    lo, hi = lower, upper

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        feasible, w_mid = _max_sharpe_feasible(
            mu=mu,
            cov=cov,
            target_sharpe=mid,
            etf_tickers=etf_tickers,
            etf_min_weight=etf_min_weight,
            etf_max_weight=etf_max_weight,
        )
        if feasible:
            lo = mid
            best_w = w_mid
        else:
            hi = mid

        if hi - lo < tol:
            break

    if best_w is None:
        raise ValueError("Max-Sharpe optimization failed to find a feasible solution.")

    best_w.name = "MaxSharpeWeight"
    return best_w, lo