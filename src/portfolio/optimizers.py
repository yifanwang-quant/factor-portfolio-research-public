from __future__ import annotations
"""
Solves constrained Black-Litterman mean-variance and 
max-Sharpe optimisation problems with ETF band constraints.
"""
import numpy as np
import cvxpy as cp

from src.portfolio.constraints import ensure_psd


def solve_bl_mean_variance(
    mu: np.ndarray,
    sigma: np.ndarray,
    tickers: list[str],
    etf_names: list[str],
    lam: float,
    maximize: bool = True,
    long_only: bool = True,
    etf_target: float = 0.10,
    band: float = 0.05,
    max_solver: str = "ECOS",
    min_solver: str = "OSQP",
) -> dict[str, object]:
    """
    Solve BL mean-variance optimization with:
    - budget constraint
    - optional long-only
    - ETF lower/upper band constraints
    """
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = ensure_psd(np.asarray(sigma, dtype=float))
    n = mu.shape[0]

    w = cp.Variable(n)

    if maximize:
        objective = cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, sigma))
    else:
        objective = cp.Minimize(0.5 * lam * cp.quad_form(w, sigma) - mu @ w)

    constraints = [cp.sum(w) == 1]

    if long_only:
        constraints += [w >= 0]

    indices = [list(tickers).index(t) for t in etf_names if t in tickers]
    if len(indices) > 0:
        constraints.append(w[indices] >= etf_target - band)
        constraints.append(w[indices] <= etf_target + band)

    prob = cp.Problem(objective, constraints)

    if maximize:
        prob.solve(solver=max_solver)
    else:
        prob.solve(solver=min_solver)

    w_val = np.asarray(w.value).ravel()
    port_ret = float(w_val @ mu)
    port_var = float(w_val @ sigma @ w_val)
    port_vol = float(np.sqrt(max(port_var, 0.0)))

    return {
        "weights": w_val,
        "return": port_ret,
        "vol": port_vol,
        "status": prob.status,
        "sigma_used": sigma,
        "etf_indices": indices,
    }


def max_sharpe_soc_bisection(
    mu: np.ndarray,
    sigma: np.ndarray,
    is_etf: np.ndarray,
    is_non_etf: np.ndarray | None = None,
    t_lo: float = 1e-6,
    t_hi: float = 5.0,
    tol: float = 1e-6,
    max_iters: int = 60,
    solver: str = "ECOS",
    verbose: bool = False,
) -> dict[str, object]:
    """
    Max Sharpe ratio via SOC feasibility + bisection.
    This version preserves the original notebook logic while making the
    solve path a bit more robust numerically, and suppresses solver
    accuracy warnings locally around prob.solve(...).
    """
    import warnings

    mu = np.asarray(mu, dtype=np.float64).ravel()
    sigma = np.asarray(sigma, dtype=np.float64)

    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"sigma must be a square matrix, got shape {sigma.shape}")
    if mu.shape[0] != sigma.shape[0]:
        raise ValueError(
            f"mu length {mu.shape[0]} does not match sigma dimension {sigma.shape[0]}"
        )

    n = mu.shape[0]

    # Symmetrize covariance for numerical stability
    sigma = 0.5 * (sigma + sigma.T)

    # Robust Sigma^{1/2}
    evals, evecs = np.linalg.eigh(sigma)
    sigma_sqrt = evecs @ np.diag(np.sqrt(np.clip(evals, 0, None))) @ evecs.T

    is_etf = np.asarray(is_etf, dtype=bool).reshape(n,)

    def feasible_at_t(t_star: float, return_w: bool = False):
        w = cp.Variable(n)
        s = cp.Variable(nonneg=True)

        cons = [cp.sum(w) == 1, w >= 0]

        if np.any(is_etf):
            cons += [w[is_etf] >= 0.05, w[is_etf] <= 0.15]

        cons += [cp.norm(sigma_sqrt @ w, 2) <= s]
        cons += [mu @ w >= t_star * s]

        prob = cp.Problem(cp.Minimize(s), cons)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver=solver, verbose=verbose, warm_start=True)
        except Exception:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver="SCS", verbose=verbose, warm_start=True)

        if prob.status not in ("optimal", "optimal_inaccurate"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver="SCS", verbose=verbose, warm_start=True)

        feasible = prob.status in ("optimal", "optimal_inaccurate")

        if return_w:
            w_val = None
            if feasible and w.value is not None:
                w_val = np.asarray(w.value, dtype=np.float64).ravel()
                w_val[np.abs(w_val) < 1e-10] = 0.0
            return feasible, w_val
        else:
            return feasible

    # Ensure lower bound feasible
    ok_low, w_low = feasible_at_t(t_lo, return_w=True)
    if not ok_low or w_low is None:
        raise RuntimeError("Lower Sharpe bound t_lo is infeasible. Reduce t_lo.")

    # Expand upper bound until infeasible (or cap)
    while True:
        ok_hi = feasible_at_t(t_hi)
        if not ok_hi or t_hi >= 1e3:
            break
        t_hi *= 2

    best_t, best_w = t_lo, w_low
    it = 0

    while it < max_iters and (t_hi - t_lo) > tol:
        t_mid = 0.5 * (t_lo + t_hi)
        feas, w_mid = feasible_at_t(t_mid, return_w=True)

        if feas and w_mid is not None:
            best_t, best_w = t_mid, w_mid
            t_lo = t_mid
        else:
            t_hi = t_mid

        it += 1

    ret = float(mu @ best_w)
    vol = float(np.sqrt(max(best_w @ sigma @ best_w, 0.0)))
    sharpe = ret / vol if vol > 0 else 0.0

    return {
        "weights": best_w,
        "return": ret,
        "vol": vol,
        "sharpe": sharpe,
        "t_star": best_t,
        "iters": it,
    }