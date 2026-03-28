from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def prepare_return_matrix(
    df_candidate_monthly_returns: pd.DataFrame,
    tickers: list[str] | None = None,
    return_col: str = "Excess_return",
) -> pd.DataFrame:
    """
    Build monthly wide return matrix for BL inputs.

    Parameters
    ----------
    df_candidate_monthly_returns : pd.DataFrame
        Must contain Ticker, Date, and return_col.
    tickers : list[str] | None
        Optional explicit ticker order.
    return_col : str
        Return column to pivot.

    Returns
    -------
    pd.DataFrame
        Wide monthly excess return matrix, index=Date, columns=tickers.
    """
    required = {"Ticker", "Date", return_col}
    missing = required.difference(df_candidate_monthly_returns.columns)
    if missing:
        raise ValueError(f"prepare_return_matrix missing columns: {sorted(missing)}")

    df = df_candidate_monthly_returns.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    wide = (
        df.pivot(index="Date", columns="Ticker", values=return_col)
        .sort_index()
        .sort_index(axis=1)
    )

    if tickers is not None:
        keep = [t for t in tickers if t in wide.columns]
        wide = wide.reindex(columns=keep)

    return wide


def compute_market_weights(
    df_candidates_mv: pd.DataFrame,
    ticker_col: str = "Ticker",
    mv_col: str = "MV(USD)",
) -> pd.Series:
    """
    Convert candidate market values into normalized market-cap weights.
    """
    required = {ticker_col, mv_col}
    missing = required.difference(df_candidates_mv.columns)
    if missing:
        raise ValueError(f"compute_market_weights missing columns: {sorted(missing)}")

    df = df_candidates_mv[[ticker_col, mv_col]].copy()
    df = df.dropna(subset=[ticker_col, mv_col])
    df = df.groupby(ticker_col, as_index=False)[mv_col].sum()

    total_mv = df[mv_col].sum()
    if total_mv <= 0:
        raise ValueError("Total market value must be positive.")

    w = df.set_index(ticker_col)[mv_col] / total_mv
    w.name = "MarketWeight"
    return w


def compute_ledoit_wolf_covariance(returns_wide: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate covariance matrix using Ledoit-Wolf shrinkage.
    """
    df = returns_wide.copy().dropna(how="any")
    if df.empty:
        raise ValueError("No complete rows available for covariance estimation.")

    lw = LedoitWolf()
    lw.fit(df.values)

    cov = pd.DataFrame(
        lw.covariance_,
        index=df.columns,
        columns=df.columns,
    )
    return cov


def compute_market_volatility(
    cov: pd.DataFrame,
    market_weights: pd.Series,
) -> float:
    """
    Portfolio volatility of market-cap weighted portfolio.
    """
    tickers = [t for t in market_weights.index if t in cov.index]
    w = market_weights.reindex(tickers).values
    s = cov.loc[tickers, tickers].values
    return float(np.sqrt(w @ s @ w))


def implied_risk_aversion(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    market_sharpe: float = 0.5,
) -> float:
    """
    Calibrate risk aversion using:
        lambda = S_mkt / sigma_mkt
    """
    sigma_mkt = compute_market_volatility(cov, market_weights)
    if sigma_mkt <= 0:
        raise ValueError("Market volatility must be positive.")
    return float(market_sharpe / sigma_mkt)


def market_implied_prior(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    risk_aversion: float,
) -> pd.Series:
    """
    Compute implied equilibrium excess return:
        pi = lambda * Sigma * w_mkt
    """
    tickers = [t for t in market_weights.index if t in cov.index]
    s = cov.loc[tickers, tickers]
    w = market_weights.reindex(tickers)

    pi = risk_aversion * (s @ w)
    pi.name = "PriorReturn"
    return pi


def build_absolute_views(
    tickers: list[str],
    view_returns: dict[str, float],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build BL absolute views.

    Example
    -------
    view_returns = {
        "AAPL": 0.1219,
        "IWDA.L": 0.0820,
        "IAU": 0.0610,
        "HGCAP": 0.1340,
    }

    Returns
    -------
    P : pd.DataFrame
        Pick matrix with rows as views and columns as tickers.
    q : pd.Series
        View return vector.
    """
    rows = []
    q_vals = []
    row_names = []

    ticker_set = set(tickers)
    for ticker, ret in view_returns.items():
        if ticker not in ticker_set:
            continue
        row = np.zeros(len(tickers))
        row[tickers.index(ticker)] = 1.0
        rows.append(row)
        q_vals.append(ret)
        row_names.append(ticker)

    if not rows:
        raise ValueError("No valid view tickers matched the ticker universe.")

    P = pd.DataFrame(rows, index=row_names, columns=tickers)
    q = pd.Series(q_vals, index=row_names, name="ViewReturn")
    return P, q


def default_omega(
    cov: pd.DataFrame,
    P: pd.DataFrame,
    tau: float,
) -> pd.DataFrame:
    """
    Default BL view uncertainty:
        Omega = diag( tau * P * Sigma * P^T )
    """
    s = cov.loc[P.columns, P.columns].values
    p = P.values
    omega_diag = np.diag(tau * p @ s @ p.T)
    return pd.DataFrame(np.diag(omega_diag), index=P.index, columns=P.index)


def black_litterman_posterior(
    cov: pd.DataFrame,
    prior: pd.Series,
    P: pd.DataFrame,
    q: pd.Series,
    tau: float = 0.05,
    omega: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | pd.Series]:
    """
    Compute BL posterior mean and covariance.

    Returns
    -------
    dict with:
    - posterior_mean
    - posterior_cov
    - prior
    - omega
    """
    tickers = list(prior.index)
    s = cov.loc[tickers, tickers]
    p = P.loc[:, tickers]
    qv = q.loc[p.index]

    if omega is None:
        omega = default_omega(s, p, tau)

    tau_s = tau * s.values
    tau_s_inv = np.linalg.inv(tau_s)
    omega_inv = np.linalg.inv(omega.values)

    middle = tau_s_inv + p.values.T @ omega_inv @ p.values
    middle_inv = np.linalg.inv(middle)

    posterior_mean = middle_inv @ (
        tau_s_inv @ prior.values + p.values.T @ omega_inv @ qv.values
    )

    posterior_cov = s.values + middle_inv

    posterior_mean = pd.Series(posterior_mean, index=tickers, name="PosteriorReturn")
    posterior_cov = pd.DataFrame(posterior_cov, index=tickers, columns=tickers)

    return {
        "posterior_mean": posterior_mean,
        "posterior_cov": posterior_cov,
        "prior": prior,
        "omega": omega,
    }


def unconstrained_bl_weights(
    posterior_mean: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float,
    normalize: bool = True,
) -> pd.Series:
    """
    Unconstrained BL mean-variance weight:
        w = (1/lambda) * Sigma^{-1} * mu
    """
    tickers = list(posterior_mean.index)
    s = cov.loc[tickers, tickers].values
    mu = posterior_mean.values

    w = np.linalg.solve(risk_aversion * s, mu)
    w = pd.Series(w, index=tickers, name="UnconstrainedWeight")

    if normalize:
        denom = w.sum()
        if abs(denom) > 1e-12:
            w = w / denom

    return w