from __future__ import annotations
"""
Provides numerical and index/mask helpers used by 
constrained optimisation routines.
"""
import numpy as np


def ensure_psd(sigma: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """
    Symmetrize covariance matrix and add a tiny ridge if needed
    so it is positive semi-definite.
    """
    sigma = np.asarray(sigma, dtype=float)
    sigma = 0.5 * (sigma + sigma.T)

    eigmin = np.linalg.eigvalsh(sigma).min()
    if eigmin <= 0:
        sigma = sigma + (ridge - eigmin) * np.eye(sigma.shape[0])

    return sigma


def get_etf_indices(
    tickers: list[str],
    etf_names: list[str],
) -> list[int]:
    """
    Return positions of ETF tickers inside the master ticker list.
    """
    return [list(tickers).index(t) for t in etf_names if t in tickers]


def build_etf_mask(
    tickers: list[str],
    etf_names: list[str],
) -> np.ndarray:
    """
    Boolean mask indicating whether each ticker is an ETF.
    """
    return np.array([t in etf_names for t in tickers], dtype=bool)