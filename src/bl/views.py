from __future__ import annotations
"""
Converts human-readable Black-Litterman views into the 
mathematical pick matrix, view vector, confidence array, 
and uncertainty matrix.
"""
import numpy as np


def build_view_row(v: dict, ticker_list: list[str]) -> np.ndarray:
    """
    Build one row of the BL pick matrix P.
    Supports:
    - absolute view on one asset
    - absolute view on weighted basket
    - relative view on weighted basket
    """
    p = np.zeros(len(ticker_list))

    if v["type"] == "absolute":
        if "asset" in v:
            idx = ticker_list.index(v["asset"])
            p[idx] = 1.0
        elif "weights" in v:
            for t, w in v["weights"].items():
                idx = ticker_list.index(t)
                p[idx] = w
        else:
            raise ValueError("Absolute view needs 'asset' or 'weights'.")

    elif v["type"] == "relative":
        if "weights" not in v:
            raise ValueError("Relative view needs 'weights'.")
        for t, w in v["weights"].items():
            idx = ticker_list.index(t)
            p[idx] = w
        if not np.isclose(p.sum(), 0.0):
            raise ValueError("Relative view weights should sum to 0.")

    else:
        raise ValueError("view['type'] must be 'absolute' or 'relative'.")

    return p


def build_pick_matrix_q_confidences(
    views: list[dict],
    ticker_list: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build P, q, confidence arrays from the list-of-dicts view format.
    """
    if not views:
        return (
            np.zeros((0, len(ticker_list))),
            np.zeros(0),
            np.zeros(0),
        )

    P = np.vstack([build_view_row(v, ticker_list) for v in views])
    q = np.array([v["q"] for v in views], dtype=float)
    conf = np.array([v.get("confidence", 0.5) for v in views], dtype=float)

    return P, q, conf


def build_omega(
    P: np.ndarray,
    sigma: np.ndarray,
    tau: float,
    confidences: np.ndarray,
) -> np.ndarray:
    """
    Omega = diag( diag(P Σ Pᵀ) * tau / confidence )
    """
    if P.shape[0] == 0:
        return np.zeros((0, 0))

    psigmapt = P @ sigma @ P.T
    base_var = np.diag(psigmapt) * tau
    base_var = np.maximum(base_var, 1e-12)

    conf_safe = np.clip(confidences, 1e-3, 1.0)

    return np.diag(base_var / conf_safe)