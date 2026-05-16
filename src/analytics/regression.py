from __future__ import annotations
"""
Provides a generic rolling OLS implementation 
used by factor and portfolio diagnostics.
"""
import pandas as pd
import statsmodels.api as sm


def rolling_ols(
    y: pd.Series,
    X: pd.DataFrame,
    window: int,
    add_const: bool = True,
) -> pd.DataFrame:
    """
    Generic rolling OLS over a fixed window.

    Kept identical in behavior to the former implementation in
    src.portfolio.diagnostics so notebook outputs remain unchanged.
    """
    y = y.astype(float)
    X = X.astype(float)

    out = []
    idx = []

    for end in range(window, len(y) + 1):
        y_win = y.iloc[end - window:end]
        X_win = X.iloc[end - window:end]
        X_reg = sm.add_constant(X_win, has_constant="add") if add_const else X_win
        res = sm.OLS(y_win.values, X_reg.values).fit()

        row = {}
        if add_const:
            row["Alpha"] = res.params[0]
            betas = res.params[1:]
            row.update({f"Beta_{c}": b for c, b in zip(X_win.columns, betas)})
        else:
            row.update({f"Beta_{c}": b for c, b in zip(X_win.columns, res.params)})

        row["R2"] = res.rsquared
        row["Resid_STD"] = res.resid.std(ddof=X_reg.shape[1])

        out.append(row)
        idx.append(y_win.index[-1])

    return pd.DataFrame(out, index=idx)