from __future__ import annotations

import colorsys

import cvxpy as cp
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.express.colors import qualitative as q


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


DEFAULT_KEY_COLORS = {
    "VUSA.L": "#1f77b4",  # blue
    "IWDA.L": "#2ca02c",  # green
    "IAU": "#9467bd",     # purple
    "HGT.L": "#d62728",   # red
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


def _hsl_hex(h: float, s: float = 0.66, l: float = 0.52) -> str:
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def _golden_ratio_palette(k: int, s: float = 0.66, l: float = 0.52) -> list[str]:
    phi = 0.6180339887498949
    h0 = 0.11
    return [_hsl_hex((h0 + i * phi) % 1.0, s=s, l=l) for i in range(k)]


def build_color_map(
    labels: list[str],
    key_colors: dict[str, str] | None = None,
) -> dict[str, str]:
    """
    Return {label: color} with no duplicates and good visual separation.
    """
    bank = (
        q.Alphabet + q.Dark24 + q.Light24 + q.Set3 + q.Vivid + q.Bold
        + q.Safe + q.Prism + q.D3 + q.T10 + q.G10
    )

    seen = set()
    bank = [c for c in bank if not (c in seen or seen.add(c))]

    n = len(labels)
    if len(bank) < n:
        bank += _golden_ratio_palette(n - len(bank))

    cmap = {lbl: bank[i] for i, lbl in enumerate(labels)}

    if key_colors:
        for k, v in key_colors.items():
            if k in cmap:
                cmap[k] = v

    used = set()
    for lbl in labels:
        c = cmap[lbl]
        if c in used:
            for h in np.linspace(0, 1, 721):
                cand = _hsl_hex(h)
                if cand not in used:
                    c = cand
                    break
            cmap[lbl] = c
        used.add(c)

    return cmap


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


def color_square(hex_color: str) -> str:
    return (
        f"<span style='display:inline-block;width:10px;height:10px;"
        f"background-color:{hex_color};margin-right:6px;"
        f"border:1px solid rgba(0,0,0,0.25)'></span>"
    )


def make_sorted_tooltips_generic(
    xvals,
    w_matrix,
    labels,
    color_map,
    x_label,
    x_format: str = "{:.3f}",
) -> list[str]:
    tips = []
    for k, x in enumerate(xvals):
        wk = w_matrix[k]
        order = np.argsort(-wk)
        lines = [f"<b>{x_label}:</b> {x_format.format(x)}"]
        for i in order:
            c = color_map[labels[i]]
            lines.append(f"{color_square(c)}<b>{labels[i]}</b>: {wk[i]:.2%}")
        tips.append("<br>".join(lines))
    return tips


def add_composition_chart(
    fig,
    x,
    w_matrix,
    labels,
    stackgroup,
    title,
    color_map,
    x_title,
    x_tickformat=".3f",
    x_type=None,
    tooltip_label="X",
    tooltip_fmt="{:.3f}",
):
    for i, name in enumerate(labels):
        c = color_map[name]
        fig.add_scatter(
            x=x,
            y=w_matrix[:, i],
            mode="lines",
            stackgroup=stackgroup,
            name=name,
            line=dict(width=0.7, color=c),
            fillcolor=c,
            hoverinfo="skip",
        )

    tooltips = make_sorted_tooltips_generic(
        xvals=x,
        w_matrix=w_matrix,
        labels=labels,
        color_map=color_map,
        x_label=tooltip_label,
        x_format=tooltip_fmt,
    )

    fig.add_scatter(
        x=x,
        y=np.zeros_like(x),
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="text",
        hovertext=tooltips,
    )

    fig.update_layout(
        title=dict(
            text=title,
            y=0.97,
            x=0.5,
            xanchor="center",
            yanchor="top",
            pad=dict(t=8, b=8),
        ),
        hovermode="x unified",
        margin=dict(l=70, r=50, t=80, b=90),
        legend=dict(
            orientation="h",
            y=-0.25,
            x=0.5,
            xanchor="center",
            yanchor="top",
        ),
    )

    fig.update_xaxes(
        title=x_title,
        nticks=12,
        tickformat=x_tickformat,
        automargin=True,
        type=x_type,
    )
    fig.update_yaxes(title="composition", range=[0, 1], automargin=True)


def add_vertical_guides(fig, x_positions, labels=None):
    for i, x0 in enumerate(x_positions):
        fig.add_vline(
            x=x0,
            line_width=1,
            line_dash="dash",
            line_color="rgba(0,0,0,0.55)",
        )
        if labels and i < len(labels):
            fig.add_annotation(
                x=x0,
                y=1.02,
                xref="x",
                yref="paper",
                text=labels[i],
                showarrow=False,
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.7)",
                bordercolor="rgba(0,0,0,0.25)",
                borderwidth=0.5,
                font=dict(size=10),
            )


def vol_from_weights(w_matrix, sigma):
    sigma = np.asarray(sigma, dtype=float)
    w_matrix = np.asarray(w_matrix, dtype=float)
    return np.sqrt(np.maximum(np.einsum("ki,ij,kj->k", w_matrix, sigma, w_matrix), 0.0))


def build_bl_lambda_composition_charts(
    tickers_alphabet,
    etf_names,
    pi,
    sigma,
    mu_bl,
    sigma_bl,
    lambdas=None,
    key_colors: dict[str, str] | None = None,
    solver: str = "ECOS",
    verbose: bool = False,
):
    """
    Build the two Cell 19 figures:
    1. posterior composition vs volatility
    2. posterior composition vs risk aversion lambda
    """
    tickers_alphabet = list(tickers_alphabet)
    n = len(tickers_alphabet)

    etf_mask = np.array(
        [t in set(etf_names) for t in tickers_alphabet],
        dtype=bool,
    ).reshape(n,)

    mu_prior = np.asarray(pi, dtype=float).ravel()
    sigma_prior = np.asarray(sigma, dtype=float)
    mu_post = np.asarray(mu_bl, dtype=float).ravel()
    sigma_post = np.asarray(sigma_bl, dtype=float)

    color_map = build_color_map(
        tickers_alphabet,
        key_colors=key_colors or DEFAULT_KEY_COLORS,
    )
    assert len(set(color_map.values())) == len(color_map), "Duplicate legend colours found"

    if lambdas is None:
        lambdas = np.logspace(-2, 1, 60)

    vol_bl, ret_bl, wts_bl, lambdas_bl, w_bl_lambda = frontier_from_lambda_cvxpy(
        mu=mu_post,
        sigma=sigma_prior,
        lambdas=lambdas,
        etf_mask=etf_mask,
        solver=solver,
        verbose=verbose,
    )
    w_bl = np.vstack(wts_bl)

    fig_bl_comp = go.Figure()
    add_composition_chart(
        fig=fig_bl_comp,
        x=vol_bl,
        w_matrix=w_bl,
        labels=tickers_alphabet,
        stackgroup="bl",
        title="POSTERIOR MODEL (BL views) — Composition vs Volatility",
        color_map=color_map,
        x_title="volatility",
        x_tickformat=".3f",
        x_type=None,
        tooltip_label="Volatility",
        tooltip_fmt="{:.3f}",
    )

    vol_per_lambda = vol_from_weights(w_bl_lambda, sigma_post)
    idx1 = int(np.argmin(np.abs(lambdas_bl - 1.0)))
    idx5 = int(np.argmin(np.abs(lambdas_bl - 5.0)))
    vol_lines = [float(vol_per_lambda[idx1]), float(vol_per_lambda[idx5])]
    add_vertical_guides(fig_bl_comp, vol_lines, labels=["λ≈1", "λ≈5"])

    xv_min, xv_max = float(vol_bl.min()), float(vol_bl.max())
    pad = 0.02 * (xv_max - xv_min) if xv_max > xv_min else 0.01
    fig_bl_comp.update_xaxes(range=[xv_min - pad, xv_max + pad])

    fig_bl_comp_lambda = go.Figure()
    add_composition_chart(
        fig=fig_bl_comp_lambda,
        x=lambdas_bl,
        w_matrix=w_bl_lambda,
        labels=tickers_alphabet,
        stackgroup="blλ",
        title="POSTERIOR MODEL (BL views) — Composition vs Risk Aversion λ",
        color_map=color_map,
        x_title="risk aversion λ (log scale)",
        x_tickformat=".3g",
        x_type="log",
        tooltip_label="λ",
        tooltip_fmt="{:.3g}",
    )

    xmin, xmax = float(lambdas_bl.min()), float(lambdas_bl.max())
    fig_bl_comp_lambda.update_xaxes(
        type="log",
        range=[np.log10(xmin), np.log10(xmax)],
        tickformat=".1f",
        tickvals=[0.01, 0.1, 1, 2, 5, 10],
    )
    add_vertical_guides(
        fig_bl_comp_lambda,
        [1.0, 5.0],
        labels=["Kelly→Market", "Market→Trustee"],
    )

    return {
        "fig_bl_comp": fig_bl_comp,
        "fig_bl_comp_lambda": fig_bl_comp_lambda,
        "color_map": color_map,
        "vol_bl": vol_bl,
        "ret_bl": ret_bl,
        "w_bl": w_bl,
        "lambdas_bl": lambdas_bl,
        "w_bl_lambda": w_bl_lambda,
        "mu_prior": mu_prior,
        "sigma_prior": sigma_prior,
        "mu_post": mu_post,
        "sigma_post": sigma_post,
    }