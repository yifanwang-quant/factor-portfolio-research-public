# src/portfolio/__init__.py

from .constraints import (
    ensure_psd,
    get_etf_indices,
    build_etf_mask,
)

from .optimizers import (
    solve_bl_mean_variance,
    max_sharpe_soc_bisection,
)

from .backtest import (
    filter_weighted_tickers,
    build_return_panel,
    build_fixed_weight_schedule,
    expand_daily_weights,
    portfolio_returns_from_weights,
    build_backtest_inputs,
)

from .diagnostics import (
    prepare_portfolio_factor_data,
    compute_joint_factor_regression,
    compute_univariate_factor_regressions,
    run_portfolio_factor_diagnostics,
)

from .visualization import (
    plot_alpha,
    plot_betas,
    build_portfolio_factor_figures,
)

__all__ = [
    "ensure_psd",
    "get_etf_indices",
    "build_etf_mask",
    "solve_bl_mean_variance",
    "max_sharpe_soc_bisection",
    "filter_weighted_tickers",
    "build_return_panel",
    "build_fixed_weight_schedule",
    "expand_daily_weights",
    "portfolio_returns_from_weights",
    "build_backtest_inputs",
    "prepare_portfolio_factor_data",
    "compute_joint_factor_regression",
    "compute_univariate_factor_regressions",
    "run_portfolio_factor_diagnostics",
    "plot_alpha",
    "plot_betas",
    "build_portfolio_factor_figures",
]