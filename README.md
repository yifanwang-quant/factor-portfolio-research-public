# Systematic Portfolio Construction Pipeline

## Context

This project was developed as part of my transition efforts from a quantitative fintech role into buy-side systematic investment research and portfolio construction.

The work is based on my CQF final project and has been refactored into a modular, production-style Python repository with:
- Clear pipeline structure  
- Reusable components  
- Reproducible outputs  

The goal is to demonstrate both quantitative reasoning and professional coding practices in an interview-facing project.

---

## Project Overview

This project builds a modular equity portfolio construction pipeline that combines:

- Cross-sectional stock scoring  
- Factor exposure analysis  
- Black–Litterman expected return modelling
- Shrinkage-based covariance estimation (Ledoit–Wolf)  
- Constrained portfolio optimisation  
- Portfolio backtesting and diagnostics  

The objective is to construct portfolios that balance:

- Return potential  
- Diversification  
- Factor alignment
- Market-implied priors plus custom views
- Practical implementation constraints  


---


## Pipeline Summary

The framework operates in two stages:

### 1. Security Selection

A composite ranking model combines:

- Historical risk-return characteristics  
- Correlation-based diversification  
- Factor exposure signals  

Top-ranked equities are selected from the universe.


### 2. Portfolio Construction

Selected securities are passed into a portfolio construction layer:

- Black–Litterman expected returns (market + model views)  
- Robust covariance estimation  
- Constrained optimisation (long-only, ETF bounds)  
- Backtesting with proper weight lagging  

Check methodology details on [`docs/methodology.md`](docs/methodology.md)

---

## Key Findings

### 1. Market exposure dominates returns in the sample

- The market factor exhibits a **clear and persistent upward trend**, significantly outperforming the other factors over the sample period as shown in the chart below.
- Relative to Momentum, Value, and Quality, this suggests that a large share of observed return variation is explained by **broad market exposure** rather than by strong standalone factor premia.
- This interpretation is consistent with the factor backtest summary where the Market portfolio shows the **highest annual return and Sharpe ratio**.

![Cumulative factor returns](assets/images/factor-cumulative-return.png)

---

### 2. Quality factor contributes to stability rather than return

- The quality factor consistently exhibits the **lowest volatility** across the factor set as shown in the chart below.
- Its return profile is not dominant, but it appears to contribute more through **stability and downside control** than through raw outperformance.
- This is consistent with the report’s factor summary, where Quality has the **lowest annualised volatility and shallowest drawdown**

![Rolling 5Y annualised volatility](assets/images/factor-rolling-5y-ann-vol.png)

---
### 3. Diversification reshapes stock selection

- High-quality large-cap stocks such as AAPL and GOOGL ranked only mid-pack once correlation was considered.(Evidenced by the final composite score ranking below)
- Securities with distinct return drivers (e.g. private equity, European industrials) ranked higher due to diversification benefits.
- Portfolio construction is therefore not about picking the “best” assets individually, but how assets interact within a portfolio.

![Final scoring rank](assets/images/scoring-rank.png)

---

### 4. Portfolio behaviour is highly sensitive to risk preferences

As shown in chart below, varying the risk-aversion parameter showed that the same model can produce very different portfolios depending on investor profile:
* Low risk aversion → concentrated, high-conviction positions
* Moderate risk aversion → balanced diversification across assets
* High risk aversion → defensive, ETF-heavy allocations

![Composition_vs_Lambda](assets/images/composition-vs-lambda.png)




---
## Repository Structure
```text
project-root/
│
├── data/
│ └── raw/ # Raw input datasets
│
├── assets/
│ └── images/ # Images used in text/md files
│
├── docs/ # Documents other than README.md and RUN_GUIDE.md 
│
├── notebooks/ # Original research notebook (CQF workflow)
│
├── scripts/ # CLI scripts (pipeline execution, data prep)
│
├── src/ # Core package (modular pipeline implementation)
│
├── tests/ # Test scaffolding / validation
│
├── .gitignore # Git ignore rules
│
├── pyproject.toml # Package configuration (editable install)
│
├── README.md # Introduction and overall guidance about this project 
│
└── RUN_GUIDE.md # Step-by-step guidance about how to download and run the research from your local machine
```
---
## Package Structure

- `src/data/` — data loading and preparation
- `src/scoring/`(* available on request) — stock scoring logic
- `src/bl/`(* available on request) — Black-Litterman model and related reporting / visualisation
- `src/portfolio/`(* available on request) — optimisation, backtest, diagnostics, and reporting
- `src/pipeline/` — end-to-end orchestration wrappers
- `src/factors/` — factor performance, regression, and visualisation
- `src/analytics/` — shared regression and sampling utilities
- `src/utils/` — general utilities and checks
- `src/metrics/` — reusable performance and correlation metric calculations used across scoring and factor modules

*\* Note: Selected implementation modules are not included in this public repository for IP protection. Recruiters and hiring teams may request full access via my email: gogoyf@gmail.com.*

---
## High-level execution flow

```mermaid
flowchart TD
    A["scripts/run_research_pipeline.py<br/>main()"] --> B["Load raw/processed data<br/>src.data.loaders"]
    B --> C["Prepare monthly/daily universe<br/>src.data.prep"]
    C --> D["Historical risk-return score<br/>src.scoring.historical.compute_risk_return_score"]
    C --> E["Correlation score<br/>src.scoring.correlation.compute_correlation_score"]
    C --> F["Factor regression data<br/>src.factors.regression.prepare_equity_factor_data"]
    F --> G["Rolling multi-factor regression<br/>run_factor_regression_combined"]
    F --> H["Rolling single-factor regression<br/>run_factor_regression_separate"]
    G --> I["Factor exposure score<br/>src.scoring.factor_exposure.compute_factor_exposure_score"]
    H --> I
    D --> J["Final composite score<br/>src.scoring.composite.compute_final_composite_score"]
    E --> J
    I --> J
    J --> K["Black-Litterman pipeline<br/>src.pipeline.run_bl.run_bl_pipeline"]
    C --> K
    K --> L["Backtest + diagnostics pipeline<br/>src.pipeline.run_backtest.run_backtest_pipeline"]
    C --> L
    L --> M["Save tables, charts, and run_summary.json"]
    K --> M
```
