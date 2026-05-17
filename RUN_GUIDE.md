# Run Guide

## Overview

This project supports two execution modes:

- **CLI pipeline** — modular, production-style workflow (recommended)  
- **Notebook workflow** — original CQF research implementation for transparency and validation  

The project is structured as a two-stage workflow:

1. Data preparation (build input datasets)  
2. Portfolio construction pipeline (analysis, optimisation, backtesting)  

---

## Quick Start

\* **IMPORTANT:** The full implementation is mainly provided to recruiters and hiring team for job application and interviewing purposes. Before going through the following procedure, please request the access of full implementation version via my email: gogoyf@gmail.com. 

The following steps simulate running the project on a fresh machine.

### 1. Clone the Repository

```bash
git clone https://github.com/yifanwang-quant/factor-portfolio-research.git

cd factor-portfolio-research
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
```

### 3. Activate Virtual Environment
#### macOS / Linux
```bash
source venv/bin/activate
```

#### Windows (PowerShell)
```bash
venv\Scripts\Activate.ps1
```
PS: If you see a permission error, run:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then activate again.

#### Windows (Command Prompt)
```bash
venv\Scripts\activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -e .
```

### 5. Build Input Data
```bash
python scripts/build_universe.py
```

### 6. Run the Pipeline

#### Option 1: Run through CLI (Recommended)
```bash
Examples: 

# Run the full research pipline with pre-set parameters, e.g. look-back period, rolling window size, universe size, optimisation constraint thresholds etc.
python scripts/run_research_pipeline.py

# Run the full research pipeline and construct portfolio using 25 top-ranked stocks
python scripts/run_research_pipeline.py --top-n 25

# Run the full research pipeline with each ETF holding constrained between 5% and 15% 
python scripts/run_research_pipeline.py --mv-etf-target 0.1 --mv-band 0.05
```
#### Output Location

`outputs/cli_run/`  
  
which includes:
* Portfolio weights
* Performance summaries
* Backtest time series
* Diagnostic tables

#### Option 2: Run through notebook

#### File Location
`notebooks/PC_Yifan Wang_Code.ipynb`

#### How to Run
1. Open the notebook in Jupyter
2. Run all cells sequentially

#### Purpose
* Step-by-step transparency of the methodology
* Access to intermediate calculations
* Validation of the modular pipeline

---
## Expanded library call map

```mermaid
flowchart LR
    subgraph Script["scripts/run_research_pipeline.py"]
        main["main()"]
        parser["build_parser()"]
        savecsv["save_csv()"]
        savehtml["save_plotly_html()"]
    end

    subgraph Data["src.data"]
        loadm["load_universe_monthly_10y()"]
        loadd["load_universe_daily_10y()"]
        loadfm["load_factors_monthly()"]
        loadfd["load_factors_daily()"]
        prepm["prepare_universe_monthly_10y()"]
        prepd["prepare_universe_daily_10y()"]
    end

    subgraph Scoring["src.scoring + src.metrics"]
        hist["compute_risk_return_score()"]
        corr["compute_correlation_score()"]
        corrmetrics["src.metrics.correlation helpers"]
        fexp["compute_factor_exposure_score()"]
        comp["compute_final_composite_score()"]
        perf["src.metrics.perf helpers"]
    end

    subgraph Factors["src.factors + src.analytics"]
        feq["prepare_equity_factor_data()"]
        fregc["run_factor_regression_combined()"]
        fregs["run_factor_regression_separate()"]
        sample["sample_to_quarterly()"]
    end

    subgraph BL["src.pipeline.run_bl + src.bl + src.portfolio.optimizers"]
        blpipe["run_bl_pipeline()"]
        mkt["prepare_bl_market_inputs()"]
        cov["BL covariance / priors helpers"]
        views["BL view matrix + omega helpers"]
        core["compute_bl_posterior() / BL weights"]
        opt["solve_bl_mean_variance() / max_sharpe_soc_bisection()"]
        blrep["build_bl_return_weight_table()"]
        blviz["build_bl_lambda_composition_charts()"]
    end

    subgraph Backtest["src.pipeline.run_backtest + src.portfolio"]
        btpipe["run_backtest_pipeline()"]
        btin["build_backtest_inputs()"]
        diag["run_portfolio_factor_diagnostics()"]
        rep["build_portfolio_reporting_pack()"]
        pfig["build_portfolio_factor_figures()"]
    end

    main --> parser
    main --> loadm --> prepm
    main --> loadfm --> prepm
    main --> loadd --> prepd
    main --> loadfd --> prepd
    main --> hist --> perf
    main --> corr --> corrmetrics
    main --> feq --> fregc --> sample
    main --> feq --> fregs --> sample
    fregc --> fexp
    fregs --> fexp
    hist --> comp
    corr --> comp
    fexp --> comp
    comp --> blpipe
    prepd --> blpipe
    prepm --> blpipe
    blpipe --> mkt
    blpipe --> cov
    blpipe --> views
    blpipe --> core
    blpipe --> opt
    blpipe --> blrep
    blpipe --> blviz
    blrep --> btpipe
    btpipe --> btin
    btpipe --> diag --> pfig
    btpipe --> rep
    blpipe --> savecsv
    btpipe --> savecsv
    blviz --> savehtml
    pfig --> savehtml
```

