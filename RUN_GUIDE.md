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
