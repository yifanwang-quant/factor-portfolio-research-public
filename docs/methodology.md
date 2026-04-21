# Methodology

## Objective

This project develops a systematic framework for equity selection and portfolio construction.

The objective is to move from a predefined investment universe to an implementable portfolio by combining:

- Cross-sectional stock scoring  
- Factor-based analysis  
- Black-Litterman expected return modelling  
- Constrained portfolio optimisation  
- Backtest diagnostics  

The focus is on bridging theoretical models with practical implementation.

---

## Investment Universe and Data

The starting universe includes both equities and ETFs:

- Equities are ranked and filtered through the scoring framework  
- ETFs are retained to provide diversified market exposure  

### Data inputs

- Historical price data (daily and monthly)  
- Factor datasets (market, value, momentum, quality)  
- ETF holdings and mapping data  
- Processed universe datasets  

Data is transformed into consistent daily and monthly panels for downstream analysis.

---

## Security Selection Framework

Stock selection is based on a composite scoring system combining three components:

### 1. Historical risk-return score

Evaluates securities based on past performance characteristics, such as:

- Return  
- Volatility  
- Risk-adjusted metrics  

---

### 2. Correlation-based score

Measures diversification contribution using pairwise correlations:

- Securities with lower correlation to the universe are preferred  
- Encourages diversification within the selected subset  

---

### 3. Factor exposure score

Uses factor regression outputs to evaluate exposure to:

- Market  
- Value  
- Momentum  
- Quality  

Scores are standardised and combined with decay weighting to emphasise recent behaviour.

---

### Final composite score

The three components are combined into a final ranking:

- Historical performance  
- Factor exposure  
- Correlation / diversification  

Top-ranked securities are selected for portfolio construction.

---

## Factor exposure analysis

Factor exposures are estimated using rolling regressions:

- Multi-factor and single-factor models are applied  
- Rolling windows capture time-varying behaviour  
- Results are aggregated at quarterly frequency  

This allows comparison of:

- Factor sensitivities (betas)  
- Residual returns (alphas)  
- Stability of exposures over time  

Factor information is used as an input into the scoring process rather than as a standalone signal.

---

## Black-Litterman and optimisation

### Black-Litterman framework

Expected returns are constructed by combining:

- **Market-implied equilibrium returns**  
- **Model-driven views derived from scoring outputs**  
- **External custom views from JP Morgan’s 2025 Long-Term Capital Market Assumptions (LTCMA)**

This produces a more stable return estimate compared to using historical averages alone.

---

### Covariance estimation

Covariance matrices are estimated using shrinkage techniques to improve robustness and reduce estimation noise.

---

### Portfolio optimisation

Portfolios are constructed using constrained optimisation:

- Long-only constraints  
- Minimum and maximum weight bounds  
- ETF allocation targets  

Both mean-variance and max-Sharpe frameworks are explored.

---

## Backtest and diagnostics

Portfolio performance is evaluated through:

- Return series construction based on portfolio weights  
- Cumulative return analysis  
- Factor diagnostics via regression  

Diagnostics include:

- Alpha and beta estimation  
- Joint and univariate factor analysis  
- Performance attribution between stock selection and factor exposure  

This helps distinguish:

- True alpha  
- Factor-driven returns  

---

## Limitations and possible extensions

### Limitations

- **Historical dependence** – Results rely on past data and may not generalise across regimes  
- **Factor instability** – Factor performance is cyclical and not explicitly modelled  
- **Simplified views** – Black-Litterman inputs are relatively basic and not deeply researched  
- **Constraint dominance** – Portfolio outcomes can be driven more by constraints than return signals  
- **Complexity vs interpretability** – Multi-step pipeline reduces transparency  

### Possible extensions

- Introduce regime-aware factor modelling  
- Allow more flexible and dynamic constraints  
- Incorporate richer and more systematic BL views  
- Add scenario analysis and stress testing  
- Include transaction cost and execution modelling  
---

## Notes

This document provides a high-level summary of the methodology.  
It is adapted from the original CQF project and simplified for GitHub presentation.