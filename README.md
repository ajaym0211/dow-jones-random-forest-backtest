# Random Forest vs Linear Factor Model on Dow Jones 30 Stocks

**Tools:** Python (scikit-learn, NumPy, pandas)
**Context:** MSc Financial Analytics, Queen's University Belfast — AI & Trading

## What I did
- Built a walk-forward backtest (83 monthly out-of-sample periods, 2017-2023) on 25 Dow Jones stocks comparing a Random Forest to a Ridge factor model in a long-short portfolio.
- Applied Marchenko-Pastur denoising to the correlation matrix and hierarchical clustering, separating 6 defensive stocks from 19 cyclical ones.

## Key findings
- Random Forest beat Ridge on Sharpe ratio, maximum drawdown and hit rate.
- Probabilistic and Deflated Sharpe Ratios showed neither model had a statistically reliable edge, consistent with efficient markets.
