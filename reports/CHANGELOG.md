# Reports Changelog

## 2026-06-20 — Plan 01: walk-forward backtest infrastructure

Implemented `scripts/eval.py` (expanding-window walk-forward HMM backtest) and `scripts/_metrics.py`
(pure performance metric functions). The script runs monthly refits on an expanding window, applies a
1-day execution lag (`weight.shift(1)`) to prevent look-ahead, and charges 5 bps per unit of turnover.
Three strategies are evaluated: the regime overlay (bull=1.0, sideways=0.5, bear=0.0, high_vol=0.0),
buy-and-hold, and a naive 2-line vol rule (risk-off when 21d vol exceeds its rolling 80th percentile).
Significance is quantified with a circular block bootstrap of the Sharpe difference (1000 samples,
21-day blocks). All 43 unit tests pass (7 new offline tests cover execution lag, zero-cost constant
weights, metric signs, perfect-foresight P&L engine, bootstrap CI validity, and full synthetic run).
Numbers on SPY data (2007–present) will be appended here when `python -m scripts.eval --ticker SPY`
is run with network access.

## 2026-06-20 — Plan 01: walk-forward backtest (SPY)
Expanding-window HMM backtest, monthly refit, 5bps cost. Overlay Sharpe=0.6622, Calmar=0.3203 vs BH Sharpe=0.5578. Bootstrap Δ=0.1043 [-0.3513, 0.5560] p=0.340.
