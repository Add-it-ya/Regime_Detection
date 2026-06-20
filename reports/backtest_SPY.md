# Walk-Forward Backtest — SPY

## Run configuration

| parameter | value |
| --- | --- |
| ticker | SPY |
| start | 2007-01-03 |
| end | 2026-06-18 |
| initial_train_days | 756 |
| rebalance_days | 21 |
| cost_bps | 5 |
| rf_annual | 0.0000 |

## Strategy vs benchmarks

| name | n_obs | start | end | cagr | ann_vol | sharpe | sortino | max_drawdown | calmar | hit_rate | turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| regime_overlay | 4896 | 2007-01-03 | 2026-06-18 | 0.0531 | 0.0802 | 0.6622 | 0.4781 | -0.1657 | 0.3203 | 0.3078 | 4.1700 |
| buy_and_hold | 4896 | 2007-01-03 | 2026-06-18 | 0.1096 | 0.1964 | 0.5578 | 0.5258 | -0.5519 | 0.1985 | 0.5513 | 0.0000 |
| naive_vol | 4896 | 2007-01-03 | 2026-06-18 | 0.1039 | 0.1327 | 0.7831 | 0.6700 | -0.4350 | 0.2389 | 0.4365 | 6.0233 |

## Regime-conditional forward returns

| regime | n | mean_fwd_ann | vol_fwd_ann | sharpe_fwd | hit_rate | mean_dwell_days |
| --- | --- | --- | --- | --- | --- | --- |
| bear | 1029.0000 | 0.1801 | 0.1846 | 0.9753 | 0.5617 | 27.0789 |
| bull | 1344.0000 | 0.1933 | 0.1329 | 1.4545 | 0.5640 | 40.7273 |
| high_vol | 1136.0000 | 0.1051 | 0.2963 | 0.3547 | 0.5387 | 43.7308 |
| sideways | 1386.0000 | 0.0286 | 0.1481 | 0.1933 | 0.5418 | 30.1304 |

## Sharpe improvement bootstrap (strat vs buy-and-hold)

Point estimate: **0.1043**, 95% CI [-0.3513, 0.5560], p-value (H0: diff ≤ 0) = 0.340.

> **Note:** The regime → weight map was chosen manually (in-sample design choice).
> Treat the p-value as indicative, not confirmatory.

> The deployed API model fits on the full history; this script is a separate evaluation path.