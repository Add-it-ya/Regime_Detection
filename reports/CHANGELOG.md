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

## 2026-06-20 — Plan 02: VaR coverage backtest (SPY)
Rolling out-of-sample VaR (historical, parametric-normal, parametric-t), Kupiec POF + Christoffersen independence + conditional coverage tests. parametric_t at 99% conditional coverage: fail.

## 2026-06-21 — Plan 05: real ensemble (GMM cross-check + BOCPD alert) & claim corrections

Made the advertised "multi-model ensemble" true in the serving path instead of README-only. `GMMRegimeDetector`
gained `predict_latest` (mirrors the HMM dict shape), and `RegimeService.classify_current` now runs the GMM on
the *same* z-scored feature matrix as the HMM to emit `secondary_regime`/`agreement`/`agreement_score` (GMM
posterior on the HMM-chosen label), plus an online BOCPD change-point alert over the recent log-return window
(`change_point_probability`, `regime_change_alert`). HMM stays the primary classifier — GMM/BOCPD only corroborate.
Added a `change_points()` service method and `GET /regime/{ticker}/changepoints` returning per-date BOCPD
probabilities and flagged dates, two Prometheus gauges (`regime_hmm_gmm_agreement`,
`regime_change_point_probability`), and an `ensemble:` config block (bocpd_window=500, alert_threshold=0.3). All
new `RegimeResponse` fields are optional/defaulted (backward compatible). Corrected overstated README/MANIFEST
claims (removed the "used by quant funds" line; described the real per-model roles). No look-ahead: z-score is
rolling/causal and BOCPD is online. Tests: +3 (GMM `predict_latest`, changepoints happy-path + 404, extended
regime happy-path); full suite 54 passing, `ruff check`/`ruff format --check` clean.
