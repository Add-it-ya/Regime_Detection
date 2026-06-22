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

## 2026-06-22 — Plan 03: figures + README hero

Added `scripts/_viz.py` (canonical regime/strategy color maps, house style, `shade_regimes`, `save`) and
`scripts/make_figures.py`, which reads the committed CSVs in `reports/data/` (no network, deterministic) and
renders `regime_timeline_SPY.png`, `equity_curve_SPY.png`, `drawdown_SPY.png`, and `var_breaches_SPY.png` to
`reports/figures/`. The transition-matrix heatmap is skipped (no `transition_SPY.csv` produced by plan 01 yet)
— `make_figures.py` warns and continues rather than crashing on any missing input. Replaced the README intro
with a hero block driven entirely by the real plan 01/02 numbers: the regime overlay cuts max drawdown from
−55.2% to −16.6% (Calmar 0.32 vs 0.20) but its Sharpe edge over buy-and-hold (0.66 vs 0.56) is *not*
statistically significant (bootstrap p=0.34) — and, contrary to the plan template's assumed narrative, none of
historical/parametric-normal/parametric-t VaR pass Kupiec+Christoffersen conditional coverage at 99% in this
sample, so the README states that finding rather than a fabricated "Student-t passes" claim. Tests: +3 offline
(`tests/test_viz.py` — color-map completeness, figure smoke test, missing-input skip path); full suite 57
passing, `ruff check`/`ruff format --check` clean.

## 2026-06-22 — Plan 04: validation & limitations documentation

Wrote `docs/VALIDATION.md` — the methodology + limitations document — and added a concise "Validation &
Limitations" section to `README.md` linking to it and to `reports/`. Documentation only; no code or test
changes. Every claim was verified against the source as committed: the rolling/causal features and
z-score (`src/features/engineering.py`), the walk-forward refit + 1-day execution lag + per-turnover cost
(`scripts/eval.py`), the strictly-prior rolling VaR window (`scripts/var_backtest.py`), the one deliberate
full-sample serving fit (`src/models/train.py` / `src/api/service.py`), and the semantic label-pinning in
`hmm_detector._label_regimes`. Every cited number traces to `reports/backtest_SPY.md` or
`reports/var_backtest_SPY.md`: overlay max-drawdown −16.6% vs −55.2% (Calmar 0.32 vs 0.20), Sharpe edge
0.66 vs 0.56 not significant (bootstrap p=0.34, naive vol baseline 0.78 beats both), and no VaR method
(historical/Gaussian/Student-t) passing conditional coverage at 99%. Disclosed honestly that no
dwell/hysteresis smoothing is implemented on the live regime. Also corrected one contradicting line in
`MANIFEST.md` ("regime accuracy" → "regime-conditional forward returns"). Grep confirms no residual
"quant funds"/over-stated claims in user-facing docs.
