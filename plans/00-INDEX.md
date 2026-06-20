# Improvement Plans — Index & Operating Manual

**Audience:** Sonnet (associate implementer). **Author:** senior quant reviewer.
**Read this file fully before touching any plan.** It contains the rules that apply to all five.

These five plans take the project from "well-engineered ML toy" to "quant project with
evidence." The single most important theme across all of them is **no look-ahead bias** and
**honest, measurable claims**. If you remember nothing else: a signal computed from data up to
close of day `t` may only earn the return of day `t+1`, and VaR for day `t+1` may only use
returns up to day `t`.

---

## Execution order (do NOT reorder)

1. **`01-walkforward-backtest.md`** — `scripts/eval.py`. The centerpiece. Everything else leans on it.
2. **`02-var-coverage-backtest.md`** — `scripts/var_backtest.py`. Independent of 01; reuses `src/models/risk.py`.
3. **`05-real-ensemble-and-claims.md`** — API/service changes. Makes the "ensemble" claim true.
4. **`03-visibility-figures-readme.md`** — consumes outputs of 01 & 02 to make figures + README hero.
5. **`04-validation-limitations-docs.md`** — written last; references the results 01/02/05 produced.

Reason for this order: 03 (figures) needs the result numbers from 01/02; 04 (limitations doc)
should cite real outputs and the corrected claims from 05.

---

## Repository facts you must respect (verified, do not re-derive)

- **Package layout:** `src/` package. All imports are absolute: `from src.models.risk import ...`,
  `from src.features.engineering import ...`. New scripts live in `scripts/` and import the same way.
- **Config access:** `from src.utils.config import get as cfg` then `cfg("a.b.c", default)`.
  Config file is `configs/config.yaml`. Env overrides use `REGIME__section__key=value`.
- **Logging:** `from src.utils.logging import get_logger` → `log = get_logger(__name__)`; structlog
  kwargs style: `log.info("event_name", key=value)`. Do not use `print` in `src/`; in scripts a
  final human-readable summary table to stdout is fine and wanted.
- **Test runner:** `pytest` with `pythonpath=["."]` set in `pyproject.toml`. There are **36 passing
  tests today — you must not break any.** Fixtures `synthetic_prices` (3-regime: bull→bear→sideways,
  500 days each, seed 42) and `synthetic_returns` live in `tests/conftest.py`.
- **Lint/format gate (CI blocks on these):**
  - `ruff check src tests scripts`
  - `ruff format --check src tests scripts`
  - `pytest -q`
  Run all three before declaring a plan done. Use the project venv: `.venv/Scripts/python.exe -m pytest`,
  `.venv/Scripts/ruff.exe check ...` (mlflow/dvc are intentionally absent from `.venv` — don't import them
  outside `src/models/train.py`).

### Real signatures you will reuse (copy exactly — do not reinvent)

```python
# src/data/market.py
MarketDataLoader().fetch(ticker, start=None, end=None, interval="1d", use_cache=True) -> pd.DataFrame
#   columns: open, high, low, close, adj_close, volume ; index name "date" (DatetimeIndex)

# src/features/engineering.py
log_returns(prices: pd.Series) -> pd.Series                    # np.log(p/p.shift(1))
build_features(prices: pd.DataFrame, ticker: str, benchmark_prices=None) -> pd.DataFrame
select_model_features(df, for_model="hmm") -> pd.DataFrame     # hmm/gmm -> [ret_5d, vol_21d, mom_63d, drawdown]
zscore_normalize(df, window=None) -> pd.DataFrame              # ROLLING (causal), default window 252, dropna

# src/models/hmm_detector.py
HMMRegimeDetector(n_states=None, ...).fit(features: pd.DataFrame) -> self   # features must be z-scored
  .predict(features) -> DataFrame[state, label, prob_<label>...]            # hmmlearn Viterbi
  .predict_latest(features) -> {date, state, label, probabilities}
  ._state_to_label: dict[int,str]   # bull/bear/high_vol/sideways
  .get_metrics() -> {log_likelihood, aic, bic, ...}

# src/models/gmm_detector.py
GMMRegimeDetector().fit(features).predict(features) -> DataFrame[state, label, prob_<label>...]

# src/models/change_point.py
detect_pelt(series, model=None, min_size=None, penalty=None) -> ChangePointResult
  # ChangePointResult(change_points, change_point_dates, n_segments, segment_means, segment_vols)
BOCPDetector(hazard=None, ...).run_series(x: pd.Series) -> pd.Series  # name "cp_prob", index aligned
  .update(x: float) -> float                                          # p(change point now)

# src/models/risk.py  — VaR returned as POSITIVE loss numbers
historical_var(returns: pd.Series, confidence=None, horizon_days=None) -> RiskEstimate
parametric_var(returns, confidence=None, horizon_days=None, distribution="t"|"normal") -> RiskEstimate
#   RiskEstimate has .var, .cvar, .confidence, .horizon_days, .method, .n_observations, .regime
#   _validate_returns requires >= 30 non-NaN observations (raises ValueError otherwise)

# src/models/registry.py
get_registry().get(ticker) -> bundle dict
#   bundle keys: ticker, hmm, gmm, feature_columns, trained_at, regime_summary,
#                transition_matrix, metrics
```

---

## Global conventions for the new work

- **Output directory:** all generated artifacts go under `reports/` (create it).
  - Tables: `reports/*.md` and `reports/*.csv`.
  - Figures: `reports/figures/*.png`.
  - Reproducibility data: `reports/data/*.csv`.
  - Add `reports/` to git, but `.gitignore` large intermediates — see each plan. We DO commit the
    final PNGs and summary `.md`/`.csv` (recruiters won't run code).
- **Canonical regime color map (use everywhere — figures, Grafana, docs):**
  `bull="#2ca02c"` (green), `bear="#d62728"` (red), `high_vol="#ff7f0e"` (orange),
  `sideways="#7f7f7f"` (gray). Define once in `scripts/_viz.py` and import it.
- **Annualization constant:** `TRADING_DAYS = 252` (already in `engineering.py`).
- **Determinism:** set `random_state=42` everywhere it's available; never rely on wall-clock for
  test logic. Heavy backtests must NOT run in CI — only their small synthetic unit tests do.
- **Dependencies:** if you add a package (e.g. `matplotlib`), add it to BOTH `requirements.txt`
  (pinned `>=`) and the relevant extra in `pyproject.toml`. Prefer stdlib + numpy/pandas/scipy/
  matplotlib only. Do NOT add seaborn, plotly, statsmodels unless a plan explicitly says so.
- **Style:** type hints on every public function; module + function docstrings; `from __future__
  import annotations` at top; keep functions <~40 lines; pure functions where possible (a function
  that computes metrics should take arrays and return a dataclass/dict, no I/O inside).

## Definition of done (applies to every plan)

1. Code runs end-to-end on `SPY` (where network is available) and on `synthetic_prices` (offline tests).
2. `ruff check`, `ruff format --check`, and `pytest -q` all pass; existing 36 tests still green.
3. New unit tests exist and are offline (no network) and deterministic.
4. The plan's "Acceptance criteria" checklist is fully satisfied.
5. A one-paragraph "what I did / what the numbers were" note is appended to `reports/CHANGELOG.md`.
