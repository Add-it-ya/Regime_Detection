# Plan 01 — Walk-Forward Backtest & Economic Value (`scripts/eval.py`)

> **Why this is #1.** An unsupervised regime model with zero out-of-sample evaluation is a
> hypothesis, not a result. This script is the difference between "I built an HMM" and "I built an
> HMM and proved a regime-aware overlay improved risk-adjusted return out-of-sample, net of costs,
> with a bootstrapped confidence interval." A quant interviewer will spend most of their time here.
> Build it so it survives an adversarial "show me you didn't peek at the future" interrogation.

---

## 0. The three things that must be correct (read first, twice)

1. **Walk-forward fitting.** The HMM that decides the regime on date `t` may be fit **only on data
   through `t`**. Never fit once on the full sample and read off historical states — that is the
   #1 way this becomes garbage. We refit on an **expanding window**.
2. **Execution lag.** Regime label on date `t` is computed from the close of `t`. The position it
   implies earns the return of **`t+1`**. Implement as `weight.shift(1) * asset_return`. If you ever
   see the strategy Sharpe come out implausibly high (>2 on SPY), you have look-ahead — stop and find it.
3. **Costs & turnover.** Charge transaction cost on every change in weight. A free-to-trade strategy
   that flips daily looks great and is fiction.

If these three are right, the rest is bookkeeping.

---

## 1. Objective

Create `scripts/eval.py`, runnable as `python -m scripts.eval --ticker SPY`, that:
- Runs an expanding-window walk-forward regime classification over a long history (default
  2007-01-01 → today, so it spans the 2008 GFC, 2020 COVID crash, 2022 bear).
- Converts regimes into a daily target equity weight (the "regime overlay" strategy).
- Compares the overlay against **two** benchmarks: buy-and-hold, and a naive vol-threshold rule
  (the "2-line rule" an interviewer will invoke).
- Computes a full performance table (Sharpe, Sortino, CAGR, vol, max drawdown, Calmar, turnover,
  hit rate) and **regime-conditional forward-return stats** (the economic proof the regimes mean
  something).
- Quantifies significance with a **block bootstrap** of the Sharpe difference.
- Writes machine-readable + human-readable outputs to `reports/`.

---

## 2. Files

- **Create** `scripts/eval.py` (main logic + CLI).
- **Create** `scripts/_metrics.py` (pure performance-metric functions; imported by 01 and reusable by 03).
- **Create** `tests/test_eval.py` (offline, synthetic).
- **Modify** `configs/config.yaml` — add a `backtest:` block (see §6).
- **Modify** `requirements.txt` + `pyproject.toml` — add `matplotlib` (figures live in plan 03 but the
  metrics module is shared; keep matplotlib import inside plan 03's `_viz.py`, NOT in `_metrics.py`).

Do **not** put plotting in this plan. Plan 01 produces numbers + CSVs; plan 03 draws them.

---

## 3. Algorithm (precise)

### 3.1 Data prep (causal — compute once)

```
prices = MarketDataLoader().fetch(ticker, start=cfg buffer before backtest start, end=today)
px     = prices["adj_close" if present else "close"].astype(float)
asset_logret = log_returns(px)                      # daily log returns, index = dates
features  = build_features(prices, ticker, benchmark_prices=<SPY close if ticker != SPY else None>)
model_feats = select_model_features(features, "hmm")          # ret_5d, vol_21d, mom_63d, drawdown
normed    = zscore_normalize(model_feats)            # ROLLING z-score => already causal; dropna
```

**Key efficiency + correctness fact:** `zscore_normalize` is a *rolling* (causal) transform, so the
normalized value at date `t` depends only on data ≤ `t`. Therefore you may compute `normed` **once**
on the full history and slice `normed.loc[:t]` for each refit — this introduces **no** look-ahead.
Do NOT recompute features per step; do refit the HMM per step.

### 3.2 Expanding-window walk-forward loop

Parameters (all from `cfg("backtest.*")`, see §6):
- `initial_train_days = 756` (~3y) — burn-in before the first prediction.
- `rebalance_days = 21` (~1 month) — refit + re-decide cadence. **Refit monthly, not daily** (cost +
  turnover control). Hold the target weight constant between rebalances.
- `min_train_days = 504` (config `data.min_training_days`) — never fit on less.

Loop over the trading dates of `normed` starting at index `initial_train_days`, stepping by 1 day but
only **refitting** every `rebalance_days`:

```
weights = Series(index=normed.index, dtype=float)   # target weight per date (decided at close of date)
last_weight = 0.0
hmm = None
for i, date_t in enumerate(normed.index):
    if i < initial_train_days:
        continue
    if (i - initial_train_days) % rebalance_days == 0:
        train = normed.iloc[: i + 1]                 # data THROUGH date_t (inclusive) — causal
        try:
            hmm = HMMRegimeDetector(random_state=42).fit(train)
        except Exception:                            # non-convergence / singular cov
            log.warning("hmm_refit_failed", date=str(date_t)); # keep previous hmm
        if hmm is not None:
            latest = hmm.predict_latest(train)       # uses only data <= date_t
            regime = latest["label"]
            last_weight = REGIME_WEIGHTS[regime]
    weights.loc[date_t] = last_weight
```

Notes:
- `predict_latest(train)` decodes the Viterbi path on `train` and takes the last state → this is the
  filtered regime at `date_t` using only `x_{1:t}`. Correct.
- **Label stability across refits is handled for free** by the existing semantic labeling
  (`high_vol` = highest-vol state, etc.). Integer states permute between refits but the *labels*
  are comparable. Add an assertion/log that the four labels are present each refit; if a refit yields
  a degenerate labeling, carry forward the previous weight.
- If `hmm` is `None` (first refit failed), weight stays `0.0` until a refit succeeds. Log it.

### 3.3 Returns of each strategy (the look-ahead-safe part)

```
asset_simple = px.pct_change()                       # arithmetic daily returns for P&L compounding
w = weights.reindex(asset_simple.index).ffill().fillna(0.0)
w_exec = w.shift(1).fillna(0.0)                       # <<< EXECUTION LAG: act on next day
turnover = (w_exec - w_exec.shift(1)).abs().fillna(w_exec.abs())
cost = cfg("backtest.cost_bps", 5) / 1e4
strat_ret = w_exec * asset_simple - cost * turnover   # daily net strategy return
```

- Use **arithmetic** returns for P&L (`pct_change`), not log, because the strategy scales returns by a
  weight and we compound the weighted P&L. (Log returns don't aggregate linearly across the weight.)
- Restrict everything to the backtest window: drop dates before the first non-burn-in date.

### 3.4 Benchmarks

1. **Buy-and-hold:** `bh_ret = asset_simple` (weight 1, no cost).
2. **Naive vol-threshold baseline (the interviewer's "2-line rule"):**
   ```
   vol = features["vol_21d"]                          # already annualized, causal
   thresh = vol.rolling(cfg("backtest.naive_vol_window", 252), min_periods=63).quantile(0.80)
   naive_w = (vol <= thresh).astype(float)            # risk-on when vol below its 80th pct
   naive_w_exec = naive_w.shift(1).fillna(0.0)
   naive_ret = naive_w_exec * asset_simple - cost * (naive_w_exec.diff().abs().fillna(0))
   ```
   This baseline matters: if the HMM overlay can't beat a 2-line vol rule out-of-sample, that is an
   honest and *interesting* finding. Report it either way.

### 3.5 Metrics (`scripts/_metrics.py`, pure functions)

Implement each with explicit formulas. `r` = daily arithmetic return Series; `rf_annual` from config
(default 0.0); `periods = 252`.

```python
def cagr(r) -> float:            # geometric: prod(1+r)^(252/n) - 1
def ann_return(r) -> float:      # same as cagr (alias acceptable)
def ann_vol(r) -> float:         # r.std(ddof=1) * sqrt(252)
def sharpe(r, rf_annual=0.0):    # (ann_return(r) - rf_annual) / ann_vol(r)
def sortino(r, rf_annual=0.0):   # (ann_return(r) - rf_annual) / (downside_dev); downside_dev =
                                 #   sqrt(mean(min(r-0, 0)**2)) * sqrt(252)   (target return = 0)
def max_drawdown(r) -> float:    # equity = (1+r).cumprod(); (equity/equity.cummax() - 1).min()  (negative)
def calmar(r) -> float:          # ann_return(r) / abs(max_drawdown(r))
def hit_rate(r) -> float:        # mean(r > 0)
def turnover_annualized(w_exec): # mean(|w_exec.diff()|) * 252
def summary(r, name, rf_annual=0.0) -> dict   # bundles all of the above + n_obs, start, end
```

Edge cases: if `ann_vol == 0` or `max_drawdown == 0`, return `float("nan")` for the ratio (guard
divide-by-zero). Keep these functions free of any I/O or plotting.

### 3.6 Regime-conditional forward-return stats (the economic validation)

For each regime label, compute the distribution of the **next-day** asset return while in that regime,
using the realized walk-forward `weights`/labels:

```
regime_series = <label per date from the loop; store it alongside weights>
fwd = asset_simple.shift(-1)                          # next-day return
table = groupby(regime_series).agg(
    n, mean_fwd_ann = mean(fwd)*252, vol_fwd_ann = std(fwd)*sqrt(252),
    sharpe_fwd, hit_rate = mean(fwd>0), mean_dwell = avg consecutive days in regime
)
```

**The headline result you want:** `bull` mean forward return > `bear`/`high_vol`, and `high_vol` has
the highest forward vol. If that ordering holds out-of-sample, the regimes carry economic information.
Print this table; it's the most quotable artifact in an interview.

### 3.7 Significance — block bootstrap of Sharpe difference

A single path proves little. Implement a **stationary/circular block bootstrap** to get a CI on
`sharpe(strat) - sharpe(buy_and_hold)`:

```
def block_bootstrap_sharpe_diff(strat_ret, bench_ret, block=21, n_boot=1000, seed=42):
    # resample contiguous blocks (length `block`, ~1 month) WITH the same indices applied to BOTH
    # series so their contemporaneous relationship is preserved; circular wrap at the end.
    # return: point estimate, 95% CI [2.5%, 97.5%], and bootstrap p-value =
    #         fraction of resamples where (sharpe_strat - sharpe_bench) <= 0
```

- Block length 21 preserves ~monthly autocorrelation; expose as `cfg("backtest.bootstrap_block", 21)`.
- Apply the **same** resampled index to strat and bench (paired) so the difference is meaningful.
- Report: diff point estimate, [2.5%, 97.5%] CI, p-value. **Explicitly note in output** that the
  overlay weight map was chosen by hand → this is an in-sample design choice, so treat the p-value as
  indicative, not confirmatory (multiple-testing honesty).

---

## 4. Outputs (write these exact files)

- `reports/backtest_<TICKER>.md` — markdown with: run config, the strategy-vs-benchmarks metrics
  table, the regime-conditional table, and the bootstrap CI sentence. Designed to paste into README.
- `reports/data/backtest_<TICKER>_curves.csv` — columns: `date, asset_ret, strat_ret, bh_ret,
  naive_ret, weight, weight_exec, regime`. (Plan 03 reads this to draw figures — no recompute.)
- `reports/data/backtest_<TICKER>_summary.csv` — one row per strategy with all metrics.
- Append a line to `reports/CHANGELOG.md`.
- Print the two tables to stdout (human-readable) at the end.

---

## 5. CLI

```
python -m scripts.eval \
    --ticker SPY \
    --start 2007-01-01 \
    --rebalance 21 \
    --initial-train-days 756 \
    --cost-bps 5 \
    --rf-annual 0.0
```

- `--ticker` accepts a comma list → loop, one output set per ticker.
- All flags default from `cfg("backtest.*")`.
- Use `argparse` exactly like `src/models/train.py:main` does (match its style).
- `configure_logging()` at the top of `main()`.

---

## 6. Config to add (`configs/config.yaml`)

```yaml
backtest:
  start: "2007-01-01"
  initial_train_days: 756      # ~3y burn-in before first prediction
  rebalance_days: 21           # refit + re-decide monthly
  cost_bps: 5                  # per unit turnover, round-trip ~10bps
  rf_annual: 0.0               # risk-free for Sharpe/Sortino
  naive_vol_window: 252        # window for the vol-threshold baseline percentile
  bootstrap_block: 21
  bootstrap_n: 1000
  weights:                     # regime -> target equity weight
    bull: 1.0
    sideways: 0.5
    bear: 0.0
    high_vol: 0.0
```

Read with `cfg("backtest.weights", {...})`. If a label is missing from the map, default its weight to
0.0 and log a warning.

---

## 7. Tests (`tests/test_eval.py`, offline & deterministic)

Use `synthetic_prices` (bull→bear→sideways, 1500 days). Keep the loop cheap: pass a small
`initial_train_days` (e.g. 300) and `rebalance_days` (e.g. 60) so only a handful of refits happen.

1. **`test_no_lookahead_execution_lag`** — construct a tiny weights Series and asset returns; assert
   the strategy return on date `t` equals `weight[t-1] * asset_ret[t] - cost*turnover`, i.e. verify
   the `.shift(1)` is applied. (Directly tests the #1 bug class.)
2. **`test_buy_and_hold_matches_asset`** — with zero cost, B&H cumulative return equals the asset's
   cumulative return to floating tolerance.
3. **`test_zero_turnover_zero_cost`** — a constant weight series incurs zero cost after the first day.
4. **`test_metrics_finite_and_signed`** — on synthetic returns, `ann_vol>0`, `max_drawdown<=0`,
   `calmar` finite, `sharpe` finite.
5. **`test_perfect_foresight_beats_buy_and_hold`** — feed the loop a *cheating* weight series derived
   from the known synthetic regime boundaries (bull=1, bear=0, sideways=0.5) and assert the resulting
   Sharpe > buy-and-hold Sharpe. This proves the plumbing *rewards* good signals (a sanity check on the
   P&L engine, not a claim about the HMM).
6. **`test_bootstrap_returns_ci_and_pvalue`** — `block_bootstrap_sharpe_diff` returns finite point
   estimate, ordered CI (`lo <= point <= hi`), and a p-value in [0,1].
7. **`test_walkforward_runs_on_synthetic`** — the full `run_backtest()` on `synthetic_prices` returns a
   curves DataFrame with the expected columns and no NaNs in `strat_ret` after burn-in.

Keep total test runtime under a few seconds: small windows, `n_boot<=200` in tests (param the function).

---

## 8. Out of scope / do NOT

- No shorting (weights in [0,1]); no leverage. (Mention shorting as future work in plan 04.)
- No daily refit (too slow, too much turnover). Monthly only.
- No plotting here (plan 03).
- Do not modify `src/models/train.py` serving logic — the deployed model legitimately fits on full
  history; this script is a *separate* evaluation path. State that distinction in the report.
- Do not run this in CI (network + minutes). Only `tests/test_eval.py` runs in CI.

---

## 9. Interview payoff (so you know what "good" looks like)

After this lands, the user can say, with numbers behind each clause:
> "I evaluated the regime overlay walk-forward from 2007, refitting the HMM monthly on an expanding
> window, acting on the *next* day's return, net of 5bps turnover cost. Bull-regime forward returns
> were materially higher than bear/high-vol out-of-sample, the overlay improved Calmar from X to Y vs
> buy-and-hold, and a paired block bootstrap put the Sharpe improvement at Δ with a 95% CI of [a,b].
> It only modestly beat a 2-line vol rule, which tells you most of the signal is the volatility state —
> an honest, defensible conclusion."

That paragraph is the deliverable. Build the script so every clause in it is true and reproducible.
