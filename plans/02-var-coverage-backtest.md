# Plan 02 — VaR Coverage Backtest: Kupiec POF + Christoffersen (`scripts/var_backtest.py`)

> **Why this is high-ROI.** You already compute three kinds of VaR but never check whether they're
> *right*. VaR backtesting (exception/violation testing) is a textbook quant-risk interview topic and
> costs ~150 lines because it reuses `src/models/risk.py`. It produces a concrete, defensible result
> that separates a quant candidate from a hobbyist — *whatever that result turns out to be*. The
> finding the SPY data actually delivered is in §9; do not assume it in advance.
>
> ⚠️ **Methodological rule for this plan:** the report follows the code, never the reverse. Do not tune
> the estimators, pick a date range, or swap the asset to manufacture a desired conclusion. Run the
> honest out-of-sample test and report whatever it says.

---

## 0. Core concept & the one sign convention that matters

- A **VaR exception (breach)** on day `t+1` = the realized loss exceeded the VaR predicted for `t+1`.
- For a correctly calibrated `c`-confidence 1-day VaR, breaches should occur with probability
  `p = 1 - c` (e.g. 5% at 95%, 1% at 99%) **and be independent** (not clustered).
- **Sign convention (get this exactly right):** `risk.py` returns VaR as a **positive loss**.
  A breach is therefore:
  ```
  breach_t1 = (asset_return[t+1] < -VaR_t)          # realized return more negative than -VaR
  ```
  where `VaR_t` was estimated using returns **through day `t` only**. Test this convention in a unit
  test with a hand-built example — a flipped sign here silently invalidates everything.

---

## 1. Objective

Create `scripts/var_backtest.py`, runnable as `python -m scripts.var_backtest --ticker SPY`, that:
- Produces a **rolling, out-of-sample** VaR series for each method (historical, parametric-normal,
  parametric-t) at confidence levels 95% and 99%, using only past data at each step.
- Counts exceptions and runs three standard coverage tests: **Kupiec POF** (unconditional coverage),
  **Christoffersen independence**, and their sum **conditional coverage (LR_cc)**.
- Optionally reports the **Basel traffic-light** zone for the 99% / last-250-day window.
- Writes a results table per (method, confidence) and a breach-timeline CSV (for plan 03's figure).

---

## 2. Files

- **Create** `scripts/var_backtest.py` (rolling VaR + tests + CLI).
- **Create** `scripts/_coverage_tests.py` (pure functions: `kupiec_pof`, `christoffersen_independence`,
  `conditional_coverage`, `basel_zone`). Pure, array-in / dataclass-out, no I/O. Reusable + testable.
- **Create** `tests/test_var_backtest.py` (offline, deterministic).
- **Modify** `configs/config.yaml` — add a `var_backtest:` block (see §6).
- No new dependencies (uses numpy/pandas/scipy already present; `scipy.stats.chi2` for p-values).

---

## 3. Methodology (precise)

### 3.1 Rolling out-of-sample VaR

```
prices = MarketDataLoader().fetch(ticker, start=..., end=today)
px  = prices["adj_close" if present else "close"]
ret = log_returns(px).dropna()                 # daily log returns; OK for 1-day VaR
window = cfg("var_backtest.window", 500)       # ~2y rolling estimation window
```

For each index `t` from `window` to `len(ret)-1`:
```
hist = ret.iloc[t-window : t]                  # STRICTLY past data (excludes t)
VaR_hist[t]   = historical_var(hist, confidence, horizon_days=1).var
VaR_normal[t] = parametric_var(hist, confidence, 1, distribution="normal").var
VaR_t[t]      = parametric_var(hist, confidence, 1, distribution="t").var
realized[t]   = ret.iloc[t]                    # the return we're judging against VaR estimated from <t
breach_*[t]   = realized[t] < -VaR_*[t]
```

**Reuse `src/models/risk.py` — do not reimplement VaR.** Note `_validate_returns` requires ≥30 obs;
`window=500` satisfies it. Horizon is 1 day (`np.sqrt(1)=1`), so no horizon scaling confounds the test.

> Subtle correctness point: align indices so `realized[t]` is the return on the *same* day the VaR is
> meant to cover. We estimate `VaR_t` from `ret[t-window:t]` (exclusive of `t`) and judge it against
> `ret[t]`. This is a clean one-step-ahead out-of-sample test with no overlap. Confirm with a test.

### 3.2 Kupiec POF test (`kupiec_pof`) — unconditional coverage

Inputs: `n` (obs), `x` (breaches), `p` (expected breach rate). `pi_hat = x/n`.

```
# Likelihood ratio, ~ chi2(1) under H0 (correct coverage)
LR_pof = -2 * [ (n-x)*ln(1-p) + x*ln(p) - (n-x)*ln(1-pi_hat) - x*ln(pi_hat) ]
p_value = 1 - chi2.cdf(LR_pof, df=1)
reject  = LR_pof > chi2.ppf(0.95, 1)   # 3.841  -> model's coverage is wrong
```

Guard `x==0` and `x==n` (the `ln(pi_hat)` terms): handle with the limiting forms — if `x==0`, the
`x*ln(...)` terms are 0; if `x==n`, the `(n-x)*ln(...)` terms are 0. Implement with safe masking so
no `log(0)` warnings. Return a dataclass: `(n, x, expected=n*p, breach_rate=pi_hat, lr_stat, p_value,
reject)`.

### 3.3 Christoffersen independence test (`christoffersen_independence`)

Tests whether breaches cluster (a breach today predicts a breach tomorrow). From the breach indicator
sequence build the 2×2 transition counts `n_ij` (from state i to state j, i,j ∈ {0,1}):

```
n00, n01, n10, n11 = transitions of the 0/1 breach series
pi01 = n01/(n00+n01) ; pi11 = n11/(n10+n11) ; pi = (n01+n11)/(n00+n01+n10+n11)
LR_ind = -2 * [ (n00+n10)*ln(1-pi) + (n01+n11)*ln(pi)
                - n00*ln(1-pi01) - n01*ln(pi01) - n10*ln(1-pi11) - n11*ln(pi11) ]   ~ chi2(1)
```

Same `log(0)` guards (any `pi`∈{0,1} → drop that term). Return stat, p_value, reject (crit 3.841).

### 3.4 Conditional coverage (`conditional_coverage`)

```
LR_cc = LR_pof + LR_ind     ~ chi2(2)   ; crit = chi2.ppf(0.95, 2) = 5.991
```
Return combined stat, p_value (`1 - chi2.cdf(LR_cc, 2)`), reject.

### 3.5 Basel traffic light (`basel_zone`, optional but cheap)

For the **most recent 250 observations at 99%**: count breaches `x`.
`green: 0–4`, `yellow: 5–9`, `red: ≥10`. Return the zone string + count. (Nice interview flavor: it's
the regulatory multiplier rule.)

---

## 4. Outputs

- `reports/var_backtest_<TICKER>.md` — one table with a row per (method × confidence):
  `method, confidence, n, expected_breaches, actual_breaches, breach_rate, LR_pof, p_pof, pass_pof,
  LR_cc, p_cc, pass_cc, basel_zone(99% only)`. Add a one-paragraph plain-English verdict
  (e.g. which method passes at 99%).
- `reports/data/var_backtest_<TICKER>.csv` — `date, realized_return, var_hist_95, var_normal_95,
  var_t_95, var_hist_99, ...` plus boolean breach columns. (Plan 03 draws the breach chart from this.)
- Append a line to `reports/CHANGELOG.md`.
- Print the table to stdout.

---

## 5. CLI

```
python -m scripts.var_backtest --ticker SPY --start 2005-01-01 --window 500 \
    --confidences 0.95,0.99
```
- `--ticker` comma list → loop.
- Defaults from `cfg("var_backtest.*")`. Match `train.py` argparse style; `configure_logging()` first.

---

## 6. Config to add (`configs/config.yaml`)

```yaml
var_backtest:
  start: "2005-01-01"
  window: 500              # rolling estimation window (days)
  confidences: [0.95, 0.99]
  methods: [historical, parametric_normal, parametric_t]
  basel_window: 250
```

---

## 7. Tests (`tests/test_var_backtest.py`, offline & deterministic)

The coverage-test math is easy to verify analytically — exploit that.

1. **`test_kupiec_passes_when_breach_rate_matches`** — synthesize a breach series with exactly
   `p`-fraction breaches (e.g. n=1000, x=50, p=0.05); assert `LR_pof` is small and `p_value > 0.05`,
   `reject is False`.
2. **`test_kupiec_rejects_gross_miscalibration`** — n=1000, x=150 (15% breaches) at p=0.05; assert
   `reject is True`, `p_value < 0.01`.
3. **`test_kupiec_handles_zero_breaches`** — x=0 must not raise / not produce NaN (log-guard works).
4. **`test_christoffersen_detects_clustering`** — build a clustered breach series (all breaches in one
   contiguous block) vs an evenly-spread one with the same count; assert the clustered one has a larger
   `LR_ind` and is more likely to reject. (Independence test catches clustering.)
5. **`test_breach_sign_convention`** — hand-build returns and a constant VaR; assert breaches are
   flagged exactly where `return < -VaR`, nowhere else. (Locks the sign.)
6. **`test_rolling_var_is_out_of_sample`** — on `synthetic_returns`, assert `VaR_t` at index `t` is
   computed from a window that does **not** include `ret[t]` (e.g. monkey-check by verifying the value
   equals `historical_var(ret[t-window:t]).var`).
7. **`test_basel_zone_boundaries`** — x=4→green, x=5→yellow, x=10→red.

Use `scipy.stats.chi2` for expected critical values in assertions; keep deterministic (seed 42).

---

## 8. Out of scope / do NOT

- Don't implement regime-conditional VaR backtesting in v1 (it needs walk-forward regime labels →
  couples to plan 01). Mention it in the report as a natural extension that reuses `eval.py`'s loop.
- Don't reimplement VaR math — call `risk.py`. If `risk.py` raises on a window, skip that step and log.
- Don't run in CI beyond the unit tests.

---

## 9. Interview payoff

> **Note (2026-06-20):** the bullet below originally scripted a hoped-for conclusion — *"at 99% the
> Gaussian VaR failed while the Student-t VaR passed."* The real SPY run **refuted that hypothesis**,
> and the implementation correctly reported the truth instead of bending the code to fit. The honest
> finding is stronger and is what you should actually say. The scripted version is kept here, struck
> through, only as a record of what *not* to do.

~~"...At 95% all three methods were within tolerance, but at 99% the Gaussian VaR failed conditional
coverage while the Student-t VaR passed — that's why I default to Student-t."~~ ← **false for SPY; do
not say this.**

What the data actually supports (SPY 2004–2026, n=5449, 500-day rolling window):

> "I backtested VaR with rolling one-day-ahead out-of-sample windows and tested calibration with
> Kupiec's POF and Christoffersen's independence tests. The striking result is that at 99% **all
> three** distributions — Gaussian, Student-t, and historical — fail conditional coverage, and so does
> the parametric pair at 95%. The driver is the Christoffersen independence test: breaches cluster in
> 2008, 2018, 2020 and 2022 rather than arriving independently, so a short rolling window can't be
> rescued by a fatter-tailed *distribution* alone. The breach rates rank historical (1.65%) <
> Student-t (1.85%) < Gaussian (2.75%) against a 1% target, so Student-t beats Gaussian but neither
> passes. The real fix is a volatility model that reacts to the crisis faster — EWMA or GARCH — or
> regime-conditioning the window. That's the fat-tail story made quantitative, and it's a more honest
> lesson than 'just use Student-t.'"

This still motivates the `parametric_var` default of `distribution="t"` (Student-t dominates Gaussian
on breach rate and LR_cc), but the backtest's headline evidence is that **distribution choice alone
does not deliver conditional coverage for a rolling-window VaR** — the clustering does the damage.
