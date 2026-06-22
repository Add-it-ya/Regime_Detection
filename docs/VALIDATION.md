# Validation & Limitations

This document explains how a model with **no ground-truth labels** is validated, enumerates exactly
where the pipeline is causal (and the one deliberate place it is not), and names the model's
weaknesses precisely. Every number cited here traces to a file in [`../reports/`](../reports/); every
technical claim is true of the code as committed on this branch.

The short version: market regimes are *latent* — there is no label to score against — so the model is
validated **economically** (does a regime overlay improve risk-adjusted return out-of-sample?) and by
**risk calibration** (are VaR estimates correctly covered out-of-sample?). The headline honest result
is that the overlay's main benefit is **drawdown reduction, not a statistically significant Sharpe
edge**, and that **none of the three VaR methods passes conditional-coverage testing at 99%** on SPY —
the textbook failure mode of i.i.d.-assuming risk models around 2008 and 2020.

---

## 1. How an unsupervised regime model is validated

Regimes (bull / bear / high-vol / sideways) are **hidden states** inferred by a Gaussian HMM. There is
no observed "true regime" series, so **classification accuracy is undefined** — any "% accurate" number
would be meaningless, and I deliberately report none.

Validation is therefore **indirect**, by two economic/statistical criteria:

1. **Economic value** — does a regime-aware overlay improve risk-adjusted return *out-of-sample*?
   Measured by a walk-forward backtest: [`scripts/eval.py`](../scripts/eval.py) → §3.
2. **Risk calibration** — are the VaR estimates correctly calibrated *out-of-sample*?
   Measured by a rolling coverage backtest: [`scripts/var_backtest.py`](../scripts/var_backtest.py) → §4.

Neither test relies on a regime label being "right." They ask whether the model's outputs are *useful*
and *honest* — which is the only question one can ask of a latent-state model.

---

## 2. Look-ahead controls (what is causal, and the one place it isn't)

The single most important property of this project is that **no performance claim uses future data**. A
signal computed from data through the close of day `t` only earns the return of day `t+1`; VaR for day
`t` only uses returns strictly before `t`.

**Features are rolling / backward-looking** ([`src/features/engineering.py`](../src/features/engineering.py)).
Every feature is built from past data only: `ret_5d`/`ret_21d` are trailing `.rolling(...).sum()`,
`vol_*` are trailing realized vols, `mom_*` are `log(p_t / p_{t-k})` lookbacks, `drawdown` is measured
from a trailing 252-day peak, and `skew`/`kurt`/`vol_of_vol` are trailing-window moments. The HMM input
is the compact set `[ret_5d, vol_21d, mom_63d, drawdown]` (`select_model_features`).

**Normalization is a rolling, causal z-score** (`zscore_normalize`, default 252-day window, config
`features.zscore_window`). The value at `t` uses only the trailing window ending at `t` — a `.rolling`
mean and std. This is the line many projects leak on by standardizing over the *full* sample; here it
is strictly causal.

**The backtest is walk-forward** ([`scripts/eval.py`](../scripts/eval.py), `run_backtest`):

- The HMM is **refit on an expanding window** (`normed.iloc[:i+1]`), re-estimated every
  `rebalance_days = 21` (≈ monthly). The model on day `t` has seen only data through `t`.
- The chosen weight is applied with a **one-day execution lag** (`w.shift(1)` in
  `compute_strategy_returns`) — the regime read at the close of `t` earns the return of `t+1`.
- A **per-unit-turnover transaction cost** of 5 bps is charged on every weight change.

**The VaR backtest is strictly out-of-sample** ([`scripts/var_backtest.py`](../scripts/var_backtest.py),
`rolling_var`): VaR for day `t` is estimated from `returns.iloc[t-window:t]` (window = 500), which
**excludes day `t`**, and is judged against the realized return on `t`. There is no overlap between the
estimation window and the evaluated day.

**The one deliberate full-sample fit — and why it is correct.** The *deployed serving model*
([`src/models/train.py`](../src/models/train.py), `train_for_ticker`) fits the HMM on the **entire
available training window** (default ~10 years) and labels regimes **in-sample**. The live
`/regime/{ticker}` endpoint ([`src/api/service.py`](../src/api/service.py), `classify_current`) reads
the most recent state from that full-history fit. This is **correct for serving** — to estimate *today's*
regime you want to use *all* the data you have — but it is **not** how any number in §3 or §4 is
computed. Those use the walk-forward paths above. Keeping the serving fit (best current estimate) and
the evaluation fits (strictly causal) as separate code paths is the deliberate design choice; conflating
them would be the leak.

---

## 3. Evidence: economic value (walk-forward overlay)

Source: [`reports/backtest_SPY.md`](../reports/backtest_SPY.md) (SPY, 2007-01-03 → 2026-06-18,
756-day burn-in, monthly refit, 5 bps cost, `rf = 0`). The overlay maps
`bull → 1.0`, `sideways → 0.5`, `bear → 0.0`, `high_vol → 0.0`.

| | Regime overlay | Buy & hold | Naive vol rule |
|---|---|---|---|
| Sharpe | 0.66 | 0.56 | 0.78 |
| Sortino | 0.48 | 0.53 | 0.67 |
| CAGR | 5.3% | 11.0% | 10.4% |
| Ann. vol | 8.0% | 19.6% | 13.3% |
| Max drawdown | **−16.6%** | −55.2% | −43.5% |
| Calmar | 0.32 | 0.20 | 0.24 |
| Ann. turnover | 4.17 | 0 | 6.02 |

**Honest reading.** The overlay's real contribution is **risk reduction**: it roughly **thirds the max
drawdown** (−16.6% vs −55.2%) and **halves volatility** (8.0% vs 19.6%), lifting Calmar from 0.20 to
0.32. Its Sharpe edge over buy-and-hold is **modest and not statistically significant**: the block
bootstrap of the Sharpe difference gives a point estimate of **+0.10, 95% CI [−0.35, +0.56],
p = 0.34** (H0: difference ≤ 0). The overlay also gives up substantial CAGR (5.3% vs 11.0%) — it is a
de-risking sleeve, not a return enhancer. And on a pure Sharpe basis the **naive two-line vol rule
(0.78) beats both** — which is exactly why the backtest carries it as a baseline: the honest benchmark
for "does regime detection add value?" is the cheap vol rule, not buy-and-hold.

The regime-conditional forward-return table in the same report shows the labels do separate the
*future* return distribution (bull next-day Sharpe ≈ 1.45 vs sideways ≈ 0.19), which is the economic
signal the overlay exploits — but see §5.2 on why this is an in-sample design, not a confirmed edge.

---

## 4. Evidence: risk calibration (VaR coverage tests)

Source: [`reports/var_backtest_SPY.md`](../reports/var_backtest_SPY.md) (SPY, 500-day rolling window,
5,449 one-step-ahead tests). Each method is scored by **Kupiec POF** (is the *number* of breaches
right?) and **Christoffersen conditional coverage** (are breaches the right number *and* independent,
i.e. not clustered?).

| Method | Conf. | Breaches (exp.) | Breach rate | Kupiec POF | Conditional coverage |
|---|---|---|---|---|---|
| Historical | 95% | 296 (272) | 5.4% | **pass** | fail |
| Parametric-normal | 95% | 309 (272) | 5.7% | fail | fail |
| Parametric-t | 95% | 363 (272) | 6.7% | fail | fail |
| Historical | 99% | 90 (54) | 1.7% | fail | fail |
| Parametric-normal | 99% | 150 (54) | 2.8% | fail | fail |
| Parametric-t | 99% | 101 (54) | 1.9% | fail | fail |

**Honest reading.** At **99% confidence, no method passes conditional coverage** — not historical, not
Gaussian, not Student-t. The most informative row is **historical VaR at 95%**: it *passes* the Kupiec
count test (296 breaches vs 272 expected) yet *fails* conditional coverage. That failure is driven by
the **Christoffersen independence** component — breaches **cluster** (around 2008 and 2020) rather than
arriving independently. This is the canonical failure mode of any VaR model that assumes i.i.d. returns:
it can get the long-run *count* roughly right while badly mis-timing *when* losses bunch up, precisely
during the crises when the number matters most.

Two further notes for honesty: (1) Gaussian VaR is the worst-calibrated at 99% (2.8% breach rate ≈
nearly 3× the target), which is *why* the parametric estimator defaults to **Student-t**
([`src/models/risk.py`](../src/models/risk.py), `parametric_var(distribution="t")`); but Student-t is
not a fix for clustering — it widens the tail, not the time structure. (2) Basel traffic-light zones at
99% land "green" for all methods on the most recent 250 days, which only underscores that an
unconditional, recent-window check can look fine while the full-sample conditional test fails.

---

## 5. Known limitations

### 5.1 HMM

- **Label switching / identifiability.** HMM states are permutation-invariant — the integer state IDs
  are arbitrary across refits. Labels are pinned by *semantic statistics*
  ([`hmm_detector._label_regimes`](../src/models/hmm_detector.py)): `high_vol` = highest mean-vol state,
  `bull` = highest mean-return of the rest, `bear` = lowest, `sideways` = the leftover. This makes
  labels comparable across refits, but a state whose **character drifts** between refits can be
  relabeled, which can flip the overlay weight even when the underlying dynamics barely moved. (A
  per-refit label-stability statistic is **not** currently logged — a roadmap item, §6.)
- **Last-state revision / whipsaw.** The live regime is the **Viterbi-decoded** most-likely state of the
  full-history fit, reported with its posterior probabilities. The **most recent** state is the **least
  stable** estimate: as new data arrives, the decoded path near the right edge can be revised, so the
  `/regime` label may flip day-to-day. **No smoothing is currently implemented** — there is no
  probability threshold, no minimum-dwell rule, and no hysteresis on the live label. (Plan-05's GMM
  agreement and BOCPD change-point alert *corroborate* the read but do **not** smooth it.) These
  mitigations are listed as future work in §6.
- **Gaussian-emission & stationarity assumptions.** A 4-state Gaussian HMM assumes within-regime
  features are roughly Gaussian and that regime characteristics are stable across the training span.
  Markets are neither perfectly Gaussian (fat tails — hence Student-t VaR) nor stationary over decades
  (1970s vs 2010s vol regimes differ). The model captures **relative** states *within its training
  window*, not absolute, time-invariant regimes.

### 5.2 Strategy / backtest

- **Hand-tuned overlay → overfitting / multiple-testing risk.** The weight map
  (`bull → 1.0, sideways → 0.5, bear/high_vol → 0.0`) was **chosen by hand**, in-sample. The bootstrap
  p-value (§3) is therefore **indicative, not a confirmatory hypothesis test** — it does not account for
  the design choices that produced the map. The honest benchmark is the **naive vol rule**, which the
  overlay does **not** beat on Sharpe.
- **No shorting, no leverage.** Weights are confined to `[0, 1]`; de-risked capital sits in cash earning
  `rf` (default 0). The overlay can only *reduce* exposure, never profit from declines.
- **Cost model is simplified.** A flat per-turnover bps charge — **no slippage, market impact, bid-ask,
  borrow, or tax**. Single asset (SPY); **no portfolio or cross-asset effects**.

### 5.3 Risk metrics

- **1-day horizon; i.i.d. multi-day scaling.** VaR/CVaR are **1-day** estimates. Any multi-day figure
  uses a `√t` scaling that assumes i.i.d. returns — **false under volatility clustering**, so multi-day
  risk is understated when it matters most.
- **Noisy tails.** CVaR / Expected-Shortfall tail estimates are **noisy** with limited data, especially
  at 99% where only ~1% of observations populate the tail. The estimator requires ≥ 30 observations
  (`_validate_returns`) but "enough to compute" is not "enough to be precise."
- **No method is conditionally calibrated at 99%** (§4) — treat the published VaR as a *monitoring
  signal*, not a capital-adequacy guarantee.

### 5.4 Data

- **One vendor, one frequency.** Daily bars from yfinance; `adj_close` back-adjusts for splits and
  dividends. Vendor data can be revised after the fact.
- **Survivorship.** Using a broad index ETF (SPY) sidesteps most single-name survivorship bias, but the
  pipeline applied to individual tickers would inherit whatever survivorship the vendor's universe
  carries.

---

## 6. What I would do next (roadmap)

- **Whipsaw control on the live regime:** minimum-dwell and/or hysteresis smoothing, plus a posterior
  probability threshold before a regime flip is published — and log per-refit label stability.
- **Regime-conditional VaR backtest:** reuse `eval.py`'s walk-forward labels to test whether
  *regime-conditioned* VaR is better calibrated than the unconditional estimators in §4.
- **Walk-forward selection of overlay weights:** replace the hand-tuned map with a nested cross-validated
  / walk-forward-fitted choice, turning the in-sample design (§5.2) into an out-of-sample-honest one.
- **Multi-asset / portfolio-level allocation:** regime-aware allocation across assets, with explicit
  short or defensive sleeves rather than cash-only de-risking.
- **Macro features (FRED):** fold macro series (rates, spreads, financial conditions) into the emission
  model to sharpen regime separation.

---

## 7. Disclaimer

This project is a research and engineering demonstration. **Nothing here is investment advice.** Past
performance — including every backtested figure above — is **not indicative of future results**. The
models can and do mis-classify regimes and understate tail risk (§4–§5). Do not use this system to make
real investment or risk-management decisions.
