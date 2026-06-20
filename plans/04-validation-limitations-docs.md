# Plan 04 — Validation & Limitations Documentation (`docs/VALIDATION.md` + README section)

> **Why this matters.** Naming your own model's weaknesses — precisely, in the right vocabulary —
> is the strongest seniority signal in the whole project. Junior portfolios oversell ("99% accurate!");
> senior engineers write a limitations section that anticipates every question an interviewer would ask
> and answers it first. This plan is **mostly writing**, but the value is in *which* limitations you
> name and *how precisely*. Do it **last**, so it cites the real outputs from plans 01/02 and the
> corrected claims from plan 05. Get the content right; the prose is secondary.

---

## 1. Objective & files

- **Create** `docs/VALIDATION.md` — the full methodology + limitations document.
- **Modify** `README.md` — add a concise "Validation & Limitations" section that links to the doc and
  to `reports/`.
- No code, no tests. But **every technical claim must be true of the current code** — verify each bullet
  against the source before writing it (file paths are given below so you can check).

This document is not boilerplate. It must reflect *this* codebase. Where a claim depends on plans 01/02
existing, only include it if those plans are done; otherwise phrase as "planned."

---

## 2. Required content (these are the points a quant interviewer will probe — cover each)

### 2.1 What "validation" even means here (unsupervised framing)
- Regimes are **latent** — there is no ground-truth label, so "classification accuracy" is undefined and
  any such number would be meaningless. State this up front.
- We therefore validate **indirectly** by two economic/statistical criteria, not by label accuracy:
  1. **Economic value** — does a regime-aware overlay improve risk-adjusted return out-of-sample?
     (→ `scripts/eval.py`, plan 01.)
  2. **Risk calibration** — are the VaR estimates correctly calibrated out-of-sample?
     (→ `scripts/var_backtest.py`, plan 02.)

### 2.2 Look-ahead controls (enumerate exactly — this is the make-or-break section)
State precisely what is causal and where the one acceptable full-sample fit lives:
- Features are rolling/backward-looking (`src/features/engineering.py`): returns, vols, momentum,
  drawdown, higher moments — all use `.rolling(...)` on past data.
- Normalization is a **rolling, causal** z-score (`zscore_normalize`, window 252) — value at `t`
  depends only on data ≤ `t`. (Call this out; many projects leak here with a full-sample standardize.)
- The **backtest** refits the HMM walk-forward on an expanding window and acts on the **next** day's
  return, net of costs (plan 01). No future leakage in the evaluation.
- The **VaR backtest** estimates each day's VaR from a strictly prior rolling window (plan 02).
- **The one full-sample fit:** the *deployed serving model* (`src/models/train.py`) fits the HMM on the
  entire available history and labels regimes in-sample. This is **correct for serving** (you want the
  best current-regime estimate from all data) but is **not** how any performance claim is computed.
  Make this distinction explicit — it's the exact thing a sharp interviewer will pounce on, and naming
  it first turns a "gotcha" into a credibility point.

### 2.3 HMM-specific caveats
- **Label switching / identifiability:** HMM states are permutation-invariant. We pin labels by
  semantic stats (`high_vol` = highest-vol state, etc., in `hmm_detector._label_regimes`). This makes
  labels comparable across refits, but a state whose *character drifts* can be relabeled. If plan 01
  logged label stability, cite the number (e.g. "the bull state retained the highest mean return in
  X% of refits").
- **Last-state revision / whipsaw:** the most recent regime is the **least stable** estimate — as new
  data arrives, the Viterbi path near the right edge can be revised. The live `/regime` call is a
  filtered estimate and may flip day-to-day. Mitigations (not all implemented): probability threshold,
  minimum-dwell smoothing, hysteresis. Disclose honestly which are/are not implemented.
- **Gaussian-emission & stationarity assumptions:** a 4-state Gaussian HMM assumes within-regime
  returns are roughly Gaussian and that regime characteristics are stable over the training span.
  Markets are neither perfectly Gaussian (fat tails — hence Student-t VaR) nor stationary over decades
  (1970s vs 2010s vol regimes differ). The model captures *relative* states within its training window.

### 2.4 Strategy/backtest caveats (tie to plan 01)
- The overlay weight map (`bull→1.0`, `sideways→0.5`, `bear/high_vol→0.0`) was **chosen by hand** — an
  in-sample design choice. Hence the bootstrap p-value is *indicative*, not a confirmatory hypothesis
  test; and results are subject to **overfitting / multiple-testing** risk. Recommend the reader treat
  the comparison against the **naive vol baseline** as the more honest benchmark.
- **No shorting, no leverage** (weights in [0,1]); cash earns `rf` (default 0). Costs modeled as a flat
  per-turnover bps — **no slippage, market impact, borrow, or tax**. Single-asset; no portfolio effects.
- **Survivorship / data:** yfinance `adj_close` back-adjusts for splits/dividends; index/ETF history
  avoids most survivorship issues but vendor data can be revised. One vendor, one frequency (daily).

### 2.5 Risk-metric caveats (tie to plan 02)
- VaR/CVaR are **1-day** estimates; multi-day uses a √t scaling that assumes i.i.d. returns (false under
  vol clustering). CVaR tail estimates are **noisy** with limited data.
- Report which methods passed Kupiec/Christoffersen at 95% vs 99% (from plan 02) — and that Gaussian VaR
  understates tail risk, which is *why* the code defaults to Student-t.

### 2.6 Operational honesty
- The full stack (MLflow/DVC/Grafana) is wired but the headline results don't depend on it; the API
  serves from local joblib bundles and degrades gracefully if MLflow is down.
- "Not investment advice" disclaimer.

---

## 3. Structure of `docs/VALIDATION.md` (use these headings)

```
# Validation & Limitations
## 1. How an unsupervised regime model is validated
## 2. Look-ahead controls (what is causal, and the one place it isn't)
## 3. Evidence: economic value (walk-forward overlay)        -> link reports/backtest_*.md
## 4. Evidence: risk calibration (VaR coverage tests)        -> link reports/var_backtest_*.md
## 5. Known limitations
### 5.1 HMM (label switching, last-state revision, stationarity)
### 5.2 Strategy/backtest (hand-tuned overlay, costs, no shorting)
### 5.3 Risk metrics (1-day, tail noise)
### 5.4 Data
## 6. What I would do next (roadmap)
## 7. Disclaimer
```

## 4. README section (concise — links out to the doc)

Add a short "Validation & Limitations" section (~8 lines) that:
- States the unsupervised-validation framing in one sentence.
- Gives the headline evidence (overlay Sharpe vs B&H; VaR passes Kupiec at 99% for Student-t).
- Lists the top 3 limitations in one line each (last-state whipsaw; hand-tuned overlay/overfitting risk;
  1-day VaR & i.i.d. scaling).
- Links to `docs/VALIDATION.md` and `reports/`.

## 5. "What I'd do next" roadmap (include — shows direction)
- Min-dwell/hysteresis smoothing on the live regime to reduce whipsaw.
- Regime-conditional VaR backtest (reuse `eval.py`'s walk-forward labels).
- Walk-forward *selection* of the overlay weights (turn the hand-tuned map into a fitted, nested-CV
  choice) to address overfitting.
- Multi-asset / portfolio-level regime allocation; add short/defensive sleeves.
- Macro (FRED) features into the emission model.

---

## 6. Acceptance criteria

- `docs/VALIDATION.md` exists, every bullet is **verified true** against the code (no aspirational
  claims stated as fact; "planned" items clearly marked).
- README has a Validation & Limitations section linking to it.
- The overstated claims from plan 05 are gone everywhere (grep the repo for "quant funds" and
  "ensemble" to confirm consistency).
- No fabricated numbers — every figure cited traces to a file in `reports/`.

## 7. Interview payoff

When asked "what's wrong with your model?", the user can answer crisply and pre-emptively: latent states
with no ground truth (so validated economically + by VaR coverage), one deliberate full-sample fit in
serving vs strictly walk-forward in evaluation, last-state whipsaw, a hand-tuned overlay with
overfitting risk best judged against the naive baseline, and 1-day i.i.d. VaR scaling. Naming all of
that first is what a senior risk/quant hire sounds like.
