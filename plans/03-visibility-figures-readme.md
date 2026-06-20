# Plan 03 — Make It Visible: Figures + README Hero (`scripts/make_figures.py`)

> **Why this matters.** A recruiter spends ~60 seconds on a repo and **cannot run your code** (no
> network, no trained models, no Docker). Right now there is nothing to *see*. One good figure — the
> S&P 500 price line shaded by detected regime through the 2020 crash and 2022 bear — sells the entire
> project before anyone reads a line of Python. This plan turns the numbers produced by plans 01 & 02
> into committed PNGs and a README "hero" block. **It depends on plans 01 and 02 having run** (it reads
> their CSVs from `reports/data/`).

---

## 0. Decisions made for you

- **matplotlib only.** No seaborn/plotly. Add `matplotlib` to `requirements.txt` + `pyproject.toml`.
- **Commit the PNGs.** Recruiters see rendered images in the README without running anything. Output to
  `reports/figures/` and reference them from README with relative paths.
- **Regenerable, not magic.** Figures are drawn from the committed CSVs in `reports/data/` (produced by
  01/02), not by refetching market data. So `make_figures.py` needs **no network** and is deterministic.
  (The CSVs were produced once, with network, by 01/02; we commit them too — they're small.)
- **One shared style + color map.** Create `scripts/_viz.py` with the canonical regime colors (from
  `00-INDEX.md`) and a `apply_house_style()` helper; import it everywhere. Consistency reads as polish.
- **Live deploy is OPTIONAL/stretch** (see §5). The must-ship deliverable is figures + README hero.

---

## 1. Files

- **Create** `scripts/_viz.py` — color map + style helper + small plotting primitives.
- **Create** `scripts/make_figures.py` — reads `reports/data/*.csv`, writes `reports/figures/*.png`.
- **Modify** `README.md` — add a hero section near the top (see §4).
- **Commit** the generated `reports/figures/*.png` and the `reports/data/*.csv` they depend on.
- **Modify** `.gitignore` — ensure `reports/figures/*.png` and `reports/data/*.csv` are NOT ignored,
  but ignore any large intermediate (none expected).

---

## 2. Figures to produce (exact list, in priority order)

All saved at ~150 dpi, ~1200px wide, tight layout, title + subtitle with the ticker and date range.

1. **`regime_timeline_<TICKER>.png` — THE hero figure.**
   - Price (adj close, log-y optional) as a line, with the background **shaded by regime** using the
     canonical color map. Source: `reports/data/backtest_<TICKER>_curves.png`'s `regime` column +
     reconstruct price from `asset_ret` (cumprod) OR read price from an added column.
   - **Implementation detail:** to shade, iterate contiguous regime runs and `axvspan(start, end,
     color=REGIME_COLORS[label], alpha=0.18)`. Add a legend mapping color→regime. Annotate the COVID
     crash (Mar 2020) and 2022 selloff if in range.
   - This single image goes at the very top of the README.

2. **`equity_curve_<TICKER>.png`** — cumulative growth of $1 for **strategy vs buy-and-hold vs naive
   vol baseline** (three lines), from `backtest_<TICKER>_curves.csv` (`strat_ret`, `bh_ret`,
   `naive_ret`). Log-y. Legend includes each series' Sharpe in the label (read from the summary CSV).

3. **`drawdown_<TICKER>.png`** — underwater plot (drawdown over time) for strategy vs buy-and-hold.
   Fills below zero. Demonstrates the risk-reduction story (the overlay's main selling point).

4. **`var_breaches_<TICKER>.png`** — from `reports/data/var_backtest_<TICKER>.csv`: realized returns as
   a thin line/scatter, the `-VaR` line for one method (e.g. parametric-t @ 99%), and breaches marked as
   red dots. Visually shows breach clustering in 2008/2020 → ties to plan 02's narrative.

5. **`transition_heatmap_<TICKER>.png`** (optional) — the HMM transition matrix as a labeled heatmap
   (`imshow` + annotated cells), states labeled bull/bear/high_vol/sideways. Source: read a committed
   `reports/data/transition_<TICKER>.csv` (have plan 01 dump the final-fit transition matrix, or compute
   from a trained bundle if available). If the data isn't present, skip gracefully (log + continue).

`make_figures.py` should generate whatever figures it has input CSVs for and **skip (warn, not crash)**
any whose source CSV is missing, so it's robust to running before all of 01/02 completed.

---

## 3. `scripts/_viz.py` contents

```python
REGIME_COLORS = {"bull": "#2ca02c", "bear": "#d62728", "high_vol": "#ff7f0e", "sideways": "#7f7f7f"}
STRATEGY_COLORS = {"strategy": "#1f77b4", "buy_and_hold": "#7f7f7f", "naive_vol": "#9467bd"}

def apply_house_style() -> None:          # rcParams: clean grid, sane fonts, figure size, dpi
def shade_regimes(ax, dates, regime_series) -> None:   # axvspan over contiguous runs + legend
def save(fig, name: str) -> Path:         # writes reports/figures/<name>, tight bbox, closes fig
```

Keep it dependency-light and import-safe (no side effects at import beyond defining constants).

---

## 4. README hero block (insert immediately after the H1 title)

Structure (fill the bracketed numbers from `reports/data/backtest_SPY_summary.csv` and the var report):

```markdown
![SPY regimes](reports/figures/regime_timeline_SPY.png)

**What this is:** real-time market-regime detection (HMM/GMM/change-point) with a risk API.
**Does it work?** Out-of-sample, walk-forward from 2007 (monthly HMM refit, signal acted on the next
day, net of 5bps): the regime overlay delivered **Sharpe [X] vs [Y] buy-and-hold** and cut **max
drawdown from [−A%] to [−B%]** (Calmar [C] vs [D]). VaR is calibrated — Student-t VaR passes the
Kupiec coverage test at 99% where Gaussian VaR fails. Full method + caveats in
[`reports/`](reports/) and [`docs/VALIDATION.md`](docs/VALIDATION.md).

| | Regime overlay | Buy & hold | Naive vol rule |
|---|---|---|---|
| Sharpe | … | … | … |
| Max drawdown | … | … | … |
| Calmar | … | … | … |

<sub>Past performance is not indicative of future results. See limitations.</sub>
```

- Put the equity-curve and drawdown figures lower, in a "Results" section.
- **Do not fabricate numbers.** Pull them from the CSVs after 01/02 run. If a number isn't available
  yet, leave a clearly-marked `TODO(fill from reports/...)` placeholder rather than inventing a value.

---

## 5. OPTIONAL stretch — a live/lightweight demo (only if time remains)

Pick the lowest-ops option; do **not** attempt full docker-compose-on-a-host for a portfolio demo:

- **Preferred:** a tiny `app_demo.py` (Streamlit or Gradio) that loads **one committed SPY artifact**
  (the `reports/data/backtest_SPY_curves.csv` or a small committed bundle) and renders the regime chart
  + latest regime. Deployable free to Hugging Face Spaces / Streamlit Community Cloud. Add `streamlit`
  to an optional `demo` extra in `pyproject.toml` (NOT to core requirements).
- If you do this, add a "Live demo" badge/link to the README hero.
- Mark clearly in the plan that this is optional and must not pull heavyweight deps into the core install.

> Rationale: the figures are the reliable, zero-ops win. A live API demo needs trained bundles and a
> always-on host; the cost/benefit for a recruiter skim is poor. Ship figures first.

---

## 6. Tests

Figures are I/O-heavy; keep tests light and offline:

1. **`tests/test_viz.py::test_regime_colors_complete`** — `REGIME_COLORS` has all four labels.
2. **`test_make_figures_smoke`** — build a tiny synthetic `curves` DataFrame, write it to a temp CSV,
   run the timeline + equity figure functions against a temp `reports/figures` dir (monkeypatch the
   output path), assert the PNG files are created and non-empty. Use `matplotlib.use("Agg")` at import
   so it works headless in CI.
3. **`test_make_figures_skips_missing_inputs`** — calling the driver with a missing CSV logs a warning
   and does not raise.

Add `matplotlib` to the dev/test path so CI can import it (it's already needed for the smoke test).

---

## 7. Out of scope / do NOT

- No network calls in `make_figures.py` — it reads CSVs only.
- Don't invent performance numbers in the README — pull from CSVs or leave marked TODOs.
- Don't add heavyweight plotting/deps. matplotlib only (+ optional streamlit/gradio in an extra).

---

## 8. Interview payoff

The repo now passes the 60-second skim: a hiring manager opens it, sees the regime-shaded S&P chart and
a 3-column results table at the top, and immediately understands *what it is* and *that it works*. The
equity/drawdown/VaR-breach figures back up every claim with a picture sourced from the same CSVs your
backtests produced — visual proof that's consistent with the numbers.
