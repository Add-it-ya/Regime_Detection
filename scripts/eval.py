"""Walk-forward backtest: regime overlay vs buy-and-hold vs naive vol baseline.

Usage:
    python -m scripts.eval --ticker SPY --start 2007-01-01
    python -m scripts.eval --ticker SPY,QQQ --cost-bps 10

Key invariants (read before touching):
- The HMM fitted on date t uses ONLY data through t (expanding window, refit monthly).
- Regime on date t earns the return of t+1 (weight.shift(1) execution lag).
- Transaction cost is charged on every unit of weight change.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._metrics import (
    TRADING_DAYS,
    sharpe,
    summary,
    turnover_annualized,
)
from src.data.market import MarketDataLoader
from src.features.engineering import build_features, select_model_features, zscore_normalize
from src.models.hmm_detector import HMMRegimeDetector
from src.utils.config import get as cfg
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)

REPORTS_DIR = Path("reports")

_DEFAULT_REGIME_WEIGHTS: dict[str, float] = {
    "bull": 1.0,
    "sideways": 0.5,
    "bear": 0.0,
    "high_vol": 0.0,
}
_EXPECTED_LABELS = frozenset({"bull", "bear", "high_vol", "sideways"})


# ---------------------------------------------------------------------------
# Core P&L engine
# ---------------------------------------------------------------------------


def compute_strategy_returns(
    asset_simple: pd.Series,
    w: pd.Series,
    cost_bps: float = 5.0,
) -> tuple[pd.Series, pd.Series]:
    """Apply 1-day execution lag and per-unit turnover cost.

    Returns (strat_ret, w_exec).
    """
    w_exec = w.shift(1).fillna(0.0)
    turnover = (w_exec - w_exec.shift(1)).abs().fillna(w_exec.abs())
    cost = cost_bps / 1e4
    strat_ret = w_exec * asset_simple - cost * turnover
    return strat_ret, w_exec


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------


def _regime_weight(label: str, weights_map: dict[str, float]) -> float:
    if label not in weights_map:
        log.warning("regime_label_missing_from_weights", label=label)
        return 0.0
    return weights_map[label]


def run_backtest(
    prices: pd.DataFrame,
    ticker: str,
    initial_train_days: int = 756,
    rebalance_days: int = 21,
    cost_bps: float = 5.0,
    regime_weights: dict[str, float] | None = None,
    naive_vol_window: int = 252,
    random_state: int = 42,
) -> pd.DataFrame:
    """Expanding-window walk-forward backtest.

    Returns DataFrame indexed by date with columns:
    asset_ret, strat_ret, bh_ret, naive_ret, weight, weight_exec,
    naive_weight_exec, regime.
    Rows cover the backtest window only (after burn-in).
    """
    weights_map = (
        regime_weights
        if regime_weights is not None
        else dict(cfg("backtest.weights", _DEFAULT_REGIME_WEIGHTS))
    )

    # --- Data prep (causal, computed once) ----------------------------------
    price_col = "adj_close" if "adj_close" in prices.columns else "close"
    px = prices[price_col].astype(float)

    features = build_features(prices, ticker)
    model_feats = select_model_features(features, "hmm")
    normed = zscore_normalize(model_feats)

    # zscore_normalize is a rolling causal transform — normed.iloc[:i+1] is safe
    # to use inside the loop without introducing any look-ahead.
    asset_simple = px.pct_change().reindex(normed.index)

    n = len(normed)
    if n <= initial_train_days:
        raise ValueError(f"Too few normed rows ({n}); need > {initial_train_days}")

    # --- Expanding-window loop ----------------------------------------------
    target_weights = pd.Series(np.nan, index=normed.index, dtype=float)
    regime_labels = pd.Series("", index=normed.index, dtype=object)

    hmm: HMMRegimeDetector | None = None
    last_weight = 0.0
    last_regime = ""

    for i in range(n):
        date_t = normed.index[i]

        if i < initial_train_days:
            target_weights.iloc[i] = 0.0
            continue

        if (i - initial_train_days) % rebalance_days == 0:
            train = normed.iloc[: i + 1]
            candidate: HMMRegimeDetector | None = None
            try:
                candidate = HMMRegimeDetector(random_state=random_state).fit(train)
            except Exception as exc:
                log.warning("hmm_refit_failed", date=str(date_t), error=str(exc))

            if candidate is not None:
                labels_present = set(candidate._state_to_label.values())
                if _EXPECTED_LABELS.issubset(labels_present):
                    hmm = candidate
                    latest = hmm.predict_latest(train)
                    last_weight = _regime_weight(latest["label"], weights_map)
                    last_regime = latest["label"]
                else:
                    log.warning(
                        "hmm_degenerate_labels",
                        date=str(date_t),
                        labels=sorted(labels_present),
                    )

        target_weights.iloc[i] = last_weight
        regime_labels.iloc[i] = last_regime

    # --- Restrict to backtest window ----------------------------------------
    bt = slice(initial_train_days, None)
    w_bt = target_weights.iloc[bt]
    regime_bt = regime_labels.iloc[bt]
    asset_bt = asset_simple.iloc[bt]

    # --- Regime strategy (execution lag + cost) -----------------------------
    strat_ret, w_exec = compute_strategy_returns(asset_bt, w_bt, cost_bps)

    # --- Buy-and-hold (passive, no lag, no cost) ----------------------------
    bh_ret = asset_bt.copy()

    # --- Naive vol-threshold baseline (the "2-line rule") -------------------
    vol_full = features["vol_21d"].reindex(normed.index)
    thresh_full = vol_full.rolling(naive_vol_window, min_periods=63).quantile(0.80)
    vol_bt = vol_full.iloc[bt]
    thresh_bt = thresh_full.iloc[bt]
    naive_w = (vol_bt <= thresh_bt).astype(float)
    naive_w_exec = naive_w.shift(1).fillna(0.0)
    naive_cost = cost_bps / 1e4
    naive_ret = naive_w_exec * asset_bt - naive_cost * naive_w_exec.diff().abs().fillna(0.0)

    return pd.DataFrame(
        {
            "asset_ret": asset_bt,
            "strat_ret": strat_ret,
            "bh_ret": bh_ret,
            "naive_ret": naive_ret,
            "weight": w_bt,
            "weight_exec": w_exec,
            "naive_weight_exec": naive_w_exec,
            "regime": regime_bt,
        },
        index=asset_bt.index,
    )


# ---------------------------------------------------------------------------
# Significance: block bootstrap
# ---------------------------------------------------------------------------


def _fast_sharpe(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 2:
        return float("nan")
    growth = float(np.prod(1.0 + arr))
    if growth <= 0.0:
        return float("nan")
    total = growth ** (TRADING_DAYS / n) - 1.0
    vol = float(np.std(arr, ddof=1)) * math.sqrt(TRADING_DAYS)
    if vol == 0.0:
        return float("nan")
    return total / vol


def block_bootstrap_sharpe_diff(
    strat_ret: pd.Series,
    bench_ret: pd.Series,
    block: int = 21,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Circular block bootstrap of Sharpe(strat) - Sharpe(bench).

    The same resampled block indices are applied to both series to preserve
    their contemporaneous relationship. Returns point estimate, 95% CI, and
    p-value = fraction of bootstrap samples where the difference <= 0.
    """
    rng = np.random.default_rng(seed)
    strat, bench = strat_ret.align(bench_ret, join="inner")
    mask = strat.notna() & bench.notna()
    s_arr = strat[mask].values
    b_arr = bench[mask].values
    n = len(s_arr)
    if n == 0:
        nan = float("nan")
        return {"point_estimate": nan, "ci_lo": nan, "ci_hi": nan, "p_value": nan}

    point = float(sharpe(strat[mask]) - sharpe(bench[mask]))

    n_blocks = math.ceil(n / block)
    boot_diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) % n for s in starts])[:n]
        boot_diffs[i] = _fast_sharpe(s_arr[idx]) - _fast_sharpe(b_arr[idx])

    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    p_value = float((boot_diffs <= 0.0).mean())
    return {"point_estimate": point, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_value": p_value}


# ---------------------------------------------------------------------------
# Economic validation: regime-conditional forward returns
# ---------------------------------------------------------------------------


def _mean_dwell(regime_series: pd.Series, label: str) -> float:
    lengths: list[int] = []
    current = 0
    for v in regime_series:
        if v == label:
            current += 1
        elif current > 0:
            lengths.append(current)
            current = 0
    if current > 0:
        lengths.append(current)
    return float(np.mean(lengths)) if lengths else float("nan")


def regime_conditional_stats(
    regime_series: pd.Series,
    asset_simple: pd.Series,
) -> pd.DataFrame:
    """Distribution of next-day asset returns by regime (economic validation).

    Returns DataFrame indexed by regime label.
    """
    fwd = asset_simple.shift(-1)
    regime_clean, fwd_clean = regime_series.align(fwd, join="inner")
    active = regime_clean != ""

    rows = []
    for label in sorted(regime_clean[active].unique()):
        mask = regime_clean == label
        r_fwd = fwd_clean[mask].dropna()
        n = len(r_fwd)
        mean_ann = float(r_fwd.mean()) * TRADING_DAYS if n > 0 else float("nan")
        vol_ann = float(r_fwd.std(ddof=1)) * math.sqrt(TRADING_DAYS) if n > 1 else float("nan")
        ok = n > 1 and math.isfinite(vol_ann) and vol_ann != 0
        sharpe_fwd = mean_ann / vol_ann if ok else float("nan")
        hr = float((r_fwd > 0).mean()) if n > 0 else float("nan")
        dwell = _mean_dwell(regime_clean, label)
        rows.append(
            {
                "regime": label,
                "n": n,
                "mean_fwd_ann": mean_ann,
                "vol_fwd_ann": vol_ann,
                "sharpe_fwd": sharpe_fwd,
                "hit_rate": hr,
                "mean_dwell_days": dwell,
            }
        )
    if not rows:
        _empty_cols = [
            "n",
            "mean_fwd_ann",
            "vol_fwd_ann",
            "sharpe_fwd",
            "hit_rate",
            "mean_dwell_days",
        ]
        return pd.DataFrame(columns=_empty_cols)
    return pd.DataFrame(rows).set_index("regime")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4f}"
    return str(v)


def _df_to_md(df: pd.DataFrame, index_name: str = "") -> str:
    idx_lbl = index_name or (df.index.name or "")
    headers = [idx_lbl] + list(df.columns)
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("|" + "|".join([" --- "] * len(headers)) + "|")
    for idx, row in df.iterrows():
        vals = [str(idx)] + [_fmt(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _build_report_md(
    ticker: str,
    run_cfg: dict,
    metrics_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    bootstrap: dict[str, float],
) -> str:
    lines = [
        f"# Walk-Forward Backtest — {ticker}",
        "",
        "## Run configuration",
        "",
        _df_to_md(pd.DataFrame([run_cfg]).T.rename(columns={0: "value"}), index_name="parameter"),
        "",
        "## Strategy vs benchmarks",
        "",
        _df_to_md(metrics_df.set_index("name")),
        "",
        "## Regime-conditional forward returns",
        "",
        _df_to_md(regime_df),
        "",
        "## Sharpe improvement bootstrap (strat vs buy-and-hold)",
        "",
        (
            f"Point estimate: **{bootstrap['point_estimate']:.4f}**, "
            f"95% CI [{bootstrap['ci_lo']:.4f}, {bootstrap['ci_hi']:.4f}], "
            f"p-value (H0: diff ≤ 0) = {bootstrap['p_value']:.3f}."
        ),
        "",
        "> **Note:** The regime → weight map was chosen manually (in-sample design choice).",
        "> Treat the p-value as indicative, not confirmatory.",
        "",
        "> The deployed API model fits on the full history; this script is a "
        "separate evaluation path.",
    ]
    return "\n".join(lines)


def _write_outputs(
    curves: pd.DataFrame,
    metrics_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    bootstrap: dict[str, float],
    ticker: str,
    run_cfg: dict,
) -> None:
    data_dir = REPORTS_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    curves_path = data_dir / f"backtest_{ticker}_curves.csv"
    curves.index.name = "date"
    curves.to_csv(curves_path)
    log.info("curves_written", path=str(curves_path))

    summary_path = data_dir / f"backtest_{ticker}_summary.csv"
    metrics_df.to_csv(summary_path, index=False)
    log.info("summary_written", path=str(summary_path))

    md = _build_report_md(ticker, run_cfg, metrics_df, regime_df, bootstrap)
    md_path = REPORTS_DIR / f"backtest_{ticker}.md"
    md_path.write_text(md, encoding="utf-8")
    log.info("report_written", path=str(md_path))

    changelog = REPORTS_DIR / "CHANGELOG.md"
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    strat_rows = metrics_df[metrics_df["name"] == "regime_overlay"]
    bh_rows = metrics_df[metrics_df["name"] == "buy_and_hold"]
    strat_row = strat_rows.iloc[0] if len(strat_rows) > 0 else {}
    bh_row = bh_rows.iloc[0] if len(bh_rows) > 0 else {}
    entry = (
        f"\n## {run_date} — Plan 01: walk-forward backtest ({ticker})\n"
        f"Expanding-window HMM backtest, monthly refit, 5bps cost. "
        f"Overlay Sharpe={_fmt(strat_row.get('sharpe', float('nan')))}, "
        f"Calmar={_fmt(strat_row.get('calmar', float('nan')))} vs "
        f"BH Sharpe={_fmt(bh_row.get('sharpe', float('nan')))}. "
        f"Bootstrap Δ={bootstrap['point_estimate']:.4f} "
        f"[{bootstrap['ci_lo']:.4f}, {bootstrap['ci_hi']:.4f}] "
        f"p={bootstrap['p_value']:.3f}.\n"
    )
    with changelog.open("a", encoding="utf-8") as fh:
        fh.write(entry)


def _print_tables(metrics_df: pd.DataFrame, regime_df: pd.DataFrame) -> None:
    print("\n=== Strategy vs Benchmarks ===")
    cols = [
        "name",
        "cagr",
        "ann_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "hit_rate",
        "turnover",
    ]
    avail = [c for c in cols if c in metrics_df.columns]
    print(metrics_df[avail].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Regime-Conditional Forward Returns ===")
    print(regime_df.to_string(float_format=lambda x: f"{x:.4f}"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-forward regime-overlay backtest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ticker",
        default=cfg("data.default_tickers", ["SPY"])[0],
        help="Comma-separated ticker list, e.g. SPY,QQQ",
    )
    p.add_argument(
        "--start",
        default=cfg("backtest.start", "2007-01-01"),
        help="Backtest start date (buffer fetched automatically)",
    )
    p.add_argument(
        "--rebalance", type=int, default=cfg("backtest.rebalance_days", 21), dest="rebalance_days"
    )
    p.add_argument(
        "--initial-train-days", type=int, default=cfg("backtest.initial_train_days", 756)
    )
    p.add_argument("--cost-bps", type=float, default=cfg("backtest.cost_bps", 5.0))
    p.add_argument("--rf-annual", type=float, default=cfg("backtest.rf_annual", 0.0))
    return p.parse_args()


def main() -> None:
    configure_logging()
    args = _parse_args()
    tickers = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]

    # Fetch data with a buffer before backtest start so burn-in is real data.
    bt_start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    fetch_start = bt_start - timedelta(days=365 * 5)  # 5y buffer for burn-in
    loader = MarketDataLoader()

    for ticker in tickers:
        log.info("backtest_start", ticker=ticker, start=args.start)
        prices = loader.fetch(ticker, start=fetch_start, end=datetime.now(timezone.utc))

        curves = run_backtest(
            prices=prices,
            ticker=ticker,
            initial_train_days=args.initial_train_days,
            rebalance_days=args.rebalance_days,
            cost_bps=args.cost_bps,
        )

        # Trim to requested start date
        if bt_start is not None:
            bt_start_naive = bt_start.replace(tzinfo=None)
            curves = curves[curves.index >= bt_start_naive]

        rf = args.rf_annual
        strat_summary = summary(curves["strat_ret"], "regime_overlay", rf)
        strat_summary["turnover"] = turnover_annualized(curves["weight_exec"])
        bh_summary = summary(curves["bh_ret"], "buy_and_hold", rf)
        bh_summary["turnover"] = 0.0
        naive_summary = summary(curves["naive_ret"], "naive_vol", rf)
        naive_summary["turnover"] = turnover_annualized(curves["naive_weight_exec"])

        metrics_df = pd.DataFrame([strat_summary, bh_summary, naive_summary])

        regime_df = regime_conditional_stats(curves["regime"], curves["asset_ret"])

        bootstrap = block_bootstrap_sharpe_diff(
            curves["strat_ret"],
            curves["bh_ret"],
            block=cfg("backtest.bootstrap_block", 21),
            n_boot=cfg("backtest.bootstrap_n", 1000),
        )

        run_cfg = {
            "ticker": ticker,
            "start": str(curves.index[0].date()),
            "end": str(curves.index[-1].date()),
            "initial_train_days": args.initial_train_days,
            "rebalance_days": args.rebalance_days,
            "cost_bps": args.cost_bps,
            "rf_annual": rf,
        }

        _write_outputs(curves, metrics_df, regime_df, bootstrap, ticker, run_cfg)
        _print_tables(metrics_df, regime_df)

        log.info(
            "backtest_done",
            ticker=ticker,
            n_days=len(curves),
            sharpe_strat=strat_summary["sharpe"],
            sharpe_bh=bh_summary["sharpe"],
            bootstrap_p=bootstrap["p_value"],
        )


if __name__ == "__main__":
    main()
