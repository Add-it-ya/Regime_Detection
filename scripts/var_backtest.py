"""Rolling out-of-sample VaR backtest with Kupiec POF + Christoffersen coverage tests.

Usage:
    python -m scripts.var_backtest --ticker SPY
    python -m scripts.var_backtest --ticker SPY,QQQ --window 500 --confidences 0.95,0.99

Key invariant (read before touching):
- VaR_t is estimated from returns[t-window:t] (STRICTLY excludes day t) and judged
  against the realized return on day t. This is a clean one-step-ahead,
  out-of-sample test with no overlap between estimation and evaluation data.
- risk.py returns VaR as a POSITIVE loss number. A breach on day t is
  realized_return[t] < -VaR_t.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from scripts._coverage_tests import (
    basel_zone,
    christoffersen_independence,
    conditional_coverage,
    kupiec_pof,
)
from src.data.market import MarketDataLoader
from src.features.engineering import log_returns
from src.models.risk import historical_var, parametric_var
from src.utils.config import get as cfg
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)

REPORTS_DIR = Path("reports")

_METHOD_FUNCS = {
    "historical": lambda r, c: historical_var(r, c, 1).var,
    "parametric_normal": lambda r, c: parametric_var(r, c, 1, distribution="normal").var,
    "parametric_t": lambda r, c: parametric_var(r, c, 1, distribution="t").var,
}


# ---------------------------------------------------------------------------
# Rolling out-of-sample VaR
# ---------------------------------------------------------------------------


def rolling_var(
    returns: pd.Series,
    window: int,
    confidence: float,
    methods: list[str],
) -> pd.DataFrame:
    """Compute rolling, out-of-sample VaR for each method at one confidence level.

    For each t in [window, len(returns)), VaR_t is estimated from
    returns.iloc[t-window:t] (excludes t) and compared against realized
    return at t. Returns a DataFrame indexed by date with columns
    realized_return, var_<method>, breach_<method>.
    """
    ret = returns.dropna()
    n = len(ret)
    if n <= window:
        raise ValueError(f"Too few returns ({n}) for window={window}")

    dates = ret.index[window:]
    realized = ret.iloc[window:].values

    out: dict[str, list[float]] = {m: [] for m in methods}
    for t in range(window, n):
        hist = ret.iloc[t - window : t]
        for m in methods:
            try:
                out[m].append(_METHOD_FUNCS[m](hist, confidence))
            except ValueError as exc:
                log.warning("var_estimate_failed", method=m, date=str(ret.index[t]), error=str(exc))
                out[m].append(float("nan"))

    df = pd.DataFrame({"realized_return": realized}, index=dates)
    for m in methods:
        df[f"var_{m}"] = out[m]
        df[f"breach_{m}"] = df["realized_return"] < -df[f"var_{m}"]
    return df


# ---------------------------------------------------------------------------
# Coverage-test summary
# ---------------------------------------------------------------------------


def evaluate_coverage(
    breaches: pd.Series,
    confidence: float,
    basel_window: int,
    is_99: bool,
) -> dict:
    """Run Kupiec POF, Christoffersen independence, and conditional coverage."""
    clean = breaches.dropna()
    n = len(clean)
    x = int(clean.sum())
    p = 1 - confidence

    kupiec = kupiec_pof(n, x, p)
    christoffersen = christoffersen_independence(clean.values)
    cc = conditional_coverage(kupiec, christoffersen)

    row = {
        "n": n,
        "expected_breaches": kupiec.expected,
        "actual_breaches": x,
        "breach_rate": kupiec.breach_rate,
        "lr_pof": kupiec.lr_stat,
        "p_pof": kupiec.p_value,
        "pass_pof": not kupiec.reject,
        "lr_cc": cc.lr_stat,
        "p_cc": cc.p_value,
        "pass_cc": not cc.reject,
        "basel_zone": "",
    }
    if is_99:
        recent = clean.iloc[-basel_window:]
        zone, count = basel_zone(int(recent.sum()))
        row["basel_zone"] = f"{zone} ({count})"
    return row


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _build_report_md(ticker: str, results: pd.DataFrame) -> str:
    headers = list(results.columns)
    lines = [
        f"# VaR Coverage Backtest — {ticker}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join([" --- "] * len(headers)) + "|",
    ]
    for _, row in results.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")

    best_99 = results[(results["confidence"] == 0.99) & results["pass_cc"]]
    if len(best_99) > 0:
        verdict = (
            f"At 99% confidence, **{', '.join(best_99['method'])}** pass(es) conditional "
            "coverage; methods not listed above fail Kupiec POF, Christoffersen "
            "independence, or both."
        )
    else:
        verdict = "At 99% confidence, no method passes conditional coverage in this sample."
    lines += ["", "## Verdict", "", verdict]
    return "\n".join(lines)


def _write_outputs(
    ticker: str,
    results: pd.DataFrame,
    breach_data: pd.DataFrame,
) -> None:
    data_dir = REPORTS_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / f"var_backtest_{ticker}.csv"
    breach_data.index.name = "date"
    breach_data.to_csv(csv_path)
    log.info("var_backtest_data_written", path=str(csv_path))

    md = _build_report_md(ticker, results)
    md_path = REPORTS_DIR / f"var_backtest_{ticker}.md"
    md_path.write_text(md, encoding="utf-8")
    log.info("var_backtest_report_written", path=str(md_path))

    changelog = REPORTS_DIR / "CHANGELOG.md"
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    row_99 = results[(results["confidence"] == 0.99) & (results["method"] == "parametric_t")]
    passed = bool(row_99.iloc[0]["pass_cc"]) if len(row_99) > 0 else False
    entry = (
        f"\n## {run_date} — Plan 02: VaR coverage backtest ({ticker})\n"
        f"Rolling out-of-sample VaR (historical, parametric-normal, parametric-t), "
        f"Kupiec POF + Christoffersen independence + conditional coverage tests. "
        f"parametric_t at 99% conditional coverage: "
        f"{'pass' if passed else 'fail'}.\n"
    )
    with changelog.open("a", encoding="utf-8") as fh:
        fh.write(entry)


def _print_table(results: pd.DataFrame) -> None:
    print("\n=== VaR Coverage Backtest ===")
    print(results.to_string(index=False))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rolling out-of-sample VaR coverage backtest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ticker",
        default=cfg("data.default_tickers", ["SPY"])[0],
        help="Comma-separated ticker list, e.g. SPY,QQQ",
    )
    p.add_argument("--start", default=cfg("var_backtest.start", "2005-01-01"))
    p.add_argument("--window", type=int, default=cfg("var_backtest.window", 500))
    p.add_argument(
        "--confidences",
        default=",".join(str(c) for c in cfg("var_backtest.confidences", [0.95, 0.99])),
        help="Comma-separated confidence levels, e.g. 0.95,0.99",
    )
    p.add_argument("--basel-window", type=int, default=cfg("var_backtest.basel_window", 250))
    return p.parse_args()


def main() -> None:
    configure_logging()
    args = _parse_args()
    tickers = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]
    confidences = [float(c.strip()) for c in args.confidences.split(",") if c.strip()]
    methods = cfg("var_backtest.methods", ["historical", "parametric_normal", "parametric_t"])

    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    fetch_start = start - timedelta(days=int(args.window * 1.6))  # buffer for the rolling window
    loader = MarketDataLoader()

    for ticker in tickers:
        log.info("var_backtest_start", ticker=ticker, window=args.window)
        prices = loader.fetch(ticker, start=fetch_start, end=datetime.now(timezone.utc))
        price_col = "adj_close" if "adj_close" in prices.columns else "close"
        ret = log_returns(prices[price_col].astype(float)).dropna()

        result_rows = []
        breach_frames = []
        for confidence in confidences:
            var_df = rolling_var(ret, args.window, confidence, methods)
            pct = int(confidence * 100)
            rename = {f"var_{m}": f"var_{m}_{pct}" for m in methods} | {
                f"breach_{m}": f"breach_{m}_{pct}" for m in methods
            }
            breach_frames.append(var_df.rename(columns=rename))

            for m in methods:
                row = evaluate_coverage(
                    var_df[f"breach_{m}"], confidence, args.basel_window, is_99=(confidence == 0.99)
                )
                row = {"method": m, "confidence": confidence, **row}
                result_rows.append(row)

        results = pd.DataFrame(result_rows)

        # Merge realized_return once + all var/breach columns per confidence.
        breach_data = breach_frames[0][["realized_return"]].copy()
        for bf in breach_frames:
            for col in bf.columns:
                if col != "realized_return":
                    breach_data[col] = bf[col]

        _write_outputs(ticker, results, breach_data)
        _print_table(results)

        log.info("var_backtest_done", ticker=ticker, n_rows=len(results))


if __name__ == "__main__":
    main()
