"""Render committed PNG figures from the CSVs produced by plans 01 (`eval.py`) and 02
(`var_backtest.py`).

Usage:
    python -m scripts.make_figures --ticker SPY

No network calls — reads only `reports/data/*.csv`. Deterministic given those inputs. Any
figure whose source CSV is missing is skipped with a warning, not a crash, so this is safe to
run before all of 01/02 have produced their outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts._viz import STRATEGY_COLORS, apply_house_style, save, shade_regimes
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)

DATA_DIR = Path("reports/data")


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        log.warning("figure_input_missing", path=str(path))
        return None
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df


def make_regime_timeline(curves: pd.DataFrame, ticker: str) -> Path:
    """Price (reconstructed from asset_ret) shaded by detected regime."""
    price = (1.0 + curves["asset_ret"]).cumprod()
    fig, ax = plt.subplots()
    ax.plot(price.index, price.to_numpy(), color="black", lw=1.0)
    ax.set_yscale("log")
    shade_regimes(ax, curves.index, curves["regime"])
    ax.set_title(f"{ticker} — Detected Regimes")
    ax.set_xlabel("date")
    ax.set_ylabel("growth of $1 (log scale)")
    fig.tight_layout()
    return save(fig, f"regime_timeline_{ticker}.png")


def make_equity_curve(curves: pd.DataFrame, summary: pd.DataFrame, ticker: str) -> Path:
    """Cumulative growth of $1: strategy vs buy-and-hold vs naive vol baseline."""
    series_cols = {
        "strategy": "strat_ret",
        "buy_and_hold": "bh_ret",
        "naive_vol": "naive_ret",
    }
    sharpe_by_name = dict(zip(summary["name"], summary["sharpe"], strict=True))
    name_lookup = {
        "strategy": "regime_overlay",
        "buy_and_hold": "buy_and_hold",
        "naive_vol": "naive_vol",
    }

    fig, ax = plt.subplots()
    for key, col in series_cols.items():
        if col not in curves.columns:
            continue
        equity = (1.0 + curves[col]).cumprod()
        sharpe_val = sharpe_by_name.get(name_lookup[key], float("nan"))
        ax.plot(
            equity.index,
            equity.to_numpy(),
            color=STRATEGY_COLORS[key],
            lw=1.3,
            label=f"{key} (Sharpe {sharpe_val:.2f})",
        )
    ax.set_yscale("log")
    ax.set_title(f"{ticker} — Equity Curves")
    ax.set_xlabel("date")
    ax.set_ylabel("growth of $1 (log scale)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save(fig, f"equity_curve_{ticker}.png")


def _drawdown(ret: pd.Series) -> pd.Series:
    equity = (1.0 + ret).cumprod()
    return equity / equity.cummax() - 1.0


def make_drawdown(curves: pd.DataFrame, ticker: str) -> Path:
    """Underwater plot: drawdown over time for strategy vs buy-and-hold."""
    fig, ax = plt.subplots()
    dd_strat = _drawdown(curves["strat_ret"])
    dd_bh = _drawdown(curves["bh_ret"])
    ax.fill_between(
        dd_strat.index,
        dd_strat.to_numpy(),
        0,
        color=STRATEGY_COLORS["strategy"],
        alpha=0.4,
        label="strategy",
    )
    ax.fill_between(
        dd_bh.index,
        dd_bh.to_numpy(),
        0,
        color=STRATEGY_COLORS["buy_and_hold"],
        alpha=0.4,
        label="buy_and_hold",
    )
    ax.set_title(f"{ticker} — Drawdown (Underwater Plot)")
    ax.set_xlabel("date")
    ax.set_ylabel("drawdown")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return save(fig, f"drawdown_{ticker}.png")


def make_var_breaches(
    var_df: pd.DataFrame, ticker: str, method: str = "parametric_t", confidence: int = 99
) -> Path | None:
    """Realized returns vs -VaR line, breaches marked, for one method/confidence."""
    var_col = f"var_{method}_{confidence}"
    breach_col = f"breach_{method}_{confidence}"
    if var_col not in var_df.columns or breach_col not in var_df.columns:
        log.warning("var_breach_columns_missing", var_col=var_col, breach_col=breach_col)
        return None

    fig, ax = plt.subplots()
    ax.plot(
        var_df.index,
        var_df["realized_return"].to_numpy(),
        color="#1f77b4",
        lw=0.6,
        alpha=0.7,
        label="realized return",
    )
    ax.plot(
        var_df.index,
        -var_df[var_col].to_numpy(),
        color="black",
        lw=1.0,
        label=f"-VaR ({method}, {confidence}%)",
    )
    breaches = var_df[var_df[breach_col]]
    ax.scatter(
        breaches.index,
        breaches["realized_return"].to_numpy(),
        color="#d62728",
        s=14,
        zorder=3,
        label="breach",
    )
    ax.set_title(f"{ticker} — VaR Breaches ({method}, {confidence}%)")
    ax.set_xlabel("date")
    ax.set_ylabel("daily return")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return save(fig, f"var_breaches_{ticker}.png")


def make_transition_heatmap(transition_df: pd.DataFrame, ticker: str) -> Path:
    """HMM transition matrix as an annotated heatmap, labeled by regime."""
    labels = list(transition_df.columns)
    matrix = transition_df.to_numpy()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{ticker} — HMM Transition Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return save(fig, f"transition_heatmap_{ticker}.png")


def run(ticker: str) -> list[Path]:
    """Generate every figure for `ticker` whose input CSV is available; skip the rest."""
    apply_house_style()
    written: list[Path] = []

    curves = _read_csv(DATA_DIR / f"backtest_{ticker}_curves.csv")
    summary_path = DATA_DIR / f"backtest_{ticker}_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else None
    if summary is None and curves is not None:
        log.warning("figure_input_missing", path=str(summary_path))

    if curves is not None:
        written.append(make_regime_timeline(curves, ticker))
        if summary is not None:
            written.append(make_equity_curve(curves, summary, ticker))
        written.append(make_drawdown(curves, ticker))

    var_df = _read_csv(DATA_DIR / f"var_backtest_{ticker}.csv")
    if var_df is not None:
        path = make_var_breaches(var_df, ticker)
        if path is not None:
            written.append(path)

    transition_path = DATA_DIR / f"transition_{ticker}.csv"
    if transition_path.exists():
        transition_df = pd.read_csv(transition_path, index_col=0)
        written.append(make_transition_heatmap(transition_df, ticker))
    else:
        log.warning("figure_input_missing", path=str(transition_path))

    return written


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Render figures from reports/data CSVs.")
    parser.add_argument("--ticker", default="SPY")
    args = parser.parse_args()

    written = run(args.ticker)
    print(f"\n=== Figures written for {args.ticker} ===")
    for path in written:
        print(f"  {path}")
    if not written:
        print("  (none — no input CSVs found under reports/data/)")


if __name__ == "__main__":
    main()
