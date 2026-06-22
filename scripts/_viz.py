"""Shared plotting style, color map, and primitives for `scripts/make_figures.py`.

Import-safe: defines constants and pure helpers, no I/O or rcParam mutation at import time
beyond what `apply_house_style()` explicitly performs when called.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# Canonical regime color map — keep in sync with `00-INDEX.md` (figures, Grafana, docs).
REGIME_COLORS: dict[str, str] = {
    "bull": "#2ca02c",
    "bear": "#d62728",
    "high_vol": "#ff7f0e",
    "sideways": "#7f7f7f",
}

STRATEGY_COLORS: dict[str, str] = {
    "strategy": "#1f77b4",
    "buy_and_hold": "#7f7f7f",
    "naive_vol": "#9467bd",
}

FIGURES_DIR = Path("reports/figures")


def apply_house_style() -> None:
    """Set sane, consistent matplotlib rcParams for all figures."""
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def shade_regimes(ax: plt.Axes, dates: pd.DatetimeIndex, regime_series: pd.Series) -> None:
    """Shade contiguous regime runs on `ax` using the canonical color map + legend.

    `regime_series` must be aligned to `dates` (same length, same order).
    """
    regime_series = pd.Series(regime_series.to_numpy(), index=pd.DatetimeIndex(dates))
    runs = (regime_series != regime_series.shift()).cumsum()
    seen_labels: set[str] = set()
    for _, run in regime_series.groupby(runs):
        label = run.iloc[0]
        color = REGIME_COLORS.get(label, "#cccccc")
        ax.axvspan(run.index[0], run.index[-1], color=color, alpha=0.18, lw=0)
        seen_labels.add(label)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REGIME_COLORS.get(label, "#cccccc"), alpha=0.18)
        for label in sorted(seen_labels)
    ]
    if handles:
        ax.legend(handles, sorted(seen_labels), loc="upper left", ncol=len(handles))


def save(fig: plt.Figure, name: str) -> Path:
    """Write `fig` to `reports/figures/<name>`, tight bbox, then close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
