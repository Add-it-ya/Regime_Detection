"""Offline, deterministic tests for scripts/_viz.py and scripts/make_figures.py.

Figures are I/O-heavy; these tests keep that I/O confined to tmp_path and never touch the
network or the real reports/ directory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import _viz, make_figures
from scripts._viz import REGIME_COLORS


def test_regime_colors_complete() -> None:
    assert set(REGIME_COLORS) == {"bull", "bear", "high_vol", "sideways"}


@pytest.fixture
def tiny_curves() -> pd.DataFrame:
    np.random.seed(42)
    idx = pd.bdate_range("2020-01-01", periods=60)
    regimes = ["bull"] * 20 + ["bear"] * 20 + ["sideways"] * 20
    ret = np.random.normal(0.0005, 0.01, len(idx))
    return pd.DataFrame(
        {
            "asset_ret": ret,
            "strat_ret": ret * 0.5,
            "bh_ret": ret,
            "naive_ret": ret * 0.7,
            "regime": regimes,
        },
        index=idx,
    ).rename_axis("date")


@pytest.fixture
def tiny_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["regime_overlay", "buy_and_hold", "naive_vol"],
            "sharpe": [0.5, 0.4, 0.6],
        }
    )


def test_make_figures_smoke(tmp_path, monkeypatch, tiny_curves, tiny_summary) -> None:
    monkeypatch.setattr(_viz, "FIGURES_DIR", tmp_path)

    timeline_path = make_figures.make_regime_timeline(tiny_curves, "TEST")
    equity_path = make_figures.make_equity_curve(tiny_curves, tiny_summary, "TEST")
    drawdown_path = make_figures.make_drawdown(tiny_curves, "TEST")

    for path in (timeline_path, equity_path, drawdown_path):
        assert path.exists()
        assert path.stat().st_size > 0


def test_make_figures_skips_missing_inputs(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setattr(make_figures, "DATA_DIR", tmp_path)
    monkeypatch.setattr(_viz, "FIGURES_DIR", tmp_path / "figures")

    written = make_figures.run("NONEXISTENT")

    assert written == []
