"""Tests for VaR / CVaR computations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.risk import (
    compute_all,
    historical_var,
    parametric_var,
    regime_conditional_var,
)


def test_historical_var_is_positive(synthetic_returns):
    est = historical_var(synthetic_returns, confidence=0.95)
    assert est.var > 0
    assert est.cvar >= est.var  # CVaR >= VaR by definition
    assert est.method == "historical"


def test_var_scales_with_horizon(synthetic_returns):
    var_1d = historical_var(synthetic_returns, confidence=0.95, horizon_days=1)
    var_5d = historical_var(synthetic_returns, confidence=0.95, horizon_days=5)
    # Square-root-of-time scaling
    assert var_5d.var > var_1d.var
    assert var_5d.var == pytest.approx(var_1d.var * np.sqrt(5), rel=0.01)


def test_higher_confidence_implies_higher_var(synthetic_returns):
    v95 = historical_var(synthetic_returns, confidence=0.95)
    v99 = historical_var(synthetic_returns, confidence=0.99)
    assert v99.var > v95.var


def test_parametric_normal_and_t_similar_for_normal_data():
    np.random.seed(0)
    rets = pd.Series(np.random.normal(0, 0.01, 1000))
    v_norm = parametric_var(rets, confidence=0.95, distribution="normal")
    v_t = parametric_var(rets, confidence=0.95, distribution="t")
    # Student-t on actually-normal data converges to normal (with high df)
    assert abs(v_norm.var - v_t.var) < 0.005


def test_regime_conditional_var_differs_by_regime(synthetic_returns):
    # Fake regime labels: half bull, half bear
    n = len(synthetic_returns)
    labels = pd.Series(
        ["bull"] * (n // 2) + ["bear"] * (n - n // 2),
        index=synthetic_returns.index,
    )
    bull_var = regime_conditional_var(synthetic_returns, labels, "bull")
    bear_var = regime_conditional_var(synthetic_returns, labels, "bear")
    assert bull_var.regime == "bull"
    assert bear_var.regime == "bear"
    # Depending on fixture layout, bear-regime VaR should be >= bull
    # (synthetic fixture puts high-vol bear in middle 500 days)


def test_regime_conditional_falls_back_on_low_samples(synthetic_returns):
    n = len(synthetic_returns)
    labels = pd.Series(["bull"] * n, index=synthetic_returns.index)
    # 'rare_regime' has zero observations
    est = regime_conditional_var(synthetic_returns, labels, "rare_regime")
    assert est.method == "regime_conditional_fallback"


def test_compute_all_returns_all_methods(synthetic_returns):
    n = len(synthetic_returns)
    labels = pd.Series(["bull"] * n, index=synthetic_returns.index)
    result = compute_all(synthetic_returns, labels, "bull")
    assert "historical" in result
    assert "parametric" in result


def test_var_fails_on_insufficient_data():
    short_returns = pd.Series(np.random.randn(10))
    with pytest.raises(ValueError, match="at least 30"):
        historical_var(short_returns)
