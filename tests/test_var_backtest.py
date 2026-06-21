"""Offline, deterministic tests for scripts/var_backtest.py and _coverage_tests.py.

All tests use synthetic data; no network calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._coverage_tests import (
    basel_zone,
    christoffersen_independence,
    conditional_coverage,
    kupiec_pof,
)
from scripts.var_backtest import rolling_var
from src.models.risk import historical_var

# ---------------------------------------------------------------------------
# Test 1: Kupiec passes when breach rate matches expectation
# ---------------------------------------------------------------------------


def test_kupiec_passes_when_breach_rate_matches() -> None:
    result = kupiec_pof(n=1000, x=50, p=0.05)
    assert result.lr_stat < 1.0
    assert result.p_value > 0.05
    assert result.reject is False


# ---------------------------------------------------------------------------
# Test 2: Kupiec rejects gross miscalibration
# ---------------------------------------------------------------------------


def test_kupiec_rejects_gross_miscalibration() -> None:
    result = kupiec_pof(n=1000, x=150, p=0.05)
    assert result.reject is True
    assert result.p_value < 0.01


# ---------------------------------------------------------------------------
# Test 3: Kupiec handles zero breaches without NaN/errors
# ---------------------------------------------------------------------------


def test_kupiec_handles_zero_breaches() -> None:
    result = kupiec_pof(n=1000, x=0, p=0.05)
    assert np.isfinite(result.lr_stat)
    assert np.isfinite(result.p_value)


# ---------------------------------------------------------------------------
# Test 4: Christoffersen detects clustering
# ---------------------------------------------------------------------------


def test_christoffersen_detects_clustering() -> None:
    n = 200
    x = 20

    clustered = np.zeros(n, dtype=int)
    clustered[:x] = 1  # one contiguous block

    spread = np.zeros(n, dtype=int)
    spread[:: n // x] = 1  # evenly spaced, same count

    clustered_result = christoffersen_independence(clustered)
    spread_result = christoffersen_independence(spread)

    assert clustered_result.lr_stat > spread_result.lr_stat
    assert clustered_result.reject is True


# ---------------------------------------------------------------------------
# Test 5: breach sign convention
# ---------------------------------------------------------------------------


def test_breach_sign_convention() -> None:
    const_var = 0.02
    returns = pd.Series([-0.05, -0.02, -0.019, 0.0, 0.05, -0.025])
    var_series = pd.Series(const_var, index=returns.index)
    breaches = returns < -var_series
    expected = pd.Series([True, False, False, False, False, True], index=returns.index)
    pd.testing.assert_series_equal(breaches, expected)


# ---------------------------------------------------------------------------
# Test 6: rolling VaR is strictly out-of-sample
# ---------------------------------------------------------------------------


def test_rolling_var_is_out_of_sample(synthetic_returns: pd.Series) -> None:
    window = 250
    confidence = 0.95
    df = rolling_var(synthetic_returns, window, confidence, ["historical"])

    t = 10  # an arbitrary offset into the rolling output
    expected_var = historical_var(synthetic_returns.iloc[t : t + window], confidence, 1).var
    assert df["var_historical"].iloc[t] == pytest.approx(expected_var)

    # The realized return at this row must be the day AFTER the estimation window.
    est_window_end_date = synthetic_returns.index[t + window - 1]
    realized_date = df.index[t]
    assert realized_date > est_window_end_date


# ---------------------------------------------------------------------------
# Test 7: Basel traffic-light zone boundaries
# ---------------------------------------------------------------------------


def test_basel_zone_boundaries() -> None:
    assert basel_zone(4)[0] == "green"
    assert basel_zone(5)[0] == "yellow"
    assert basel_zone(10)[0] == "red"


# ---------------------------------------------------------------------------
# Extra: conditional coverage combines the two LR stats correctly
# ---------------------------------------------------------------------------


def test_conditional_coverage_combines_stats() -> None:
    kupiec = kupiec_pof(n=1000, x=50, p=0.05)
    breaches = np.zeros(1000, dtype=int)
    breaches[::20] = 1
    christoffersen = christoffersen_independence(breaches)

    cc = conditional_coverage(kupiec, christoffersen)
    assert cc.lr_stat == pytest.approx(kupiec.lr_stat + christoffersen.lr_stat)
