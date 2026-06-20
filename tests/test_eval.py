"""Offline, deterministic tests for scripts/eval.py and scripts/_metrics.py.

All tests use synthetic data; no network calls.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from scripts._metrics import ann_vol, calmar, hit_rate, max_drawdown, sharpe, sortino
from scripts.eval import (
    block_bootstrap_sharpe_diff,
    compute_strategy_returns,
    regime_conditional_stats,
    run_backtest,
)

# ---------------------------------------------------------------------------
# Test 1: execution lag is applied correctly
# ---------------------------------------------------------------------------


def test_no_lookahead_execution_lag() -> None:
    """Strategy return on date t == weight[t-1] * asset_ret[t] - cost * |Δw|."""
    idx = pd.date_range("2020-01-02", periods=5, freq="B")
    weights = pd.Series([0.0, 1.0, 1.0, 0.5, 0.0], index=idx)
    asset = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02], index=idx)
    cost_bps = 5.0

    strat_ret, w_exec = compute_strategy_returns(asset, weights, cost_bps)

    # Day 0: w_exec=0 (shift gives NaN → fillna(0)), turnover=0
    assert strat_ret.iloc[0] == pytest.approx(0.0)

    # Day 1: w_exec=weights[0]=0.0, turnover=|0-0|=0
    assert w_exec.iloc[1] == pytest.approx(0.0)
    assert strat_ret.iloc[1] == pytest.approx(0.0 * asset.iloc[1])

    # Day 2: w_exec=weights[1]=1.0, turnover=|1-0|=1
    cost = cost_bps / 1e4
    expected = 1.0 * asset.iloc[2] - cost * abs(1.0 - 0.0)
    assert strat_ret.iloc[2] == pytest.approx(expected)

    # Day 4: w_exec=weights[3]=0.5, turnover=|0.5-1.0|=0.5
    expected_d4 = 0.5 * asset.iloc[4] - cost * abs(0.5 - 1.0)
    assert strat_ret.iloc[4] == pytest.approx(expected_d4)


# ---------------------------------------------------------------------------
# Test 2: buy-and-hold cumulative == asset cumulative (zero cost)
# ---------------------------------------------------------------------------


def test_buy_and_hold_matches_asset() -> None:
    rng = np.random.default_rng(0)
    asset = pd.Series(rng.normal(0.0005, 0.01, 250))
    weight = pd.Series(np.ones(250), index=asset.index)
    strat_ret, _ = compute_strategy_returns(asset, weight, cost_bps=0.0)
    # Skip first day (w_exec=0 due to shift), compare cumulative from day 1
    cum_strat = (1.0 + strat_ret.iloc[1:]).prod()
    cum_asset = (1.0 + asset.iloc[1:]).prod()
    assert cum_strat == pytest.approx(cum_asset, rel=1e-10)


# ---------------------------------------------------------------------------
# Test 3: constant weight → zero cost after the first transition day
# ---------------------------------------------------------------------------


def test_zero_turnover_zero_cost() -> None:
    rng = np.random.default_rng(1)
    asset = pd.Series(rng.normal(0.0005, 0.01, 100))
    weight = pd.Series(0.7, index=asset.index)  # constant

    strat_ret, w_exec = compute_strategy_returns(asset, weight, cost_bps=5.0)

    # After day 1 (the entry day), weight change is 0 every day
    # Day 0: w_exec=0, day 1: w_exec=0.7 (entry cost charged), days 2+: no change
    for i in range(2, len(strat_ret)):
        expected = 0.7 * asset.iloc[i]  # no turnover cost
        assert strat_ret.iloc[i] == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# Test 4: metric functions — finite and correctly signed
# ---------------------------------------------------------------------------


def test_metrics_finite_and_signed(synthetic_returns: pd.Series) -> None:
    # synthetic_returns are log returns; convert to arithmetic for these functions
    r = np.expm1(synthetic_returns)

    v = ann_vol(r)
    assert math.isfinite(v) and v > 0

    mdd = max_drawdown(r)
    assert math.isfinite(mdd) and mdd <= 0

    c = calmar(r)
    assert math.isfinite(c)

    s = sharpe(r)
    assert math.isfinite(s)

    so = sortino(r)
    assert math.isfinite(so)

    hr = hit_rate(r)
    assert 0.0 <= hr <= 1.0


# ---------------------------------------------------------------------------
# Test 5: perfect-foresight weight beats buy-and-hold
# ---------------------------------------------------------------------------


def test_perfect_foresight_beats_buy_and_hold(synthetic_prices: pd.DataFrame) -> None:
    """A cheating weight that knows the regimes should beat buy-and-hold.

    This proves the P&L engine rewards good signals, not that the HMM is good.
    """
    px = synthetic_prices["adj_close"].astype(float)
    asset = px.pct_change().dropna()

    n = len(asset)
    # Synthetic prices: days 0–499 bull, 500–999 bear, 1000–1499 sideways
    # The first day is dropped by pct_change, so indices shift by 1.
    weights_arr = np.empty(n)
    weights_arr[:499] = 1.0  # bull
    weights_arr[499:999] = 0.0  # bear
    weights_arr[999:] = 0.5  # sideways
    cheating_w = pd.Series(weights_arr, index=asset.index)

    strat_ret, _ = compute_strategy_returns(asset, cheating_w, cost_bps=0.0)
    bh_ret = asset.copy()

    # Skip first day (w_exec=0)
    assert sharpe(strat_ret.iloc[1:]) > sharpe(bh_ret.iloc[1:])


# ---------------------------------------------------------------------------
# Test 6: block bootstrap returns valid CI and p-value
# ---------------------------------------------------------------------------


def test_bootstrap_returns_ci_and_pvalue(synthetic_returns: pd.Series) -> None:
    r = np.expm1(synthetic_returns)
    # Split in half: strat slightly better than bench
    strat = r + 0.0001
    bench = r - 0.0001

    result = block_bootstrap_sharpe_diff(strat, bench, block=21, n_boot=200, seed=42)

    assert math.isfinite(result["point_estimate"])
    assert math.isfinite(result["ci_lo"])
    assert math.isfinite(result["ci_hi"])
    assert result["ci_lo"] <= result["point_estimate"] <= result["ci_hi"]
    assert 0.0 <= result["p_value"] <= 1.0


# ---------------------------------------------------------------------------
# Test 7: full run_backtest on synthetic data
# ---------------------------------------------------------------------------


def test_walkforward_runs_on_synthetic(synthetic_prices: pd.DataFrame) -> None:
    """run_backtest completes on synthetic data; curves have expected shape."""
    curves = run_backtest(
        prices=synthetic_prices,
        ticker="SYNTH",
        initial_train_days=300,
        rebalance_days=60,
        cost_bps=5.0,
    )

    expected_cols = {
        "asset_ret",
        "strat_ret",
        "bh_ret",
        "naive_ret",
        "weight",
        "weight_exec",
        "regime",
    }
    assert expected_cols.issubset(set(curves.columns))

    # No NaNs in return columns after burn-in
    assert curves["strat_ret"].notna().all(), "strat_ret has NaNs"
    assert curves["bh_ret"].notna().all(), "bh_ret has NaNs"
    assert curves["naive_ret"].notna().all(), "naive_ret has NaNs"

    # At least some data after burn-in
    assert len(curves) > 100

    # regime_conditional_stats runs without error on the output
    regime_df = regime_conditional_stats(curves["regime"], curves["asset_ret"])
    assert len(regime_df) > 0
