"""Tests for feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    build_features,
    drawdown,
    log_returns,
    momentum,
    rolling_volatility,
    select_model_features,
    vol_of_vol,
    zscore_normalize,
)


def test_log_returns_matches_expected():
    prices = pd.Series([100, 110, 99], index=pd.date_range("2020-01-01", periods=3))
    r = log_returns(prices)
    assert pd.isna(r.iloc[0])
    assert r.iloc[1] == pytest.approx(np.log(110 / 100), abs=1e-9)
    assert r.iloc[2] == pytest.approx(np.log(99 / 110), abs=1e-9)


def test_rolling_volatility_is_annualized(synthetic_returns):
    vol = rolling_volatility(synthetic_returns, window=21)
    # Daily stds should be ~0.008–0.025, annualized => 0.13–0.40
    valid = vol.dropna()
    assert (valid > 0.01).all()
    assert (valid < 1.0).all()


def test_momentum_directionally_correct():
    # Monotonic upward price: momentum should be positive
    prices = pd.Series(100 * (1.001 ** np.arange(100)))
    mom = momentum(prices, window=20)
    assert (mom.dropna() > 0).all()


def test_drawdown_at_peak_is_zero():
    prices = pd.Series([100, 105, 110, 108, 100, 110])
    dd = drawdown(prices, window=10)
    # Drawdown at each new peak should be 0
    assert dd.iloc[2] == 0.0  # 110 is the new peak
    # After dip, drawdown is negative
    assert dd.iloc[4] < 0


def test_vol_of_vol_positive(synthetic_returns):
    vov = vol_of_vol(synthetic_returns, window=21).dropna()
    assert (vov >= 0).all()


def test_build_features_has_expected_columns(synthetic_prices):
    feats = build_features(synthetic_prices, ticker="TEST")
    required = {
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "vol_5d",
        "vol_21d",
        "vol_63d",
        "mom_21d",
        "mom_63d",
        "mom_126d",
        "drawdown",
        "skew_21d",
        "kurt_21d",
        "vol_of_vol_21d",
    }
    assert required.issubset(set(feats.columns))
    assert not feats.isna().any().any()


def test_select_model_features_hmm(synthetic_prices):
    feats = build_features(synthetic_prices, ticker="TEST")
    sub = select_model_features(feats, for_model="hmm")
    assert set(sub.columns) == {"ret_5d", "vol_21d", "mom_63d", "drawdown"}


def test_zscore_normalize_centers_data(synthetic_prices):
    feats = build_features(synthetic_prices, ticker="TEST")
    sub = select_model_features(feats, for_model="hmm")
    normed = zscore_normalize(sub)
    # Rolling window, so tail means won't be exactly 0 but should be bounded
    assert not normed.isna().any().any()
    assert normed.abs().max().max() < 10  # sanity
