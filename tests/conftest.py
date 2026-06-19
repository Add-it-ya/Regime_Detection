"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """Generate a 3-regime synthetic price series: bull -> bear -> sideways.

    Each regime is ~500 trading days. Returns DataFrame with open/high/low/close/
    adj_close/volume columns (yfinance-style).
    """
    np.random.seed(42)
    regime_specs = [
        # (n_days, drift_per_day, vol_per_day)
        (500, 0.0008, 0.01),  # bull: +20% annual, 16% vol
        (500, -0.0005, 0.025),  # bear: drawdown + high vol
        (500, 0.0001, 0.008),  # sideways: flat + low vol
    ]
    prices = [100.0]
    returns = []
    for n, mu, sigma in regime_specs:
        r = np.random.normal(mu, sigma, n)
        returns.extend(r)
        for ret in r:
            prices.append(prices[-1] * np.exp(ret))

    dates = pd.bdate_range("2018-01-01", periods=len(prices))
    close = np.array(prices)
    return pd.DataFrame(
        {
            "open": close * (1 + np.random.normal(0, 0.001, len(close))),
            "high": close * (1 + np.abs(np.random.normal(0, 0.005, len(close)))),
            "low": close * (1 - np.abs(np.random.normal(0, 0.005, len(close)))),
            "close": close,
            "adj_close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, len(close)),
        },
        index=dates,
    ).rename_axis("date")


@pytest.fixture
def synthetic_returns(synthetic_prices) -> pd.Series:
    """Log returns from the synthetic price fixture."""
    px = synthetic_prices["adj_close"]
    return np.log(px / px.shift(1)).dropna()
