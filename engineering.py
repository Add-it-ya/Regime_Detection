"""Rolling feature engineering for regime detection.

All features are computed from log returns so they're comparable across assets
and stationary-ish. Features produced:

- ret_1d, ret_5d, ret_21d: returns over windows
- vol_5d, vol_21d, vol_63d: annualized realized vol
- mom_21d, mom_63d, mom_126d: lookback return (momentum)
- drawdown: current drawdown from trailing 252d peak
- skew_21d, kurt_21d: higher moments
- vol_of_vol_21d: stability of volatility (regime marker)
- corr_benchmark_63d: rolling correlation vs benchmark (if provided)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)

TRADING_DAYS = 252


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1))


def rolling_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Annualized realized volatility."""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def momentum(prices: pd.Series, window: int) -> pd.Series:
    """Lookback return over window — log-based for additivity."""
    return np.log(prices / prices.shift(window))


def drawdown(prices: pd.Series, window: int = TRADING_DAYS) -> pd.Series:
    """Drawdown from trailing peak over `window` days."""
    roll_max = prices.rolling(window, min_periods=1).max()
    return prices / roll_max - 1.0


def vol_of_vol(returns: pd.Series, window: int) -> pd.Series:
    """Std of rolling vol — captures vol-regime instability."""
    vol = returns.rolling(window).std()
    return vol.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rolling_correlation(
    returns_a: pd.Series, returns_b: pd.Series, window: int
) -> pd.Series:
    aligned_a, aligned_b = returns_a.align(returns_b, join="inner")
    return aligned_a.rolling(window).corr(aligned_b)


def build_features(
    prices: pd.DataFrame,
    ticker: str,
    benchmark_prices: pd.Series | None = None,
) -> pd.DataFrame:
    """Build the full feature matrix for a single ticker.

    Parameters
    ----------
    prices : DataFrame with OHLCV (lowercase). Uses 'adj_close' if present.
    ticker : symbol (for logging / column naming).
    benchmark_prices : optional reference series for rolling correlation.

    Returns
    -------
    DataFrame indexed by date with engineered features, NaN rows dropped.
    """
    price_col = "adj_close" if "adj_close" in prices.columns else "close"
    px = prices[price_col].astype(float)
    rets = log_returns(px)

    vol_wins = cfg("features.vol_windows", [5, 21, 63])
    mom_wins = cfg("features.momentum_windows", [21, 63, 126])
    corr_win = cfg("features.correlation_window", 63)

    feats: dict[str, pd.Series] = {
        "ret_1d": rets,
        "ret_5d": rets.rolling(5).sum(),
        "ret_21d": rets.rolling(21).sum(),
    }
    for w in vol_wins:
        feats[f"vol_{w}d"] = rolling_volatility(rets, w)
    for w in mom_wins:
        feats[f"mom_{w}d"] = momentum(px, w)

    feats["drawdown"] = drawdown(px)
    feats["skew_21d"] = rets.rolling(21).skew()
    feats["kurt_21d"] = rets.rolling(21).kurt()
    feats["vol_of_vol_21d"] = vol_of_vol(rets, 21)

    if benchmark_prices is not None and ticker.upper() != cfg("data.benchmark", "SPY"):
        bench_rets = log_returns(benchmark_prices)
        feats[f"corr_bench_{corr_win}d"] = rolling_correlation(rets, bench_rets, corr_win)

    df = pd.DataFrame(feats).dropna()
    log.debug("features_built", ticker=ticker, n_rows=len(df), n_cols=df.shape[1])
    return df


def select_model_features(df: pd.DataFrame, for_model: str = "hmm") -> pd.DataFrame:
    """Select compact feature subset for a specific model.

    HMM/GMM benefit from low-dim inputs (curse of dim on covariance matrices).
    """
    if for_model in {"hmm", "gmm"}:
        cols = ["ret_5d", "vol_21d", "mom_63d", "drawdown"]
    elif for_model == "change_point":
        cols = ["ret_5d", "vol_21d"]
    else:
        return df
    available = [c for c in cols if c in df.columns]
    return df[available].copy()


def zscore_normalize(df: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """Rolling z-score normalization. Fixes scale drift over long histories."""
    window = window or cfg("features.zscore_window", 252)
    mu = df.rolling(window, min_periods=window // 2).mean()
    sigma = df.rolling(window, min_periods=window // 2).std().replace(0, np.nan)
    return ((df - mu) / sigma).dropna()
