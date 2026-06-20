"""Pure performance-metric functions. No I/O, no plotting.

All functions accept pd.Series of arithmetic daily returns.
"""

from __future__ import annotations

import math

import pandas as pd

TRADING_DAYS = 252


def cagr(r: pd.Series) -> float:
    """Geometric CAGR: prod(1+r)^(252/n) - 1."""
    clean = r.dropna()
    n = len(clean)
    if n == 0:
        return float("nan")
    total = float((1.0 + clean).prod())
    if total <= 0.0:
        return float("nan")
    return total ** (TRADING_DAYS / n) - 1.0


def ann_return(r: pd.Series) -> float:
    """Alias for cagr."""
    return cagr(r)


def ann_vol(r: pd.Series) -> float:
    clean = r.dropna()
    if len(clean) < 2:
        return float("nan")
    return float(clean.std(ddof=1)) * math.sqrt(TRADING_DAYS)


def sharpe(r: pd.Series, rf_annual: float = 0.0) -> float:
    vol = ann_vol(r)
    if not math.isfinite(vol) or vol == 0.0:
        return float("nan")
    return (ann_return(r) - rf_annual) / vol


def sortino(r: pd.Series, rf_annual: float = 0.0) -> float:
    """Sortino ratio; target return = 0."""
    clean = r.dropna()
    if len(clean) == 0:
        return float("nan")
    neg = clean[clean < 0]
    if len(neg) == 0:
        return float("nan")
    downside_dev = math.sqrt(float((neg**2).mean())) * math.sqrt(TRADING_DAYS)
    if downside_dev == 0.0:
        return float("nan")
    return (ann_return(clean) - rf_annual) / downside_dev


def max_drawdown(r: pd.Series) -> float:
    """Maximum drawdown (negative value)."""
    clean = r.dropna()
    if len(clean) == 0:
        return float("nan")
    equity = (1.0 + clean).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    if not math.isfinite(mdd) or mdd == 0.0:
        return float("nan")
    return ann_return(r) / abs(mdd)


def hit_rate(r: pd.Series) -> float:
    clean = r.dropna()
    if len(clean) == 0:
        return float("nan")
    return float((clean > 0).mean())


def turnover_annualized(w_exec: pd.Series) -> float:
    """Mean absolute daily weight change, annualized."""
    return float(w_exec.diff().abs().mean() * TRADING_DAYS)


def summary(r: pd.Series, name: str, rf_annual: float = 0.0) -> dict:
    """Bundle all metrics into a dict for one strategy."""
    idx = r.index
    start = str(idx[0].date()) if len(idx) > 0 and hasattr(idx[0], "date") else str(idx[0])
    end = str(idx[-1].date()) if len(idx) > 0 and hasattr(idx[-1], "date") else str(idx[-1])
    return {
        "name": name,
        "n_obs": int(r.notna().sum()),
        "start": start,
        "end": end,
        "cagr": cagr(r),
        "ann_vol": ann_vol(r),
        "sharpe": sharpe(r, rf_annual),
        "sortino": sortino(r, rf_annual),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar(r),
        "hit_rate": hit_rate(r),
    }
