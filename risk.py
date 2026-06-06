"""Value-at-Risk and Expected Shortfall.

Three estimators:
- Historical: empirical quantile of returns (non-parametric, fat-tailed)
- Parametric: Gaussian / Student-t assumption, closed form
- Regime-conditional: filter training returns by current regime, then historical VaR

All VaR numbers are returned as POSITIVE LOSSES — i.e. "you could lose this
much or more with probability (1-conf)". CVaR is the mean loss conditional on
exceeding VaR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import get as cfg


@dataclass
class RiskEstimate:
    var: float
    cvar: float
    confidence: float
    horizon_days: int
    method: str
    n_observations: int
    regime: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "var": self.var,
            "cvar": self.cvar,
            "confidence": self.confidence,
            "horizon_days": self.horizon_days,
            "method": self.method,
            "n_observations": self.n_observations,
            "regime": self.regime,
        }


def _validate_returns(returns: pd.Series) -> np.ndarray:
    if returns.empty:
        raise ValueError("No returns provided")
    r = returns.dropna().values
    if len(r) < 30:
        raise ValueError(f"Need at least 30 observations, got {len(r)}")
    return r


def historical_var(
    returns: pd.Series,
    confidence: float | None = None,
    horizon_days: int | None = None,
) -> RiskEstimate:
    """Empirical quantile VaR — no distributional assumption."""
    confidence = confidence or cfg("risk.var_confidence", 0.95)
    horizon_days = horizon_days or cfg("risk.var_horizon_days", 1)
    r = _validate_returns(returns)

    alpha = 1 - confidence
    q = np.quantile(r, alpha)  # left tail — negative for losses
    var = -q * np.sqrt(horizon_days)
    cvar = -r[r <= q].mean() * np.sqrt(horizon_days) if (r <= q).any() else var

    return RiskEstimate(
        var=float(max(var, 0.0)),
        cvar=float(max(cvar, 0.0)),
        confidence=confidence,
        horizon_days=horizon_days,
        method="historical",
        n_observations=len(r),
    )


def parametric_var(
    returns: pd.Series,
    confidence: float | None = None,
    horizon_days: int | None = None,
    distribution: str = "t",
) -> RiskEstimate:
    """Parametric VaR under Gaussian or Student-t."""
    confidence = confidence or cfg("risk.var_confidence", 0.95)
    horizon_days = horizon_days or cfg("risk.var_horizon_days", 1)
    r = _validate_returns(returns)

    alpha = 1 - confidence
    mu = r.mean()
    sigma = r.std(ddof=1)

    if distribution == "normal":
        z = stats.norm.ppf(alpha)
        var = -(mu + z * sigma) * np.sqrt(horizon_days)
        # CVaR for normal: -(mu - sigma * phi(z)/alpha)
        cvar = -(mu - sigma * stats.norm.pdf(z) / alpha) * np.sqrt(horizon_days)
    else:
        # Fit Student-t
        df, loc, scale = stats.t.fit(r)
        z = stats.t.ppf(alpha, df)
        var = -(loc + z * scale) * np.sqrt(horizon_days)
        # CVaR for Student-t (Broda & Hardle 2011)
        num = (df + z**2) / (df - 1) * stats.t.pdf(z, df) / alpha
        cvar = -(loc - scale * num) * np.sqrt(horizon_days)

    return RiskEstimate(
        var=float(max(var, 0.0)),
        cvar=float(max(cvar, 0.0)),
        confidence=confidence,
        horizon_days=horizon_days,
        method=f"parametric_{distribution}",
        n_observations=len(r),
    )


def regime_conditional_var(
    returns: pd.Series,
    regime_labels: pd.Series,
    current_regime: str,
    confidence: float | None = None,
    horizon_days: int | None = None,
) -> RiskEstimate:
    """VaR computed only on returns observed in the same regime as `current_regime`.

    This gives a forward-looking risk estimate that adapts to the market state —
    bull-regime VaR is typically much lower than bear-regime VaR for the same asset.
    """
    confidence = confidence or cfg("risk.var_confidence", 0.95)
    horizon_days = horizon_days or cfg("risk.var_horizon_days", 1)

    aligned_returns, aligned_labels = returns.align(regime_labels, join="inner")
    mask = aligned_labels == current_regime
    if mask.sum() < 30:
        # Fallback to full historical VaR
        est = historical_var(aligned_returns, confidence, horizon_days)
        est.method = "regime_conditional_fallback"
        est.regime = current_regime
        return est

    est = historical_var(aligned_returns[mask], confidence, horizon_days)
    est.method = "regime_conditional"
    est.regime = current_regime
    return est


def compute_all(
    returns: pd.Series,
    regime_labels: pd.Series | None = None,
    current_regime: str | None = None,
    confidence: float | None = None,
    horizon_days: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute all configured VaR methods."""
    methods = cfg("risk.methods", ["historical", "parametric"])
    out: dict[str, dict[str, Any]] = {}
    if "historical" in methods:
        out["historical"] = historical_var(returns, confidence, horizon_days).to_dict()
    if "parametric" in methods:
        out["parametric"] = parametric_var(returns, confidence, horizon_days).to_dict()
    if (
        "regime_conditional" in methods
        and regime_labels is not None
        and current_regime is not None
    ):
        out["regime_conditional"] = regime_conditional_var(
            returns, regime_labels, current_regime, confidence, horizon_days
        ).to_dict()
    return out
