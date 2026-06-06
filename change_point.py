"""Change-point detection: PELT (batch) and BOCPD (online).

PELT finds optimal segmentation of the full history minimizing cost +
penalty*n_changes. Fast, exact, needs tuning of the penalty.

BOCPD (Bayesian Online Change Point Detection, Adams & MacKay 2007) estimates
p(run_length=r | x_{1:t}) online. At each timestep it outputs the posterior
probability of a change point. Suited for streaming regime-break alerts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import ruptures as rpt

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# PELT                                                                        #
# --------------------------------------------------------------------------- #


@dataclass
class ChangePointResult:
    change_points: list[int]              # positional indices in input
    change_point_dates: list[str]         # iso date strings
    n_segments: int
    segment_means: list[float]
    segment_vols: list[float]


def detect_pelt(
    series: pd.DataFrame | pd.Series,
    model: str | None = None,
    min_size: int | None = None,
    penalty: float | None = None,
) -> ChangePointResult:
    """PELT change point detection via `ruptures`.

    `series` can be univariate or multivariate (columns = features).
    Indices in `change_points` are row positions; `change_point_dates` is the
    corresponding index values if `series.index` is DatetimeIndex.
    """
    model = model or cfg("models.change_point.pelt.model", "rbf")
    min_size = min_size or cfg("models.change_point.pelt.min_size", 21)
    penalty = penalty if penalty is not None else cfg(
        "models.change_point.pelt.penalty", 10
    )

    if isinstance(series, pd.Series):
        X = series.values.reshape(-1, 1)
        idx = series.index
    else:
        X = series.values
        idx = series.index

    if len(X) < 2 * min_size:
        log.warning("pelt_insufficient_data", n=len(X), min_size=min_size)
        return ChangePointResult([], [], 1, [], [])

    algo = rpt.Pelt(model=model, min_size=min_size).fit(X)
    # ruptures returns 1-based end indices, last always = len(X)
    cps = algo.predict(pen=penalty)
    # Drop final len(X) sentinel
    cps = [c for c in cps if c < len(X)]

    dates = [str(idx[c]) if hasattr(idx[c], "isoformat") else str(idx[c]) for c in cps]

    # Compute per-segment stats (on first column if multivariate)
    boundaries = [0] + cps + [len(X)]
    col = X[:, 0]
    means, vols = [], []
    for s, e in zip(boundaries[:-1], boundaries[1:], strict=False):
        seg = col[s:e]
        if len(seg) == 0:
            continue
        means.append(float(np.mean(seg)))
        vols.append(float(np.std(seg)))

    log.info("pelt_done", n_change_points=len(cps), n_segments=len(means))
    return ChangePointResult(
        change_points=cps,
        change_point_dates=dates,
        n_segments=len(means),
        segment_means=means,
        segment_vols=vols,
    )


# --------------------------------------------------------------------------- #
# BOCPD                                                                       #
# --------------------------------------------------------------------------- #


class BOCPDetector:
    """Bayesian Online Change Point Detection with Normal-Gamma conjugate prior.

    At each call to `update(x)` it refreshes the run-length posterior and
    returns p(change point at this step).
    """

    def __init__(
        self,
        hazard: float | None = None,
        mu0: float | None = None,
        kappa0: float | None = None,
        alpha0: float | None = None,
        beta0: float | None = None,
    ):
        self.hazard = hazard or cfg("models.change_point.bocpd.hazard", 250)
        self.mu0 = mu0 if mu0 is not None else cfg("models.change_point.bocpd.mu0", 0.0)
        self.kappa0 = kappa0 or cfg("models.change_point.bocpd.kappa0", 1.0)
        self.alpha0 = alpha0 or cfg("models.change_point.bocpd.alpha0", 1.0)
        self.beta0 = beta0 or cfg("models.change_point.bocpd.beta0", 1.0)
        self._reset()

    def _reset(self) -> None:
        # Sufficient statistics for each possible run length
        self.mu = np.array([self.mu0])
        self.kappa = np.array([self.kappa0])
        self.alpha = np.array([self.alpha0])
        self.beta = np.array([self.beta0])
        self.run_len_probs = np.array([1.0])

    def _hazard_fn(self, r: int) -> float:
        # Constant hazard -> geometric prior on run length
        return 1.0 / self.hazard

    def _predictive_prob(self, x: float) -> np.ndarray:
        # Student-t predictive for Normal-Gamma conjugate
        # df = 2*alpha, scale = beta*(kappa+1)/(alpha*kappa)
        df = 2 * self.alpha
        scale2 = self.beta * (self.kappa + 1) / (self.alpha * self.kappa)
        # log pdf of Student-t
        from scipy.special import gammaln  # local import to keep module light

        z = (x - self.mu) / np.sqrt(scale2)
        log_pdf = (
            gammaln((df + 1) / 2)
            - gammaln(df / 2)
            - 0.5 * np.log(df * np.pi * scale2)
            - ((df + 1) / 2) * np.log(1 + (z**2) / df)
        )
        return np.exp(log_pdf)

    def update(self, x: float) -> float:
        """Ingest one observation. Returns p(change point now)."""
        pred = self._predictive_prob(x)
        H = self._hazard_fn(0)  # constant hazard

        # Growth probabilities (r -> r+1)
        growth_probs = self.run_len_probs * pred * (1 - H)
        # Change point probability (r -> 0)
        cp_prob = float((self.run_len_probs * pred * H).sum())

        # New run length distribution
        new_probs = np.concatenate([[cp_prob], growth_probs])
        total = new_probs.sum()
        if total > 0:
            new_probs /= total

        # Update sufficient statistics (prepend prior for r=0)
        new_kappa = np.concatenate([[self.kappa0], self.kappa + 1])
        new_alpha = np.concatenate([[self.alpha0], self.alpha + 0.5])
        new_beta = np.concatenate(
            [
                [self.beta0],
                self.beta + (self.kappa * (x - self.mu) ** 2) / (2 * (self.kappa + 1)),
            ]
        )
        new_mu = np.concatenate(
            [[self.mu0], (self.kappa * self.mu + x) / (self.kappa + 1)]
        )

        self.mu, self.kappa, self.alpha, self.beta = new_mu, new_kappa, new_alpha, new_beta
        self.run_len_probs = new_probs
        return cp_prob

    def run_series(self, x: pd.Series) -> pd.Series:
        """Apply BOCPD to a full series — useful for backfill / visualization."""
        self._reset()
        probs = [self.update(float(v)) for v in x.values]
        return pd.Series(probs, index=x.index, name="cp_prob")
