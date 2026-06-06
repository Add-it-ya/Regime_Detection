"""Hidden Markov Model for regime detection.

Wraps hmmlearn's GaussianHMM with:
- Automatic regime labeling (bull/bear/high_vol/sideways) from state statistics
- Model fit metrics (AIC, BIC, log-likelihood)
- Prediction with filtering probabilities
- Transition matrix access for strategy signals
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class RegimeStats:
    state: int
    mean_return: float  # avg of ret_5d feature for the state
    mean_vol: float     # avg of vol_21d feature
    label: str = ""
    n_observations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "label": self.label,
            "mean_return": self.mean_return,
            "mean_vol": self.mean_vol,
            "n_observations": self.n_observations,
        }


@dataclass
class FitMetrics:
    log_likelihood: float
    aic: float
    bic: float
    n_params: int
    n_observations: int
    converged: bool
    n_iter_used: int = 0
    transition_matrix: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_likelihood": self.log_likelihood,
            "aic": self.aic,
            "bic": self.bic,
            "n_params": self.n_params,
            "n_observations": self.n_observations,
            "converged": self.converged,
            "n_iter_used": self.n_iter_used,
        }


class HMMRegimeDetector:
    """Gaussian HMM regime detector with semantic labeling."""

    def __init__(
        self,
        n_states: int | None = None,
        covariance_type: str | None = None,
        n_iter: int | None = None,
        tol: float | None = None,
        random_state: int | None = None,
    ):
        self.n_states = n_states or cfg("models.hmm.n_states", 4)
        self.covariance_type = covariance_type or cfg("models.hmm.covariance_type", "full")
        self.n_iter = n_iter or cfg("models.hmm.n_iter", 200)
        self.tol = tol if tol is not None else cfg("models.hmm.tol", 1e-3)
        self.random_state = (
            random_state if random_state is not None else cfg("models.hmm.random_state", 42)
        )

        self.model: GaussianHMM | None = None
        self.feature_names: list[str] = []
        self.regime_stats: list[RegimeStats] = []
        self.metrics: FitMetrics | None = None
        self._state_to_label: dict[int, str] = {}

    # ---- fit / predict ----------------------------------------------------

    def fit(self, features: pd.DataFrame) -> "HMMRegimeDetector":
        """Fit HMM. Features should be pre-normalized (z-scored)."""
        if features.empty:
            raise ValueError("Empty feature frame")
        X = features.values
        self.feature_names = list(features.columns)

        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            tol=self.tol,
            random_state=self.random_state,
            init_params="stmc",
        )
        self.model.fit(X)
        log.info(
            "hmm_fitted",
            n_states=self.n_states,
            converged=self.model.monitor_.converged,
            iter=self.model.monitor_.iter,
        )

        states = self.model.predict(X)
        self._compute_regime_stats(features, states)
        self._label_regimes()
        self._compute_metrics(X)
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict regime labels + posterior probs.

        Returns DataFrame with columns: state, label, prob_0..prob_N-1
        """
        self._check_fitted()
        X = features[self.feature_names].values
        states = self.model.predict(X)
        probs = self.model.predict_proba(X)
        labels = [self._state_to_label.get(int(s), f"state_{s}") for s in states]

        out = pd.DataFrame(
            {"state": states, "label": labels},
            index=features.index,
        )
        for i in range(self.n_states):
            out[f"prob_{self._state_to_label.get(i, f'state_{i}')}"] = probs[:, i]
        return out

    def predict_latest(self, features: pd.DataFrame) -> dict[str, Any]:
        """Predict regime for the most recent observation."""
        preds = self.predict(features)
        last = preds.iloc[-1]
        return {
            "date": str(preds.index[-1].date())
            if hasattr(preds.index[-1], "date")
            else str(preds.index[-1]),
            "state": int(last["state"]),
            "label": last["label"],
            "probabilities": {
                k.replace("prob_", ""): float(last[k])
                for k in preds.columns
                if k.startswith("prob_")
            },
        }

    # ---- internals --------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("Model not fitted — call .fit() first")

    def _compute_regime_stats(self, features: pd.DataFrame, states: np.ndarray) -> None:
        stats: list[RegimeStats] = []
        # Features are z-scored, so "mean return" here is relative. We also need
        # raw ret_5d / vol_21d columns if present for interpretable labeling.
        ret_col = "ret_5d" if "ret_5d" in features.columns else features.columns[0]
        vol_col = "vol_21d" if "vol_21d" in features.columns else features.columns[-1]
        for s in range(self.n_states):
            mask = states == s
            if not mask.any():
                stats.append(RegimeStats(state=s, mean_return=0.0, mean_vol=0.0))
                continue
            stats.append(
                RegimeStats(
                    state=s,
                    mean_return=float(features.loc[mask, ret_col].mean()),
                    mean_vol=float(features.loc[mask, vol_col].mean()),
                    n_observations=int(mask.sum()),
                )
            )
        self.regime_stats = stats

    def _label_regimes(self) -> None:
        """Map numeric states to bull/bear/high_vol/sideways by ranking stats.

        Heuristic (on z-scored features):
        - high_vol   -> highest mean_vol
        - bull       -> highest mean_return among remaining
        - bear       -> lowest mean_return among remaining
        - sideways   -> the leftover
        For n_states != 4 we fall back to sorting by mean_return.
        """
        stats = self.regime_stats
        if self.n_states == 4 and len(stats) == 4:
            # Pick high_vol first
            high_vol = max(stats, key=lambda s: s.mean_vol)
            high_vol.label = "high_vol"
            remaining = [s for s in stats if s is not high_vol]
            bull = max(remaining, key=lambda s: s.mean_return)
            bull.label = "bull"
            bear = min(remaining, key=lambda s: s.mean_return)
            # guard: if bear == bull (degenerate), pick next
            if bear is bull:
                bear = [s for s in remaining if s is not bull][0]
            bear.label = "bear"
            for s in stats:
                if not s.label:
                    s.label = "sideways"
        else:
            # Generic: rank by mean_return
            ordered = sorted(stats, key=lambda s: s.mean_return)
            labels = cfg("regimes.labels", [f"state_{i}" for i in range(self.n_states)])
            for rank, s in enumerate(ordered):
                s.label = labels[rank] if rank < len(labels) else f"state_{s.state}"

        self._state_to_label = {s.state: s.label for s in stats}
        log.info(
            "regimes_labeled",
            mapping={s.state: s.label for s in stats},
        )

    def _compute_metrics(self, X: np.ndarray) -> None:
        ll = float(self.model.score(X))
        n_obs, n_feat = X.shape
        # Parameter count for Gaussian HMM with full covariance:
        # (N-1) initial + N*(N-1) transition + N*n_feat means
        # + N * n_feat*(n_feat+1)/2 covariances (full)
        N = self.n_states
        n_params = (N - 1) + N * (N - 1) + N * n_feat + N * n_feat * (n_feat + 1) // 2
        aic = 2 * n_params - 2 * ll
        bic = n_params * np.log(n_obs) - 2 * ll
        self.metrics = FitMetrics(
            log_likelihood=ll,
            aic=float(aic),
            bic=float(bic),
            n_params=int(n_params),
            n_observations=int(n_obs),
            converged=bool(self.model.monitor_.converged),
            n_iter_used=int(self.model.monitor_.iter),
            transition_matrix=self.model.transmat_.tolist(),
        )

    # ---- accessors --------------------------------------------------------

    def transition_matrix(self) -> np.ndarray:
        self._check_fitted()
        return self.model.transmat_.copy()

    def regime_summary(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.regime_stats])

    def get_metrics(self) -> dict[str, Any]:
        if self.metrics is None:
            return {}
        return self.metrics.to_dict()
