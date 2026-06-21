"""Gaussian Mixture Model regime detector.

GMM is a non-sequential alternative to HMM — it ignores temporal structure and
clusters observations purely on feature-space density. Useful as a baseline and
for comparing regime assignments (agreement = high-confidence regimes).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


class GMMRegimeDetector:
    def __init__(
        self,
        n_components: int | None = None,
        covariance_type: str | None = None,
        max_iter: int | None = None,
        random_state: int | None = None,
    ):
        self.n_components = n_components or cfg("models.gmm.n_components", 4)
        self.covariance_type = covariance_type or cfg("models.gmm.covariance_type", "full")
        self.max_iter = max_iter or cfg("models.gmm.max_iter", 200)
        self.random_state = (
            random_state if random_state is not None else cfg("models.gmm.random_state", 42)
        )
        self.model: GaussianMixture | None = None
        self.feature_names: list[str] = []
        self._state_to_label: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> GMMRegimeDetector:
        if features.empty:
            raise ValueError("Empty feature frame")
        X = features.values
        self.feature_names = list(features.columns)
        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model.fit(X)
        states = self.model.predict(X)
        self._label_regimes(features, states)
        log.info(
            "gmm_fitted",
            aic=float(self.model.aic(X)),
            bic=float(self.model.bic(X)),
            converged=bool(self.model.converged_),
        )
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Fit first")
        X = features[self.feature_names].values
        states = self.model.predict(X)
        probs = self.model.predict_proba(X)
        labels = [self._state_to_label.get(int(s), f"state_{s}") for s in states]
        out = pd.DataFrame({"state": states, "label": labels}, index=features.index)
        for i in range(self.n_components):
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

    def _label_regimes(self, features: pd.DataFrame, states: np.ndarray) -> None:
        ret_col = "ret_5d" if "ret_5d" in features.columns else features.columns[0]
        vol_col = "vol_21d" if "vol_21d" in features.columns else features.columns[-1]
        stats = []
        for s in range(self.n_components):
            mask = states == s
            if not mask.any():
                stats.append({"state": s, "ret": 0.0, "vol": 0.0})
                continue
            stats.append(
                {
                    "state": s,
                    "ret": float(features.loc[mask, ret_col].mean()),
                    "vol": float(features.loc[mask, vol_col].mean()),
                }
            )

        if self.n_components == 4:
            hv = max(stats, key=lambda s: s["vol"])
            hv["label"] = "high_vol"
            rem = [s for s in stats if s is not hv]
            bull = max(rem, key=lambda s: s["ret"])
            bull["label"] = "bull"
            bear = min(rem, key=lambda s: s["ret"])
            if bear is bull:
                bear = [s for s in rem if s is not bull][0]
            bear["label"] = "bear"
            for s in stats:
                if "label" not in s:
                    s["label"] = "sideways"
        else:
            labels = cfg("regimes.labels", [])
            for i, s in enumerate(sorted(stats, key=lambda x: x["ret"])):
                s["label"] = labels[i] if i < len(labels) else f"state_{s['state']}"

        self._state_to_label = {s["state"]: s["label"] for s in stats}

    def get_metrics(self, X: np.ndarray | None = None) -> dict[str, Any]:
        if self.model is None:
            return {}
        # Use training data if not provided
        if X is None:
            return {
                "converged": bool(self.model.converged_),
                "n_iter": int(self.model.n_iter_),
                "lower_bound": float(self.model.lower_bound_),
            }
        return {
            "aic": float(self.model.aic(X)),
            "bic": float(self.model.bic(X)),
            "log_likelihood": float(self.model.score(X) * len(X)),
            "converged": bool(self.model.converged_),
        }
