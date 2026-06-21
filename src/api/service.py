"""Regime classification service — loads models, fetches live data, predicts."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.api import metrics as m
from src.data.market import MarketDataLoader
from src.features.engineering import (
    build_features,
    log_returns,
    zscore_normalize,
)
from src.models import risk as risk_module
from src.models.change_point import BOCPDetector
from src.models.registry import get_registry
from src.utils.config import get as cfg
from src.utils.logging import get_logger

log = get_logger(__name__)


class RegimeService:
    def __init__(self):
        self.registry = get_registry()
        self.loader = MarketDataLoader()
        self._last_regime: dict[str, str] = {}

    # ---------------------------------------------------------------------
    # Data prep
    # ---------------------------------------------------------------------

    def _fetch_recent_features(
        self,
        ticker: str,
        days: int = 500,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch recent prices and build features. Returns (raw_prices, features)."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days + 365)  # buffer for rolling windows

        prices = self.loader.fetch(ticker, start=start, end=end, use_cache=True)
        benchmark_ticker = cfg("data.benchmark", "SPY")
        bench_prices = None
        if ticker.upper() != benchmark_ticker:
            try:
                bench_df = self.loader.fetch(benchmark_ticker, start=start, end=end)
                bcol = "adj_close" if "adj_close" in bench_df.columns else "close"
                bench_prices = bench_df[bcol]
            except Exception as e:  # noqa: BLE001
                log.warning("benchmark_fetch_failed", error=str(e))

        feats = build_features(prices, ticker, benchmark_prices=bench_prices)
        return prices, feats

    def _prepare_model_input(
        self, features: pd.DataFrame, feature_columns: list[str]
    ) -> pd.DataFrame:
        """Select columns the trained model expects, z-score normalize."""
        missing = [c for c in feature_columns if c not in features.columns]
        if missing:
            raise ValueError(f"Feature mismatch vs trained model. Missing: {missing}")
        sub = features[feature_columns]
        normalized = zscore_normalize(sub)
        if normalized.empty:
            raise ValueError("Normalized features are empty — not enough history")
        return normalized

    # ---------------------------------------------------------------------
    # Public API methods
    # ---------------------------------------------------------------------

    def classify_current(self, ticker: str) -> dict[str, Any]:
        """Return current regime + probabilities for a ticker."""
        ticker = ticker.upper()
        start = time.perf_counter()

        bundle = self.registry.get(ticker)
        prices, features = self._fetch_recent_features(ticker)
        normalized = self._prepare_model_input(features, bundle["feature_columns"])

        hmm = bundle["hmm"]
        result = hmm.predict_latest(normalized)

        confidence = max(result["probabilities"].values())

        # --- GMM cross-check (ensemble agreement) ---
        gmm = bundle.get("gmm")
        secondary_regime, secondary_source, agreement, agreement_score = None, None, None, None
        if gmm is not None:
            try:
                gmm_latest = gmm.predict_latest(normalized)
                secondary_regime = gmm_latest["label"]
                secondary_source = "gmm"
                agreement = bool(secondary_regime == result["label"])
                agreement_score = float(gmm_latest["probabilities"].get(result["label"], 0.0))
            except Exception as e:  # noqa: BLE001
                log.warning("gmm_crosscheck_failed", ticker=ticker, error=str(e))

        # --- BOCPD change-point alert on recent returns ---
        cp_prob, cp_alert = None, None
        try:
            price_col = "adj_close" if "adj_close" in prices.columns else "close"
            recent_ret = (
                log_returns(prices[price_col]).dropna().tail(cfg("ensemble.bocpd_window", 500))
            )
            det = BOCPDetector()
            cp_series = det.run_series(recent_ret)
            cp_prob = float(cp_series.iloc[-1])
            cp_alert = bool(cp_prob > cfg("ensemble.change_point_alert_threshold", 0.3))
        except Exception as e:  # noqa: BLE001
            log.warning("bocpd_failed", ticker=ticker, error=str(e))

        # Update Prometheus metrics
        m.REGIME_STATE.labels(ticker=ticker, label=result["label"]).set(result["state"])
        m.REGIME_CONFIDENCE.labels(ticker=ticker).set(confidence)
        for regime_name, prob in result["probabilities"].items():
            m.REGIME_PROBABILITY.labels(ticker=ticker, regime=regime_name).set(prob)
        if agreement is not None:
            m.REGIME_AGREEMENT.labels(ticker=ticker).set(1.0 if agreement else 0.0)
        if cp_prob is not None:
            m.CHANGE_POINT_PROB.labels(ticker=ticker).set(cp_prob)

        # Transition tracking
        prev = self._last_regime.get(ticker)
        if prev and prev != result["label"]:
            m.REGIME_TRANSITIONS.labels(
                ticker=ticker, from_regime=prev, to_regime=result["label"]
            ).inc()
            log.info(
                "regime_transition",
                ticker=ticker,
                from_regime=prev,
                to_regime=result["label"],
            )
        self._last_regime[ticker] = result["label"]

        # Model age metric (tolerate both naive and tz-aware stored timestamps)
        trained_at = datetime.fromisoformat(bundle["trained_at"])
        if trained_at.tzinfo is None:
            trained_at = trained_at.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - trained_at).total_seconds()
        m.MODEL_AGE_SECONDS.labels(ticker=ticker).set(age)

        latency = time.perf_counter() - start
        m.PREDICTION_LATENCY.labels(ticker=ticker).observe(latency)

        return {
            "ticker": ticker,
            "date": result["date"],
            "regime": result["label"],
            "state": result["state"],
            "probabilities": result["probabilities"],
            "confidence": confidence,
            "model_trained_at": bundle["trained_at"],
            "secondary_regime": secondary_regime,
            "secondary_source": secondary_source,
            "agreement": agreement,
            "agreement_score": agreement_score,
            "change_point_probability": cp_prob,
            "regime_change_alert": cp_alert,
        }

    def regime_history(
        self,
        ticker: str,
        days: int = 365,
    ) -> dict[str, Any]:
        """Return historical regime timeline for charting."""
        ticker = ticker.upper()
        bundle = self.registry.get(ticker)
        _, features = self._fetch_recent_features(ticker, days=max(days, 500))
        normalized = self._prepare_model_input(features, bundle["feature_columns"])

        # Restrict to last `days` for response
        cutoff = normalized.index.max() - pd.Timedelta(days=days)
        sub = normalized[normalized.index >= cutoff]
        if sub.empty:
            sub = normalized.tail(min(days, len(normalized)))

        preds = bundle["hmm"].predict(sub)
        # Probability of predicted regime
        label_to_col = {c.replace("prob_", ""): c for c in preds.columns if c.startswith("prob_")}
        confidences = [
            float(preds.loc[idx, label_to_col[label]]) if label in label_to_col else float("nan")
            for idx, label in zip(preds.index, preds["label"], strict=False)
        ]

        # Count transitions
        transitions = int((preds["label"].shift() != preds["label"]).sum() - 1)

        timeline = [
            {
                "date": str(idx.date()) if hasattr(idx, "date") else str(idx),
                "regime": row["label"],
                "state": int(row["state"]),
                "confidence": confidences[i],
            }
            for i, (idx, row) in enumerate(preds.iterrows())
        ]

        return {
            "ticker": ticker,
            "start_date": timeline[0]["date"],
            "end_date": timeline[-1]["date"],
            "n_transitions": max(transitions, 0),
            "timeline": timeline,
        }

    def risk_estimate(
        self,
        ticker: str,
        confidence: float | None = None,
        horizon_days: int | None = None,
    ) -> dict[str, Any]:
        """Compute VaR / CVaR with regime conditioning."""
        ticker = ticker.upper()
        bundle = self.registry.get(ticker)

        prices, features = self._fetch_recent_features(ticker)
        price_col = "adj_close" if "adj_close" in prices.columns else "close"
        rets = log_returns(prices[price_col]).dropna()

        # Align return series with regime labels
        normalized = self._prepare_model_input(features, bundle["feature_columns"])
        preds = bundle["hmm"].predict(normalized)
        current_regime = preds["label"].iloc[-1]
        current_conf = float(preds.filter(like="prob_").iloc[-1].max())

        # Align on common dates
        common_idx = rets.index.intersection(preds.index)
        rets_aligned = rets.loc[common_idx]
        labels_aligned = preds.loc[common_idx, "label"]

        estimates = risk_module.compute_all(
            returns=rets_aligned,
            regime_labels=labels_aligned,
            current_regime=current_regime,
            confidence=confidence,
            horizon_days=horizon_days,
        )

        latest_price = float(prices[price_col].iloc[-1])

        # Update metrics
        m.PRICE_GAUGE.labels(ticker=ticker).set(latest_price)
        for method_name, est in estimates.items():
            m.VAR_GAUGE.labels(
                ticker=ticker,
                method=method_name,
                confidence=str(est["confidence"]),
            ).set(est["var"])
            m.CVAR_GAUGE.labels(
                ticker=ticker,
                method=method_name,
                confidence=str(est["confidence"]),
            ).set(est["cvar"])

        return {
            "ticker": ticker,
            "as_of": str(prices.index[-1].date())
            if hasattr(prices.index[-1], "date")
            else str(prices.index[-1]),
            "current_regime": current_regime,
            "current_regime_confidence": current_conf,
            "latest_price": latest_price,
            "estimates": estimates,
        }

    def change_points(self, ticker: str, days: int = 365) -> dict[str, Any]:
        """Recent BOCPD change-point probabilities + flagged dates (prob > threshold)."""
        ticker = ticker.upper()
        # Ensures the ticker has a trained bundle before computing change points.
        self.registry.get(ticker)
        prices, _ = self._fetch_recent_features(ticker, days=max(days, 500))
        price_col = "adj_close" if "adj_close" in prices.columns else "close"
        rets = log_returns(prices[price_col]).dropna()

        cutoff = rets.index.max() - pd.Timedelta(days=days)
        sub = rets[rets.index >= cutoff]
        if sub.empty:
            sub = rets.tail(min(days, len(rets)))

        threshold = cfg("ensemble.change_point_alert_threshold", 0.3)
        det = BOCPDetector()
        cp_series = det.run_series(sub)

        points = [
            {"date": str(idx.date()) if hasattr(idx, "date") else str(idx), "probability": float(p)}
            for idx, p in cp_series.items()
        ]
        flagged = [pt["date"] for pt in points if pt["probability"] > threshold]

        return {
            "ticker": ticker,
            "threshold": threshold,
            "flagged": flagged,
            "points": points,
        }

    def transition_matrix(self, ticker: str) -> dict[str, Any]:
        ticker = ticker.upper()
        bundle = self.registry.get(ticker)
        hmm = bundle["hmm"]
        labels = [hmm._state_to_label.get(i, f"state_{i}") for i in range(hmm.n_states)]
        return {
            "ticker": ticker,
            "labels": labels,
            "matrix": np.array(bundle["transition_matrix"]).tolist(),
            "trained_at": bundle["trained_at"],
        }
