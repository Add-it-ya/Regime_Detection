"""Prometheus custom metrics for the regime API.

Default HTTP metrics (request counts, latency histograms) are handled by
prometheus_fastapi_instrumentator. Below are domain metrics — regime labels,
VaR values per ticker, model freshness.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Current regime state per ticker — labeled gauge lets Grafana pivot by ticker
REGIME_STATE = Gauge(
    "regime_current_state",
    "Current HMM state index per ticker (0-3)",
    ["ticker", "label"],
)

REGIME_CONFIDENCE = Gauge(
    "regime_current_confidence",
    "Posterior probability of currently predicted regime",
    ["ticker"],
)

REGIME_PROBABILITY = Gauge(
    "regime_probability",
    "Posterior probability of each regime",
    ["ticker", "regime"],
)

VAR_GAUGE = Gauge(
    "risk_var",
    "Value-at-Risk (as positive loss fraction)",
    ["ticker", "method", "confidence"],
)

CVAR_GAUGE = Gauge(
    "risk_cvar",
    "Conditional VaR / Expected Shortfall",
    ["ticker", "method", "confidence"],
)

PRICE_GAUGE = Gauge(
    "market_last_price",
    "Latest close price per ticker",
    ["ticker"],
)

REGIME_TRANSITIONS = Counter(
    "regime_transitions_total",
    "Regime transitions observed since API start",
    ["ticker", "from_regime", "to_regime"],
)

MODEL_AGE_SECONDS = Gauge(
    "regime_model_age_seconds",
    "Age of loaded model bundle in seconds (trained_at - now)",
    ["ticker"],
)

RETRAIN_JOBS = Counter(
    "retrain_jobs_total",
    "Number of retraining jobs triggered",
    ["trigger", "status"],
)

PREDICTION_LATENCY = Histogram(
    "regime_prediction_latency_seconds",
    "Latency of regime prediction (including data fetch)",
    ["ticker"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

REGIME_AGREEMENT = Gauge(
    "regime_hmm_gmm_agreement",
    "1 if HMM and GMM agree on regime, else 0",
    ["ticker"],
)

CHANGE_POINT_PROB = Gauge(
    "regime_change_point_probability",
    "Latest BOCPD change-point probability",
    ["ticker"],
)
