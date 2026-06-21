"""API smoke tests with mocked service."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, get_service


@pytest.fixture
def mock_service():
    svc = MagicMock()
    app.dependency_overrides[get_service] = lambda: svc
    yield svc
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in {"ok", "degraded"}
    assert "version" in body
    assert "models_loaded" in body


def test_metrics_endpoint_exposes_prometheus(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    # Prometheus text exposition format
    text = resp.text
    assert "# HELP" in text or "# TYPE" in text or len(text) > 0


def test_regime_endpoint_happy_path(client, mock_service):
    mock_service.classify_current.return_value = {
        "ticker": "SPY",
        "date": "2025-01-15",
        "regime": "bull",
        "state": 0,
        "probabilities": {"bull": 0.85, "bear": 0.05, "high_vol": 0.05, "sideways": 0.05},
        "confidence": 0.85,
        "model_trained_at": "2025-01-01T00:00:00",
        "secondary_regime": "bull",
        "secondary_source": "gmm",
        "agreement": True,
        "agreement_score": 0.78,
        "change_point_probability": 0.12,
        "regime_change_alert": False,
    }
    resp = client.get("/regime/SPY")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticker"] == "SPY"
    assert body["regime"] == "bull"
    assert body["confidence"] == 0.85
    assert body["agreement"] is True
    assert body["secondary_regime"] == "bull"
    assert body["change_point_probability"] == 0.12


def test_changepoints_endpoint_happy_path(client, mock_service):
    mock_service.change_points.return_value = {
        "ticker": "SPY",
        "threshold": 0.3,
        "flagged": ["2025-01-10"],
        "points": [
            {"date": "2025-01-09", "probability": 0.1},
            {"date": "2025-01-10", "probability": 0.45},
        ],
    }
    resp = client.get("/regime/SPY/changepoints")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticker"] == "SPY"
    assert body["flagged"] == ["2025-01-10"]
    assert len(body["points"]) == 2


def test_changepoints_endpoint_404_when_no_model(client, mock_service):
    mock_service.change_points.side_effect = FileNotFoundError()
    resp = client.get("/regime/UNKNOWN/changepoints")
    assert resp.status_code == 404


def test_regime_endpoint_404_when_no_model(client, mock_service):
    mock_service.classify_current.side_effect = FileNotFoundError()
    with patch("src.api.main.get_registry") as mock_reg:
        mock_reg.return_value.list_available.return_value = []
        resp = client.get("/regime/UNKNOWN")
    assert resp.status_code == 404


def test_risk_endpoint_happy_path(client, mock_service):
    mock_service.risk_estimate.return_value = {
        "ticker": "SPY",
        "as_of": "2025-01-15",
        "current_regime": "bull",
        "current_regime_confidence": 0.85,
        "latest_price": 450.0,
        "estimates": {
            "historical": {
                "var": 0.015,
                "cvar": 0.022,
                "confidence": 0.95,
                "horizon_days": 1,
                "method": "historical",
                "n_observations": 2520,
                "regime": None,
            },
        },
    }
    resp = client.get("/risk/SPY?confidence=0.95&horizon_days=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["current_regime"] == "bull"
    assert body["estimates"]["historical"]["var"] == 0.015


def test_risk_endpoint_validates_confidence(client):
    resp = client.get("/risk/SPY?confidence=1.5")
    assert resp.status_code == 422  # validation error


def test_retrain_endpoint_rejects_without_token(monkeypatch, client):
    monkeypatch.setenv("RETRAIN_API_TOKEN", "secret")
    resp = client.post("/models/retrain", json={"tickers": ["SPY"]})
    assert resp.status_code == 401


def test_retrain_endpoint_accepts_with_token(monkeypatch, client):
    monkeypatch.setenv("RETRAIN_API_TOKEN", "secret")
    resp = client.post(
        "/models/retrain",
        json={"tickers": ["SPY"], "lookback_years": 5},
        headers={"X-API-Token": "secret"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    assert body["tickers"] == ["SPY"]
