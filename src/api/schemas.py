"""Pydantic schemas for the regime detection API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    models_loaded: list[str]
    uptime_seconds: float


class RegimeProbabilities(BaseModel):
    bull: float = 0.0
    bear: float = 0.0
    high_vol: float = 0.0
    sideways: float = 0.0


class RegimeResponse(BaseModel):
    ticker: str
    date: str
    regime: str = Field(..., description="Current regime label")
    state: int = Field(..., description="Underlying HMM state index")
    probabilities: dict[str, float] = Field(
        ...,
        description="Posterior probability of each regime",
    )
    confidence: float = Field(..., description="Probability of the predicted regime")
    model_trained_at: str
    secondary_regime: str | None = Field(default=None, description="GMM cross-check regime label")
    secondary_source: str | None = Field(default=None, description="Source of secondary_regime")
    agreement: bool | None = Field(
        default=None, description="Whether the GMM cross-check agrees with the HMM label"
    )
    agreement_score: float | None = Field(
        default=None, description="GMM posterior probability on the HMM-chosen label"
    )
    change_point_probability: float | None = Field(
        default=None, description="Latest BOCPD change-point probability"
    )
    regime_change_alert: bool | None = Field(
        default=None, description="True if change_point_probability exceeds the alert threshold"
    )


class RegimeHistoryPoint(BaseModel):
    date: str
    regime: str
    state: int
    confidence: float


class RegimeHistoryResponse(BaseModel):
    ticker: str
    start_date: str
    end_date: str
    n_transitions: int
    timeline: list[RegimeHistoryPoint]


class RiskEstimateModel(BaseModel):
    var: float
    cvar: float
    confidence: float
    horizon_days: int
    method: str
    n_observations: int
    regime: str | None = None


class RiskResponse(BaseModel):
    ticker: str
    as_of: str
    current_regime: str
    current_regime_confidence: float
    latest_price: float
    estimates: dict[str, RiskEstimateModel]


class ChangePoint(BaseModel):
    date: str
    probability: float


class ChangePointResponse(BaseModel):
    ticker: str
    threshold: float
    flagged: list[str]
    points: list[ChangePoint]


class TransitionMatrixResponse(BaseModel):
    ticker: str
    labels: list[str]
    matrix: list[list[float]]
    trained_at: str


class RetrainRequest(BaseModel):
    # `register` is exposed on the wire but renamed internally to avoid shadowing
    # a BaseModel attribute (pydantic warns otherwise).
    model_config = ConfigDict(populate_by_name=True)

    tickers: list[str] | None = None
    lookback_years: int | None = None
    register_model: bool = Field(default=False, alias="register")


class RetrainResponse(BaseModel):
    accepted: bool
    message: str
    tickers: list[str]
    job_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
