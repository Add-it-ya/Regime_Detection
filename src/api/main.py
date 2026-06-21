"""FastAPI service: regime classification + risk API.

Endpoints
---------
GET  /health                       Service status
GET  /regime/{ticker}              Current regime
GET  /regime/{ticker}/history      Historical regime timeline
GET  /regime/{ticker}/changepoints BOCPD change-point probabilities
GET  /regime/{ticker}/transitions  Transition probability matrix
GET  /risk/{ticker}                VaR / CVaR (incl. regime-conditional)
POST /models/retrain               Trigger retraining (token required)
GET  /models/available             List tickers with trained models
GET  /metrics                      Prometheus metrics
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from src.api import metrics as m  # noqa: F401  (registers gauges at import)
from src.api.schemas import (
    ChangePointResponse,
    HealthResponse,
    RegimeHistoryResponse,
    RegimeResponse,
    RetrainRequest,
    RetrainResponse,
    RiskResponse,
    TransitionMatrixResponse,
)
from src.api.service import RegimeService
from src.models.registry import get_registry
from src.utils.config import get as cfg
from src.utils.logging import configure_logging, get_logger

configure_logging()
log = get_logger(__name__)

VERSION = "1.0.0"
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("api_starting", version=VERSION)
    yield
    log.info("api_stopping")


app = FastAPI(
    title="Regime Detection API",
    description=(
        "Real-time market regime classification (HMM) and risk metrics "
        "(VaR, CVaR, regime-conditional) for equities and ETFs."
    ),
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg("api.cors_origins", ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus HTTP metrics at /metrics
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

# Service singleton
_service: RegimeService | None = None


def get_service() -> RegimeService:
    global _service
    if _service is None:
        _service = RegimeService()
    return _service


def verify_retrain_token(x_api_token: Annotated[str | None, Header()] = None) -> None:
    env_var = cfg("api.retrain_token_env", "RETRAIN_API_TOKEN")
    expected = os.getenv(env_var)
    if not expected:
        # No token configured — endpoint is open (dev mode). Log loudly.
        log.warning("retrain_token_not_configured")
        return
    if x_api_token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Token")


# --------------------------------------------------------------------------- #
# Routes                                                                       #
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    reg = get_registry()
    available = reg.list_available()
    return HealthResponse(
        status="ok" if available else "degraded",
        version=VERSION,
        models_loaded=available,
        uptime_seconds=time.time() - START_TIME,
    )


@app.get("/models/available", tags=["system"])
def list_models():
    return {"tickers": get_registry().list_available()}


@app.get(
    "/regime/{ticker}",
    response_model=RegimeResponse,
    tags=["regime"],
    summary="Current regime classification",
)
def get_regime(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    service: Annotated[RegimeService, Depends(get_service)],
) -> RegimeResponse:
    try:
        result = service.classify_current(ticker)
        return RegimeResponse(**result)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No trained model for {ticker.upper()}. Available: "
            f"{get_registry().list_available()}",
        ) from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("regime_classify_failed", ticker=ticker)
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}") from e


@app.get(
    "/regime/{ticker}/history",
    response_model=RegimeHistoryResponse,
    tags=["regime"],
    summary="Historical regime timeline",
)
def get_regime_history(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    service: Annotated[RegimeService, Depends(get_service)],
    days: Annotated[int, Query(ge=30, le=3650)] = 365,
) -> RegimeHistoryResponse:
    try:
        return RegimeHistoryResponse(**service.regime_history(ticker, days=days))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No model for {ticker.upper()}") from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("regime_history_failed", ticker=ticker)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get(
    "/regime/{ticker}/changepoints",
    response_model=ChangePointResponse,
    tags=["regime"],
    summary="BOCPD change-point probabilities",
)
def get_change_points(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    service: Annotated[RegimeService, Depends(get_service)],
    days: Annotated[int, Query(ge=30, le=3650)] = 365,
) -> ChangePointResponse:
    try:
        return ChangePointResponse(**service.change_points(ticker, days=days))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No model for {ticker.upper()}") from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("changepoints_failed", ticker=ticker)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get(
    "/regime/{ticker}/transitions",
    response_model=TransitionMatrixResponse,
    tags=["regime"],
)
def get_transitions(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    service: Annotated[RegimeService, Depends(get_service)],
) -> TransitionMatrixResponse:
    try:
        return TransitionMatrixResponse(**service.transition_matrix(ticker))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No model for {ticker.upper()}") from None


@app.get(
    "/risk/{ticker}",
    response_model=RiskResponse,
    tags=["risk"],
    summary="VaR / CVaR risk estimates",
)
def get_risk(
    ticker: Annotated[str, Path(min_length=1, max_length=10)],
    service: Annotated[RegimeService, Depends(get_service)],
    confidence: Annotated[float, Query(gt=0.5, lt=1.0)] = 0.95,
    horizon_days: Annotated[int, Query(ge=1, le=252)] = 1,
) -> RiskResponse:
    try:
        return RiskResponse(
            **service.risk_estimate(ticker, confidence=confidence, horizon_days=horizon_days)
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No model for {ticker.upper()}") from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("risk_compute_failed", ticker=ticker)
        raise HTTPException(status_code=500, detail=str(e)) from e


def _run_training_job(tickers: list[str], lookback_years: int, register: bool):
    """Background retraining job — invoked via POST /models/retrain."""
    cmd = [
        "python",
        "-m",
        "src.models.train",
        "--tickers",
        ",".join(tickers),
        "--lookback-years",
        str(lookback_years),
    ]
    if register:
        cmd.append("--register")
    log.info("retrain_job_starting", cmd=cmd)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            log.info("retrain_job_ok")
            m.RETRAIN_JOBS.labels(trigger="api", status="success").inc()
            # Invalidate cached models so new bundles are picked up
            get_registry().invalidate()
        else:
            log.error("retrain_job_failed", stderr=result.stderr[-2000:])
            m.RETRAIN_JOBS.labels(trigger="api", status="failed").inc()
    except Exception:  # noqa: BLE001
        log.exception("retrain_job_exception")
        m.RETRAIN_JOBS.labels(trigger="api", status="exception").inc()


@app.post(
    "/models/retrain",
    response_model=RetrainResponse,
    tags=["models"],
    dependencies=[Depends(verify_retrain_token)],
)
def trigger_retrain(
    req: RetrainRequest,
    background_tasks: BackgroundTasks,
) -> RetrainResponse:
    tickers = req.tickers or cfg("data.default_tickers", ["SPY"])
    lookback = req.lookback_years or cfg("data.lookback_years", 10)
    job_id = f"retrain-{uuid.uuid4().hex[:12]}"

    background_tasks.add_task(_run_training_job, tickers, lookback, req.register_model)

    return RetrainResponse(
        accepted=True,
        message="Retraining job scheduled",
        tickers=tickers,
        job_id=job_id,
    )


@app.post(
    "/models/reload",
    tags=["models"],
    dependencies=[Depends(verify_retrain_token)],
    summary="Invalidate the model cache so freshly trained bundles are picked up",
)
def reload_models():
    """Drop cached model bundles. Use after an out-of-band training run has written
    new bundles to the shared models directory (e.g. from CI)."""
    reg = get_registry()
    reg.invalidate()
    available = reg.list_available()
    log.info("models_reloaded", available=available)
    return {"reloaded": True, "models_available": available}
