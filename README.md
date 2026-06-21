# Real-Time Stock Market Regime Detection + Risk Dashboard

Production-grade system for identifying market regimes (bull, bear, high-volatility, sideways) in real-time using HMM, GMM, and change-point detection. Implements the regime-detection and risk techniques used in systematic/quant strategies for regime-aware allocation (see `scripts/eval.py` for an out-of-sample evaluation).

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Data Sources   │────▶│  Feature Engine  │────▶│  Regime Models  │
│ yfinance, FRED  │     │ Vol, Momentum,   │     │  HMM, GMM,      │
│                 │     │ Correlation      │     │  PELT, BOCPD    │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                           │
                                                           ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│    Grafana      │◀────│   Prometheus     │◀────│   FastAPI       │
│   Dashboard     │     │    Metrics       │     │  Risk API       │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                           │
                                ┌──────────────────────────┤
                                ▼                          ▼
                        ┌──────────────┐         ┌─────────────────┐
                        │   MLflow     │         │      DVC        │
                        │  Versioning  │         │  Data Version   │
                        └──────────────┘         └─────────────────┘
```

## Features

- **Regime Detection**: HMM is the primary classifier. GMM serves as an independent cross-check (agreement raises confidence). BOCPD provides an online change-point alert. PELT is used offline during training for structural-break diagnostics.
- **Risk Metrics**: Historical VaR, Parametric VaR, CVaR/Expected Shortfall
- **Real-time API**: FastAPI with `/regime/{ticker}` and `/risk/{ticker}` endpoints
- **MLOps**: MLflow for model versioning, DVC for data, GitHub Actions for retraining
- **Monitoring**: Prometheus metrics + Grafana dashboard (regime timeline + VaR heatmap)
- **Containerized**: Docker Compose stack for full deployment

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train initial models
python -m src.models.train --tickers SPY,QQQ,IWM --lookback-years 10

# Start the API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Full stack with Docker
docker-compose up -d
```

Services:
- FastAPI: http://localhost:8000/docs
- MLflow UI: http://localhost:5000
- Grafana: http://localhost:3000 (admin/admin)
- Prometheus: http://localhost:9090

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health |
| `/regime/{ticker}` | GET | Current regime classification |
| `/risk/{ticker}` | GET | VaR, CVaR, regime-conditional risk |
| `/regime/{ticker}/history` | GET | Historical regime timeline |
| `/regime/{ticker}/changepoints` | GET | BOCPD change-point probabilities |
| `/models/retrain` | POST | Trigger retraining (authenticated) |
| `/metrics` | GET | Prometheus metrics |

## Regime Definitions

| Regime | Characteristics | Typical Strategy |
|--------|-----------------|------------------|
| **Bull** | Positive drift, low-mid vol, positive momentum | Long equity, momentum |
| **Bear** | Negative drift, mid-high vol, negative momentum | Defensive, short, bonds |
| **High-Vol** | Near-zero drift, high vol, unstable correlations | Vol trading, reduce leverage |
| **Sideways** | Near-zero drift, low vol, mean-reverting | Mean-reversion, carry |

## Project Structure

```
regime-detection/
├── src/
│   ├── api/           # FastAPI service
│   ├── data/          # yfinance, FRED loaders
│   ├── features/      # Rolling features, returns
│   ├── models/        # HMM, GMM, change-point
│   └── utils/         # Config, logging
├── configs/           # YAML configs
├── dashboards/        # Grafana JSON
├── docker/            # Dockerfiles, compose
├── .github/workflows/ # CI/CD + retraining
├── tests/
└── scripts/           # Training, backfill
```
