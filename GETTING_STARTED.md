# Getting Started with Regime Detection System

## Files Location

All project files are now in `/mnt/user-data/outputs/regime-detection/` and ready to download.

## Directory Structure

```
regime-detection/
├── README.md                              # Project overview
├── GETTING_STARTED.md                     # This file
├── requirements.txt                       # Python dependencies
├── configs/
│   └── config.yaml                        # Main configuration (YAML)
├── src/
│   ├── api/                               # FastAPI service
│   │   ├── main.py                        # API routes & server
│   │   ├── service.py                     # Business logic (RegimeService)
│   │   ├── schemas.py                     # Pydantic models
│   │   └── metrics.py                     # Prometheus metrics
│   ├── data/                              # Data loaders
│   │   ├── market.py                      # yfinance loader (cached)
│   │   └── fred.py                        # FRED macro indicators
│   ├── features/                          # Feature engineering
│   │   └── engineering.py                 # Rolling vol, momentum, etc.
│   ├── models/                            # ML models & inference
│   │   ├── train.py                       # Training pipeline (MLflow)
│   │   ├── hmm_detector.py                # HMM regime detection
│   │   ├── gmm_detector.py                # GMM baseline
│   │   ├── change_point.py                # PELT + BOCPD
│   │   ├── risk.py                        # VaR / CVaR computations
│   │   └── registry.py                    # Model bundle loader/cache
│   └── utils/
│       ├── config.py                      # Config loader (YAML + env)
│       └── logging.py                     # Structured logging
├── tests/                                 # pytest test suite
│   ├── conftest.py                        # Fixtures (synthetic data)
│   ├── test_features.py                   # Feature engineering tests
│   ├── test_models.py                     # HMM/GMM/change-point tests
│   ├── test_risk.py                       # VaR/CVaR tests
│   └── test_api.py                        # API endpoint tests
├── dashboards/                            # (TODO) Grafana dashboard JSON
├── docker/                                # (TODO) Dockerfiles
├── .github/workflows/                     # (TODO) CI/CD + retraining
├── scripts/                               # (TODO) Helper scripts
└── notebooks/                             # (TODO) Jupyter exploratory
```

## Quick Start (Local Development)

### 1. Clone and Install

```bash
cd regime-detection
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
```

### 2. Run Tests (optional)

```bash
pytest tests/ -v
```

All tests should pass with the synthetic data fixtures (no network required).

### 3. Train an Initial Model

```bash
python -m src.models.train \
  --tickers SPY,QQQ,IWM \
  --lookback-years 5 \
  --register
```

This will:
- Download 5 years of OHLCV data from Yahoo Finance (cached in `data/cache/`)
- Engineer 13+ rolling features per ticker
- Fit HMM + GMM + change-point models
- Log everything to MLflow (default: `http://localhost:5000`)
- Save joblib bundles in `./models/{TICKER}_bundle.joblib`

### 4. Start the API Server

```bash
export RETRAIN_API_TOKEN="your-secret-token"
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Metrics (Prometheus)**: http://localhost:8000/metrics

### 5. Try the API

```bash
# Current regime + probabilities
curl http://localhost:8000/regime/SPY | jq

# Historical regime timeline (last year)
curl http://localhost:8000/regime/SPY/history?days=365 | jq

# Value-at-Risk (95% confidence, 1-day horizon)
curl http://localhost:8000/risk/SPY?confidence=0.95&horizon_days=1 | jq

# Transition probability matrix
curl http://localhost:8000/regime/SPY/transitions | jq

# Trigger retraining (requires token)
curl -X POST http://localhost:8000/models/retrain \
  -H "X-API-Token: your-secret-token" \
  -H "Content-Type: application/json" \
  -d '{"tickers":["SPY"], "lookback_years":10, "register":true}' | jq
```

## Configuration

Edit `configs/config.yaml` to customize:
- Tickers to train on
- Feature windows (vol, momentum lookbacks)
- HMM/GMM hyperparameters (n_states, covariance_type, etc.)
- Change-point detection thresholds
- Risk metrics (VaR confidence, horizon)
- API behavior (CORS, cache TTL, auth)
- MLflow tracking URI

Override config values via environment variables:
```bash
export REGIME__models__hmm__n_states=5
export REGIME__data__lookback_years=3
python -m src.models.train ...
```

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `REGIME_CONFIG` | Path to YAML config | `configs/config.yaml` |
| `FRED_API_KEY` | FRED API key (optional) | — |
| `MLF LOW_TRACKING_URI` | MLflow tracking server | `http://mlflow:5000` |
| `RETRAIN_API_TOKEN` | Auth token for `/models/retrain` | — |
| `LOG_LEVEL` | Logging level | `INFO` |
| `ENV` | Environment (dev/prod) | `dev` |
| `MODELS_DIR` | Where to save/load models | `./models` |

## Project Concepts

### Regimes
- **Bull**: Positive drift, low-mid volatility, positive momentum
- **Bear**: Negative drift, mid-high volatility, negative momentum  
- **High-Vol**: Near-zero drift, **high volatility**, unstable correlations
- **Sideways**: Near-zero drift, low volatility, mean-reverting

The HMM automatically labels states based on observed mean returns + volatility statistics.

### Models

| Model | Type | Strengths | Use Case |
|-------|------|-----------|----------|
| **HMM** | Sequential | Captures temporal structure, transitions, prior state memory | Production primary detector |
| **GMM** | Clustering (non-seq) | Fast, interpretable, good baseline | Ensemble / confidence scoring |
| **PELT** | Change-point (batch) | Finds optimal breakpoints, exact algorithm | Retrospective analysis, audit trail |
| **BOCPD** | Change-point (online) | Bayesian, streaming updates, alerts | Real-time regime-break detection |

### Risk Metrics

| Method | Formula | Pros | Cons |
|--------|---------|------|------|
| **Historical** | Empirical quantile of returns | Non-parametric, captures fat tails | Depends on observed tail behavior |
| **Parametric** | Gaussian/Student-t assumption | Fast, analytical CVaR | Underestimates tails if fat-tailed |
| **Regime-Conditional** | VaR within current regime | Adapts to market state | Requires sufficient in-regime samples |

## API Response Examples

### `/regime/SPY`
```json
{
  "ticker": "SPY",
  "date": "2025-04-24",
  "regime": "bull",
  "state": 0,
  "probabilities": {
    "bull": 0.92,
    "bear": 0.05,
    "high_vol": 0.02,
    "sideways": 0.01
  },
  "confidence": 0.92,
  "model_trained_at": "2025-04-20T14:32:01.123456"
}
```

### `/risk/SPY`
```json
{
  "ticker": "SPY",
  "as_of": "2025-04-24",
  "current_regime": "bull",
  "current_regime_confidence": 0.92,
  "latest_price": 587.43,
  "estimates": {
    "historical": {
      "var": 0.0185,
      "cvar": 0.0245,
      "confidence": 0.95,
      "horizon_days": 1,
      "method": "historical",
      "n_observations": 2520
    },
    "parametric": {
      "var": 0.0162,
      "cvar": 0.0198,
      ...
    },
    "regime_conditional": {
      "var": 0.0142,  # Lower in bull regime
      "cvar": 0.0176,
      ...
    }
  }
}
```

## Data Caching

- **Market data** (OHLCV): Cached as Parquet in `data/cache/` — TTL is date-based (auto-refreshes next day)
- **Features**: Computed on-demand, not cached (fast, ~100ms per ticker)
- **Models**: Loaded from disk once, cached in memory with TTL (default 5 min)

## Testing

Run the full test suite:
```bash
pytest tests/ -v --tb=short
```

Run specific test class:
```bash
pytest tests/test_models.py::TestHMMRegimeDetector -v
```

Tests use synthetic 3-regime data (fixtures in `tests/conftest.py`), so they run offline and fast (~2-3 seconds total).

## Next Steps (Not Yet Built)

The following are **stubbed out but not implemented** — great candidates for follow-up work:

1. **Docker Compose** (`docker/docker-compose.yml`)
   - FastAPI service on port 8000
   - MLflow server on port 5000
   - Prometheus on port 9090
   - Grafana on port 3000

2. **Grafana Dashboard** (`dashboards/regime-dashboard.json`)
   - Current regime gauge (4 colors: bull/bear/high_vol/sideways)
   - Historical regime timeline (stacked bar chart)
   - VaR evolution per ticker (line + confidence band)
   - Transition heatmap
   - Model freshness (age since training)

3. **GitHub Actions CI/CD**
   - `.github/workflows/ci.yml` — run tests on PR, lint code
   - `.github/workflows/retrain.yml` — scheduled daily retraining at 2 AM UTC

4. **DVC Data Versioning**
   - Version historical price data for reproducibility
   - Track which data version trained which model

5. **Scripts**
   - `scripts/backfill.py` — backfill training data for all tickers
   - `scripts/eval.py` — backtest regime detector (sharpe, drawdown, regime accuracy)

## Troubleshooting

### "No trained bundle for {TICKER}"
→ You need to run `python -m src.models.train --tickers {TICKER}` first

### "Feature mismatch vs trained model"
→ The code expects the same rolling feature windows as training. Check `configs/config.yaml` hasn't changed.

### "FRED series failed"
→ FRED API is optional. Set `FRED_API_KEY` to enable, or remove from config.

### Tests fail on import
→ Make sure you're in the venv: `source venv/bin/activate`

## Performance Expectations

| Operation | Time | Notes |
|-----------|------|-------|
| Fetch + cache 5yr OHLCV | 2-5s/ticker | Cached day-by-day; re-fetch next day |
| Engineer features (13 cols) | ~100ms/ticker | In-memory rolling windows |
| Train HMM | ~500ms/ticker | 4-state, 252 observations |
| Predict (latest regime) | ~50ms/ticker | Model load (if cached) + inference |
| Compute VaR | ~100ms/ticker | Quantile + regime filtering |

All operations are serializable (joblib/pickle), so can be parallelized per-ticker.

## License & Attribution

- **hmmlearn**: scikit-learn team (BSD-3)
- **ruptures**: CNRS/ENS Paris-Saclay (BSD-2)
- **yfinance**: Ran Aroussi (Apache 2.0)
- **MLflow**: Databricks (Apache 2.0)

This project template is open source. Adapt and extend freely!
