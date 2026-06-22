# Real-Time Stock Market Regime Detection + Risk Dashboard

![SPY regimes](reports/figures/regime_timeline_SPY.png)

**What this is:** real-time market-regime detection (HMM/GMM/change-point) with a risk API.
**Does it work — honestly?** Out-of-sample, walk-forward from 2007 (monthly HMM refit, signal
acted on the next day, net of 5bps): the regime overlay cut **max drawdown from −55.2% to
−16.6%** (Calmar 0.32 vs 0.20 buy-and-hold) at the cost of a **modest, not statistically
significant** Sharpe edge (0.66 vs 0.56; block-bootstrap 95% CI for the improvement is
[−0.35, 0.56], p=0.34). VaR is harder than it looks: in this sample **none of historical,
parametric-normal, or parametric-t VaR pass the Kupiec+Christoffersen conditional-coverage
test at 99% confidence** — breaches cluster around 2008 and 2020, the textbook failure mode of
i.i.d.-assuming VaR models. Full numbers in [`reports/`](reports/), methodology and caveats in
[`reports/CHANGELOG.md`](reports/CHANGELOG.md).

| | Regime overlay | Buy & hold | Naive vol rule |
|---|---|---|---|
| Sharpe | 0.66 | 0.56 | 0.78 |
| Max drawdown | −16.6% | −55.2% | −43.5% |
| Calmar | 0.32 | 0.20 | 0.24 |

<sub>Past performance is not indicative of future results. SPY, 2007-01-03 to 2026-06-18. See
[`reports/backtest_SPY.md`](reports/backtest_SPY.md) and
[`reports/var_backtest_SPY.md`](reports/var_backtest_SPY.md) for full detail and limitations.</sub>

Production-grade system for identifying market regimes (bull, bear, high-volatility, sideways) in real-time using HMM, GMM, and change-point detection. Implements the regime-detection and risk techniques used in systematic/quant strategies for regime-aware allocation (see `scripts/eval.py` for an out-of-sample evaluation).

## Results

![Equity curves](reports/figures/equity_curve_SPY.png)
![Drawdown](reports/figures/drawdown_SPY.png)
![VaR breaches](reports/figures/var_breaches_SPY.png)

## Validation & Limitations

Regimes are **latent** — there is no ground-truth label, so "accuracy" is undefined; the model is
validated **economically** (does a regime overlay help out-of-sample?) and by **VaR coverage**
(are tail estimates calibrated out-of-sample?). Headline evidence: the overlay cuts SPY max drawdown
from **−55.2% to −16.6%** (Calmar 0.32 vs 0.20) but its Sharpe edge over buy-and-hold (0.66 vs 0.56)
is **not statistically significant** (bootstrap p=0.34); and **no VaR method — historical, Gaussian, or
Student-t — passes conditional-coverage testing at 99%** on this sample (breaches cluster in 2008/2020).

Top limitations, named honestly: (1) **last-state whipsaw** — the live regime is a Viterbi estimate
whose most recent state can be revised, with no dwell/hysteresis smoothing yet; (2) the overlay weight
map is **hand-tuned (in-sample)**, so the p-value is indicative and the naive vol baseline is the
fairer benchmark; (3) VaR is **1-day** and any multi-day scaling assumes i.i.d. returns.

Full methodology, the one deliberate full-sample fit (serving vs evaluation), and the complete
limitations list are in **[`docs/VALIDATION.md`](docs/VALIDATION.md)**; raw numbers in
[`reports/`](reports/).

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
