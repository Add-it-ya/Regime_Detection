.PHONY: help install install-dev lint format test cov train serve docker-up docker-down clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	pip install -r requirements.txt

install-dev:  ## Install the package with dev + mlops extras (editable)
	pip install -e ".[dev,mlops]"

lint:  ## Lint with ruff
	ruff check src tests
	ruff format --check src tests

format:  ## Auto-format with ruff
	ruff check --fix src tests
	ruff format src tests

test:  ## Run the test suite
	pytest

cov:  ## Run tests with coverage report
	pytest --cov=src --cov-report=term-missing

train:  ## Train models (override TICKERS / YEARS)
	python -m src.models.train --tickers $(or $(TICKERS),SPY) --lookback-years $(or $(YEARS),5)

serve:  ## Run the API locally with autoreload
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

docker-up:  ## Start the full stack (api, mlflow, prometheus, grafana)
	docker compose up -d --build

docker-down:  ## Stop the stack
	docker compose down

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage build dist *.egg-info
