"""Training pipeline: fit HMM + GMM, log to MLflow, register best model."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from src.data.fred import FREDLoader
from src.data.market import MarketDataLoader
from src.features.engineering import (
    build_features,
    select_model_features,
    zscore_normalize,
)
from src.models.change_point import detect_pelt
from src.models.gmm_detector import GMMRegimeDetector
from src.models.hmm_detector import HMMRegimeDetector
from src.utils.config import get as cfg
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))


def _setup_mlflow() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg("mlflow.tracking_uri", ""))
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    experiment = cfg("mlflow.experiment_name", "regime-detection")
    try:
        mlflow.set_experiment(experiment)
    except Exception as e:  # noqa: BLE001
        log.warning("mlflow_experiment_set_failed", error=str(e))


def prepare_training_data(
    tickers: list[str],
    lookback_years: int,
    include_fred: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch and build features for each ticker."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * lookback_years)

    loader = MarketDataLoader()
    prices = loader.fetch_multi(tickers, start=start, end=end)

    if not prices:
        raise RuntimeError("Failed to fetch any ticker data")

    benchmark_ticker = cfg("data.benchmark", "SPY")
    bench_prices = None
    if benchmark_ticker in prices:
        bcol = "adj_close" if "adj_close" in prices[benchmark_ticker].columns else "close"
        bench_prices = prices[benchmark_ticker][bcol]

    features_by_ticker: dict[str, pd.DataFrame] = {}
    for ticker, df in prices.items():
        try:
            feats = build_features(df, ticker, benchmark_prices=bench_prices)
            features_by_ticker[ticker] = feats
        except Exception as e:  # noqa: BLE001
            log.error("feature_build_failed", ticker=ticker, error=str(e))

    if include_fred:
        try:
            fred = FREDLoader()
            macro = fred.fetch_many(start=start, end=end)
            log.info("fred_loaded", n_series=macro.shape[1], n_rows=len(macro))
            # Merge macro features onto each ticker's frame
            for ticker, feats in features_by_ticker.items():
                merged = feats.join(macro, how="left").ffill().dropna()
                features_by_ticker[ticker] = merged
        except Exception as e:  # noqa: BLE001
            log.warning("fred_load_failed", error=str(e))

    return features_by_ticker


def train_for_ticker(
    ticker: str,
    features: pd.DataFrame,
    register: bool = False,
) -> dict[str, object]:
    """Train HMM + GMM + change-point for one ticker; log everything to MLflow.

    Returns dict with fitted objects for optional serving.
    """
    min_days = cfg("data.min_training_days", 504)
    if len(features) < min_days:
        raise ValueError(f"{ticker}: insufficient data ({len(features)} < {min_days})")

    model_features = select_model_features(features, for_model="hmm")
    normalized = zscore_normalize(model_features)

    run_name = f"{ticker}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "ticker": ticker,
                "n_observations": len(normalized),
                "features": ",".join(normalized.columns),
                "lookback_start": str(features.index.min().date())
                if hasattr(features.index.min(), "date")
                else str(features.index.min()),
                "lookback_end": str(features.index.max().date())
                if hasattr(features.index.max(), "date")
                else str(features.index.max()),
            }
        )

        # ---- HMM ----------------------------------------------------------
        hmm = HMMRegimeDetector().fit(normalized)
        hmm_metrics = hmm.get_metrics()
        mlflow.log_metrics(
            {
                "hmm_log_likelihood": hmm_metrics["log_likelihood"],
                "hmm_aic": hmm_metrics["aic"],
                "hmm_bic": hmm_metrics["bic"],
                "hmm_n_params": hmm_metrics["n_params"],
                "hmm_converged": 1.0 if hmm_metrics["converged"] else 0.0,
            }
        )

        # Transition matrix as artifact
        trans_mat = hmm.transition_matrix()
        trans_df = pd.DataFrame(
            trans_mat,
            index=[hmm._state_to_label.get(i, f"s{i}") for i in range(hmm.n_states)],
            columns=[hmm._state_to_label.get(j, f"s{j}") for j in range(hmm.n_states)],
        )
        regime_summary = hmm.regime_summary()

        # ---- GMM ----------------------------------------------------------
        gmm = GMMRegimeDetector().fit(normalized)
        gmm_metrics = gmm.get_metrics(normalized.values)
        mlflow.log_metrics(
            {
                "gmm_aic": gmm_metrics["aic"],
                "gmm_bic": gmm_metrics["bic"],
                "gmm_log_likelihood": gmm_metrics["log_likelihood"],
                "gmm_converged": 1.0 if gmm_metrics["converged"] else 0.0,
            }
        )

        # ---- Change points ------------------------------------------------
        try:
            cp_result = detect_pelt(
                select_model_features(features, for_model="change_point"),
            )
            mlflow.log_metrics(
                {
                    "cp_n_change_points": len(cp_result.change_points),
                    "cp_n_segments": cp_result.n_segments,
                }
            )
        except Exception as e:  # noqa: BLE001
            log.warning("pelt_failed", ticker=ticker, error=str(e))

        # ---- Persist the deployable bundle FIRST --------------------------
        # Saving the local bundle must not depend on MLflow being reachable or
        # correctly configured — the API serves this file regardless.
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        bundle_path = MODELS_DIR / f"{ticker}_bundle.joblib"
        bundle = {
            "ticker": ticker,
            "hmm": hmm,
            "gmm": gmm,
            "feature_columns": list(normalized.columns),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "regime_summary": regime_summary.to_dict(orient="records"),
            "transition_matrix": trans_mat.tolist(),
            "metrics": {"hmm": hmm_metrics, "gmm": gmm_metrics},
        }
        joblib.dump(bundle, bundle_path)

        # ---- Best-effort MLflow artifact logging --------------------------
        # An artifact-store failure must not discard a successfully trained model.
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                trans_df.to_csv(td_path / "transition_matrix.csv")
                regime_summary.to_csv(td_path / "regime_summary.csv", index=False)
                with open(td_path / "hmm_metrics.json", "w") as f:
                    json.dump(hmm_metrics, f, indent=2, default=float)
                mlflow.log_artifacts(str(td_path), artifact_path="model_diagnostics")
            mlflow.log_artifact(str(bundle_path), artifact_path="model")
        except Exception as e:  # noqa: BLE001
            log.warning("mlflow_artifact_logging_failed", ticker=ticker, error=str(e))

        if register:
            model_name = cfg("mlflow.registered_model_name", "regime-hmm")
            model_uri = f"runs:/{run.info.run_id}/model/{bundle_path.name}"
            try:
                mlflow.register_model(model_uri, f"{model_name}-{ticker}")
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "model_registry_skipped",
                    ticker=ticker,
                    error=str(e),
                )

        log.info(
            "training_complete",
            ticker=ticker,
            hmm_bic=hmm_metrics["bic"],
            gmm_bic=gmm_metrics.get("bic"),
            run_id=run.info.run_id,
        )

        return {
            "hmm": hmm,
            "gmm": gmm,
            "bundle_path": str(bundle_path),
            "run_id": run.info.run_id,
        }


def main() -> None:
    configure_logging()
    _setup_mlflow()

    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default=",".join(cfg("data.default_tickers", ["SPY"])))
    parser.add_argument("--lookback-years", type=int, default=cfg("data.lookback_years", 10))
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--include-fred", action="store_true")
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    log.info("training_start", tickers=tickers, lookback_years=args.lookback_years)

    features_by_ticker = prepare_training_data(
        tickers, args.lookback_years, include_fred=args.include_fred
    )

    results = {}
    for ticker, feats in features_by_ticker.items():
        try:
            results[ticker] = train_for_ticker(ticker, feats, register=args.register)
        except Exception as e:  # noqa: BLE001
            log.error("ticker_training_failed", ticker=ticker, error=str(e))

    log.info("training_done", n_successful=len(results))


if __name__ == "__main__":
    main()
