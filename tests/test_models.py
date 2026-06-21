"""Tests for HMM, GMM, and change-point detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    build_features,
    select_model_features,
    zscore_normalize,
)
from src.models.change_point import BOCPDetector, detect_pelt
from src.models.gmm_detector import GMMRegimeDetector
from src.models.hmm_detector import HMMRegimeDetector


@pytest.fixture
def model_input(synthetic_prices):
    feats = build_features(synthetic_prices, ticker="TEST")
    return zscore_normalize(select_model_features(feats, for_model="hmm"))


class TestHMMRegimeDetector:
    def test_fit_produces_valid_metrics(self, model_input):
        hmm = HMMRegimeDetector(n_iter=50).fit(model_input)
        metrics = hmm.get_metrics()
        assert metrics["n_observations"] == len(model_input)
        assert np.isfinite(metrics["log_likelihood"])
        assert np.isfinite(metrics["aic"])
        assert np.isfinite(metrics["bic"])
        assert metrics["aic"] > 0
        assert metrics["bic"] > metrics["aic"]  # BIC penalizes params more

    def test_regime_labels_cover_four_categories(self, model_input):
        hmm = HMMRegimeDetector(n_iter=100).fit(model_input)
        labels = {r.label for r in hmm.regime_stats}
        expected = {"bull", "bear", "high_vol", "sideways"}
        assert labels == expected

    def test_predict_returns_probabilities_that_sum_to_one(self, model_input):
        hmm = HMMRegimeDetector(n_iter=50).fit(model_input)
        preds = hmm.predict(model_input)
        prob_cols = [c for c in preds.columns if c.startswith("prob_")]
        row_sums = preds[prob_cols].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_predict_latest_returns_valid_structure(self, model_input):
        hmm = HMMRegimeDetector(n_iter=50).fit(model_input)
        latest = hmm.predict_latest(model_input)
        assert "date" in latest
        assert "state" in latest
        assert "label" in latest
        assert "probabilities" in latest
        assert latest["label"] in {"bull", "bear", "high_vol", "sideways"}

    def test_transition_matrix_rows_sum_to_one(self, model_input):
        hmm = HMMRegimeDetector(n_iter=50).fit(model_input)
        tm = hmm.transition_matrix()
        np.testing.assert_allclose(tm.sum(axis=1), 1.0, atol=1e-6)

    def test_fails_on_empty_input(self):
        with pytest.raises(ValueError):
            HMMRegimeDetector().fit(pd.DataFrame())


class TestGMMRegimeDetector:
    def test_fit_and_predict(self, model_input):
        gmm = GMMRegimeDetector().fit(model_input)
        preds = gmm.predict(model_input)
        assert len(preds) == len(model_input)
        assert {"state", "label"}.issubset(preds.columns)

    def test_metrics(self, model_input):
        gmm = GMMRegimeDetector().fit(model_input)
        metrics = gmm.get_metrics(model_input.values)
        assert np.isfinite(metrics["aic"])
        assert np.isfinite(metrics["bic"])
        assert metrics["converged"] in (True, False)

    def test_gmm_predict_latest_structure(self, model_input):
        gmm = GMMRegimeDetector().fit(model_input)
        latest = gmm.predict_latest(model_input)
        assert "date" in latest
        assert "state" in latest
        assert "label" in latest
        assert "probabilities" in latest
        assert latest["label"] in {"bull", "bear", "high_vol", "sideways"}
        assert np.isclose(sum(latest["probabilities"].values()), 1.0, atol=1e-6)


class TestChangePointDetection:
    def test_pelt_finds_change_points_in_synthetic_data(self, synthetic_prices):
        feats = build_features(synthetic_prices, ticker="TEST")
        sub = select_model_features(feats, for_model="change_point")
        result = detect_pelt(sub, penalty=5)
        assert result.n_segments >= 2
        assert len(result.change_points) == result.n_segments - 1

    def test_pelt_handles_short_input(self):
        short = pd.DataFrame({"x": np.random.randn(10)})
        result = detect_pelt(short, min_size=21)
        assert result.change_points == []

    def test_bocpd_run_returns_probabilities(self, synthetic_returns):
        det = BOCPDetector(hazard=250)
        probs = det.run_series(synthetic_returns.iloc[:200])
        assert len(probs) == 200
        assert (probs >= 0).all()
        assert (probs <= 1).all()

    def test_bocpd_update_advances_state(self):
        det = BOCPDetector()
        initial_len = len(det.run_len_probs)
        det.update(0.01)
        assert len(det.run_len_probs) == initial_len + 1
