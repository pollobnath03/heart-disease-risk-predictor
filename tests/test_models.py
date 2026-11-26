"""Preprocessing, model definitions, evaluation helpers and the saved models."""

import json

import numpy as np
import pytest

from heart_disease.config import METADATA_PATH, MODEL_NAMES, NUMERIC_FEATURES
from heart_disease.evaluation import metrics_at_threshold, select_best
from heart_disease.features import build_preprocessor
from heart_disease.models import build_models, short_params


def test_four_models_with_grids():
    models = build_models()
    assert list(models) == MODEL_NAMES
    for pipeline, grid in models.values():
        assert list(pipeline.named_steps) == ["preprocess", "model"]
        assert grid, "every model has a hyperparameter grid"


def test_preprocessor_learns_from_training_data_only(split):
    X_train, X_test, _, _ = split
    preprocessor = build_preprocessor(scale_numeric=True).fit(X_train)
    # 5 scaled numbers + 4 one-hot chest-pain columns + 3 binary columns
    assert preprocessor.transform(X_test).shape == (len(X_test), 12)
    scaler = preprocessor.named_transformers_["numeric"]
    assert np.allclose(scaler.mean_, X_train[NUMERIC_FEATURES].mean())


def test_short_params():
    assert short_params({"model__estimator__C": 3, "model__max_depth": None}) == (
        "C=3, max_depth=None"
    )


def test_metrics_at_threshold():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.6, 0.4, 0.9])
    at_half = metrics_at_threshold(y, probability, 0.5)
    assert (at_half["FP"], at_half["FN"], at_half["Recall"]) == (1, 1, 0.5)
    assert metrics_at_threshold(y, probability, 0.3)["Recall"] == 1.0


def test_select_best_uses_cv_f1_not_test_f1():
    import pandas as pd

    table = pd.DataFrame(
        {
            "Model": ["A", "B"],
            "CV F1": [0.70, 0.75],
            "CV Recall": [0.7, 0.7],
            "Test F1": [0.99, 0.50],
        }
    )
    assert select_best(table) == "B"


@pytest.mark.usefixtures("trained_models")
def test_saved_models_predict_probabilities(trained_models, split):
    _, X_test, _, _ = split
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["best_model"] in trained_models
    for model in trained_models.values():
        probability = model.predict_proba(X_test)[:, 1]
        assert ((probability >= 0) & (probability <= 1)).all()
