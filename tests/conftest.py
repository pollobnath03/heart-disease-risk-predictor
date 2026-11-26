"""Shared pytest fixtures. Run all tests from the project root with:  pytest"""

import joblib
import pytest

from heart_disease.config import ALL_MODELS_PATH, DATA_PATH
from heart_disease.data import load_clean_data, split_data


@pytest.fixture(scope="session")
def clean_df():
    if not DATA_PATH.exists():
        pytest.skip("Dataset missing - run `python -m heart_disease.download` first.")
    return load_clean_data()


@pytest.fixture(scope="session")
def split(clean_df):
    """X_train, X_test, y_train, y_test - the same split train.py uses."""
    return split_data(clean_df)


@pytest.fixture(scope="session")
def trained_models():
    if not ALL_MODELS_PATH.exists():
        pytest.skip("Models missing - run `python -m heart_disease.train` first.")
    return joblib.load(ALL_MODELS_PATH)
