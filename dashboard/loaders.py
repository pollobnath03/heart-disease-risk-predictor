"""Cached loading of everything the pages need, with friendly error messages.

The file's modification time is part of each cache key, so retraining the
models or re-downloading the data refreshes the app without a restart.
"""

import json

import joblib
import pandas as pd
import streamlit as st

from heart_disease.config import ALL_MODELS_PATH, DATA_PATH, FIGURES_DIR, METADATA_PATH, TABLES_DIR
from heart_disease.data import load_clean_data, split_data

TRAIN_HINT = "Please run `python -m heart_disease.train` first."


@st.cache_resource
def _read_models(modified: float):
    models = joblib.load(ALL_MODELS_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return models, metadata


@st.cache_data
def _read_data(modified: float) -> pd.DataFrame:
    return load_clean_data()


def get_models() -> tuple[dict, dict]:
    """Return (models, metadata), or stop the page with a helpful message."""
    if not ALL_MODELS_PATH.exists() or not METADATA_PATH.exists():
        st.error(f"Trained model files were not found. {TRAIN_HINT}")
        st.stop()
    try:
        return _read_models(ALL_MODELS_PATH.stat().st_mtime)
    except Exception as error:  # damaged file or different library version
        st.error(f"The model files could not be loaded ({error}). {TRAIN_HINT}")
        st.stop()


def get_data() -> pd.DataFrame:
    """Return the cleaned dataset, or stop the page with a helpful message."""
    if not DATA_PATH.exists():
        st.error("Dataset not found. Please run `python -m heart_disease.download` first.")
        st.stop()
    return _read_data(DATA_PATH.stat().st_mtime)


def get_training_features() -> pd.DataFrame:
    """X_train - the same split that train.py used (fixed random_state)."""
    return split_data(get_data())[0]


def get_table(filename: str) -> pd.DataFrame | None:
    """Read a CSV from reports/tables/, or show a warning and return None."""
    path = TABLES_DIR / filename
    if not path.exists():
        st.warning(f"`reports/tables/{filename}` is missing. {TRAIN_HINT}")
        return None
    return pd.read_csv(path)


def show_figure(filename: str, caption: str | None = None) -> None:
    """Show a PNG from reports/figures/, or a warning if it is missing."""
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure `{filename}` is missing. {TRAIN_HINT}")
