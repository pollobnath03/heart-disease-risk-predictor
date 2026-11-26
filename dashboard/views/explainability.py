"""Explainability page: tree feature importance and the SHAP summary."""

import streamlit as st

from dashboard import components
from dashboard.loaders import show_figure


def render() -> None:
    components.page_header(
        "Explainability", "Which inputs the trained models rely on, and how much", "bulb"
    )
    st.info(
        "These charts show **model association, not medical causation**. They describe which "
        "inputs the trained model relies on, not what causes heart disease."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Random Forest — feature importance")
        show_figure("feature_importance_random_forest.png")
    with right:
        st.subheader("Decision Tree — feature importance")
        show_figure("feature_importance_decision_tree.png")

    st.subheader("Random Forest — SHAP summary")
    st.markdown(
        "- Each dot is one training record; features are ordered by overall influence.\n"
        "- Dots to the **right** pushed the model towards 'heart disease', to the left away.\n"
        "- Colour is the feature's value (red = high, blue = low). For yes/no and chest-pain "
        "columns, red means 'yes'."
    )
    show_figure("shap_summary_random_forest.png")
