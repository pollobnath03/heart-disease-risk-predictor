"""Dataset page: summary statistics, class balance, interactive distributions."""

import streamlit as st

from dashboard import charts, components
from dashboard.loaders import get_data
from heart_disease.config import (
    CLASS_LABELS,
    FEATURE_LABELS,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)


def render() -> None:
    components.page_header(
        "Dataset", "UCI Heart Disease — Cleveland subset (303 patient records)", "database"
    )
    df = get_data()
    st.write(
        "UCI Heart Disease — Cleveland subset. Target: `1` if the original `num` value is "
        "greater than 0, otherwise `0`."
    )

    counts = df[TARGET].value_counts().sort_index()
    first, second, third = st.columns(3)
    first.metric("Records", len(df), border=True)
    second.metric(CLASS_LABELS[0], f"{counts[0]} ({counts[0] / len(df):.0%})", border=True)
    third.metric(CLASS_LABELS[1], f"{counts[1]} ({counts[1] / len(df):.0%})", border=True)

    st.subheader("Summary statistics (numeric features)")
    st.dataframe(
        df[NUMERIC_FEATURES].describe().T.round(2).rename(index=FEATURE_LABELS), width="stretch"
    )

    st.subheader("Class balance")
    st.altair_chart(charts.class_balance_chart(counts), width="stretch")

    st.subheader("Feature distribution")
    feature = st.selectbox("Feature", FEATURES, format_func=FEATURE_LABELS.get, key="feature")
    bins = st.slider("Number of bins", 5, 40, 20) if feature in NUMERIC_FEATURES else 0
    st.altair_chart(charts.distribution_chart(df, feature, TARGET, bins), width="stretch")

    with st.expander("View the cleaned data"):
        st.dataframe(df, width="stretch")
