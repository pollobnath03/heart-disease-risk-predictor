"""Predict page.

Layout
    sample-profile buttons (for quick demos)
    input form (left)            |  result panel: gauge, verdict, PDF (right)
    tabs: SHAP explanation · what-if analysis · model consensus · dataset comparison
"""

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts, components
from dashboard.loaders import get_data, get_models, get_training_features
from heart_disease.config import (
    CLASS_LABELS,
    CODE_LABELS,
    FEATURE_LABELS,
    FEATURES,
    NUMERIC_FEATURES,
)
from heart_disease.explain import explain_prediction
from heart_disease.report import (
    build_prediction_pdf,
    compare_with_dataset,
    readable_value,
    result_sentence,
)

# Form defaults and two illustrative profiles (not real patients) for live demos.
DEFAULTS = dict(
    age=54, sex=1, cp=3, trestbps=130, chol=240, fbs=0, thalach=150, exang=0, oldpeak=1.0
)
SAMPLES = {
    "lower": dict(age=41, sex=0, cp=2, trestbps=120, chol=205, fbs=0, thalach=172, exang=0,
                  oldpeak=0.0),
    "higher": dict(age=63, sex=1, cp=4, trestbps=150, chol=286, fbs=1, thalach=108, exang=1,
                   oldpeak=2.8),
}  # fmt: skip
# Input limits: (min, max) for the form and the what-if analysis.
LIMITS = {
    "age": (18, 100),
    "trestbps": (80, 220),
    "chol": (100, 600),
    "thalach": (60, 220),
    "oldpeak": (0.0, 10.0),
}
WHATIF_POINTS = 80


# ------------------------------------------------------------------ state ----
def init_state(best_model: str) -> None:
    """Give every form widget a starting value (once per session)."""
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("model_name", best_model)


def load_profile(values: dict) -> None:
    """Button callback: fill the form with a profile and clear the old result."""
    for key, value in values.items():
        st.session_state[key] = value
    st.session_state.last_result = None


def profile_buttons() -> None:
    first, second, third = st.columns(3)
    first.button(
        "Sample profile A — lower-risk pattern",
        key="sample_lower",
        icon=":material/person:",
        on_click=load_profile,
        args=(SAMPLES["lower"],),
        width="stretch",
    )
    second.button(
        "Sample profile B — higher-risk pattern",
        key="sample_higher",
        icon=":material/person_alert:",
        on_click=load_profile,
        args=(SAMPLES["higher"],),
        width="stretch",
    )
    third.button(
        "Reset form",
        key="sample_reset",
        icon=":material/restart_alt:",
        on_click=load_profile,
        args=(DEFAULTS,),
        width="stretch",
    )
    st.caption("Sample profiles are illustrative values for a demonstration, not real patients.")


# ------------------------------------------------------------------- form ----
def input_form(models: dict, metadata: dict):
    """Draw the grouped input form. Returns (submitted, model_name, values)."""
    names = list(models)

    def number(feature, **kwargs):
        low, high = LIMITS[feature]
        return st.number_input(
            FEATURE_LABELS[feature], min_value=low, max_value=high, key=feature, **kwargs
        )

    def coded(feature):
        return st.selectbox(
            FEATURE_LABELS[feature],
            list(CODE_LABELS[feature]),
            format_func=CODE_LABELS[feature].get,
            key=feature,
        )

    with st.form("input_form", border=True):
        st.markdown("**:material/person: Demographics**")
        left, right = st.columns(2)
        with left:
            age = number("age")
        with right:
            sex = coded("sex")

        st.markdown("**:material/stethoscope: Symptoms**")
        left, right = st.columns(2)
        with left:
            cp = coded("cp")
        with right:
            exang = coded("exang")

        st.markdown("**:material/monitor_heart: Measurements**")
        left, right = st.columns(2)
        with left:
            trestbps = number("trestbps")
            chol = number("chol")
            fbs = coded("fbs")
        with right:
            thalach = number("thalach")
            oldpeak = number(
                "oldpeak",
                step=0.1,
                format="%.1f",
                help="ST depression induced by exercise relative to rest.",
            )

        st.divider()
        model_name = st.selectbox(
            "Model",
            names,
            key="model_name",
            format_func=lambda n: f"{n}  ·  selected model" if n == metadata["best_model"] else n,
        )
        submitted = st.form_submit_button(
            "Predict", key="predict_submit", type="primary", icon=":material/insights:",
            width="stretch",
        )  # fmt: skip

    values = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                  thalach=thalach, exang=exang, oldpeak=oldpeak)  # fmt: skip
    return submitted, model_name, values


# ------------------------------------------------------------- prediction ----
def run_prediction(models: dict, model_name: str, values: dict) -> None:
    """Predict with every model, explain, compare, build the PDF; store in the session."""
    df = get_data()
    X_train = get_training_features()
    row = pd.DataFrame([values], columns=FEATURES)
    model = models[model_name]
    probability = float(model.predict_proba(row)[0, 1])  # probability of class 1
    predicted = int(model.predict(row)[0])
    all_probabilities = {name: float(m.predict_proba(row)[0, 1]) for name, m in models.items()}

    try:
        base_value, contributions = explain_prediction(model, X_train, row)
    except Exception as error:  # the prediction is still shown without it
        base_value, contributions = None, str(error)

    outside = [
        FEATURE_LABELS[f]
        for f in NUMERIC_FEATURES
        if not X_train[f].min() <= values[f] <= X_train[f].max()
    ]
    result = {
        "model": model_name,
        "values": values,
        "probability": probability,
        "predicted": predicted,
        "all_probabilities": all_probabilities,
        "base_value": base_value,
        "contributions": contributions,
        "outside": outside,
        "comparison": compare_with_dataset(values, df),
        "time": datetime.now(),
    }
    try:
        result["pdf"] = build_prediction_pdf(result, result["comparison"])
    except Exception as error:
        result["pdf"], result["pdf_error"] = None, str(error)

    st.session_state.last_result = result
    st.session_state.history.append(
        {
            "Time": result["time"].strftime("%H:%M:%S"),
            "Model": model_name,
            "Model output": CLASS_LABELS[predicted] + " pattern",
            "Probability (%)": round(probability * 100, 1),
            **{FEATURE_LABELS[f]: readable_value(f, values[f]) for f in FEATURES},
        }
    )


# ---------------------------------------------------------------- results ----
def result_panel(result: dict | None) -> None:
    """Right-hand card: gauge, verdict and PDF download (or a placeholder)."""
    with st.container(border=True, key="card_result"):
        st.markdown("**:material/assignment: Result**")
        if result is None:
            components.placeholder(
                "No prediction yet",
                "Fill in the form (or load a sample profile) and press Predict.",
            )
            return

        st.altair_chart(charts.gauge_chart(result["probability"]), width="content")
        components.gauge_value(result["probability"], charts.GAUGE_WIDTH)
        positive = result["predicted"] == 1
        components.verdict(
            positive,
            "Resembles heart-disease patterns"
            if positive
            else "Does not strongly resemble heart-disease patterns",
            result_sentence(result["predicted"]) + f" Model: {result['model']}.",
        )
        st.caption(
            "A model output based on historical data, not a confirmed medical condition. "
            "The model can give false positives and false negatives."
        )
        if result["outside"]:
            st.warning(
                "Outside the range seen in training (less reliable): "
                + ", ".join(result["outside"]),
                icon=":material/warning:",
            )
        if result.get("pdf"):
            st.download_button(
                "Download PDF report",
                data=result["pdf"],
                mime="application/pdf",
                file_name=f"heart_prediction_{result['time']:%Y%m%d_%H%M%S}.pdf",
                icon=":material/download:",
                on_click="ignore",
                type="primary",
                width="stretch",
            )
        else:
            st.warning(f"The PDF could not be created: {result.get('pdf_error')}")


def shap_tab(result: dict) -> None:
    if result["base_value"] is None:
        st.warning(f"The explanation could not be computed: {result['contributions']}")
        return
    st.write(
        f"The average probability on a sample of training records is "
        f"**{result['base_value']:.1%}**. Each bar shows how one input moved this prediction "
        f"away from that average, ending at **{result['probability']:.1%}**."
    )
    st.altair_chart(charts.shap_chart(result["contributions"], result["values"]), width="stretch")
    st.caption("SHAP values describe how the model uses its inputs — associations, not causes.")


def whatif_tab(result: dict, models: dict) -> None:
    st.write(
        "Change one measurement and watch the model's probability respond, with every other "
        "input held at your values. This shows how the **model** behaves — not the medical "
        "effect of changing that measurement."
    )
    feature = st.selectbox(
        "Measurement to vary",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("thalach"),
        format_func=FEATURE_LABELS.get,
        key="whatif_feature",
    )
    low, high = LIMITS[feature]
    df = get_data()
    low, high = max(low, df[feature].min()), min(high, df[feature].max())  # dataset range
    current = result["values"][feature]
    grid = np.linspace(min(low, current), max(high, current), WHATIF_POINTS)

    rows = pd.DataFrame([result["values"]] * len(grid), columns=FEATURES)
    rows[feature] = grid
    curve = pd.DataFrame(
        {"value": grid, "probability": models[result["model"]].predict_proba(rows)[:, 1]}
    )
    st.altair_chart(
        charts.whatif_chart(curve, feature, current, result["probability"]), width="stretch"
    )
    above = (curve["probability"] >= 0.5).astype(int)
    crossing = curve.loc[above.diff().fillna(0) != 0, "value"]  # where it crosses 50 %
    note = (
        f"The model's output crosses 50 % near {FEATURE_LABELS[feature].lower()} ≈ "
        f"{crossing.iloc[0]:.1f}."
        if not crossing.empty
        else "Within this range the model's output stays on the same side of 50 %."
    )
    st.caption(f"Orange dot = your input · dashed line = 50 % · {note} Model: {result['model']}.")


def consensus_tab(result: dict) -> None:
    probabilities = result["all_probabilities"]
    agree = sum(p >= 0.5 for p in probabilities.values())
    st.write(
        f"**{agree} of {len(probabilities)} models** classify this input as resembling "
        f"heart-disease patterns (probability ≥ 50 %). Agreement between different algorithms "
        f"makes a pattern more convincing; disagreement means the input is a borderline case."
    )
    st.altair_chart(charts.consensus_chart(probabilities), width="stretch")
    spread = max(probabilities.values()) - min(probabilities.values())
    st.caption(f"Spread between the models: {spread:.0%} · dashed line = 50 %.")


def comparison_tab(result: dict) -> None:
    st.write(
        "Where each of your values falls among the 303 dataset records. For numbers, the group "
        "columns show the median; for categories, the share of each group with the same answer."
    )
    columns = ["Attribute", "Your value", "Compared with the dataset", "No-disease group",
               "Disease group"]  # fmt: skip
    st.dataframe(result["comparison"][columns], hide_index=True, width="stretch")
    st.altair_chart(charts.percentile_chart(result["comparison"]), width="stretch")
    st.caption("Being unusual on one value is not a diagnosis.")


def details(result: dict, models: dict) -> None:
    components.section("Understand this prediction")
    shap, whatif, consensus, comparison = st.tabs(
        [
            ":material/lightbulb: Why? (SHAP)",
            ":material/tune: What-if analysis",
            ":material/groups: Model consensus",
            ":material/compare_arrows: Compared with the dataset",
        ]
    )
    with shap:
        shap_tab(result)
    with whatif:
        whatif_tab(result, models)
    with consensus:
        consensus_tab(result)
    with comparison:
        comparison_tab(result)
    st.info(
        "For general heart-health information and warning signs, see the **Health Awareness** "
        "page.",
        icon=":material/health_and_safety:",
    )


def render() -> None:
    components.page_header(
        "Predict", "Enter health attributes to get an explained model output", "activity"
    )
    models, metadata = get_models()
    get_data()  # fail early with a clear message if the data is missing
    init_state(metadata["best_model"])
    profile_buttons()

    left, right = st.columns([3, 2], gap="large")
    with left:
        submitted, model_name, values = input_form(models, metadata)
        if submitted:
            with st.spinner("Predicting and explaining..."):
                run_prediction(models, model_name, values)
    with right:
        result_panel(st.session_state.last_result)

    if st.session_state.last_result:
        details(st.session_state.last_result, models)
