"""Home page: project overview, headline results, the ML pipeline and shortcuts."""

import streamlit as st

from dashboard import charts, components
from dashboard.loaders import get_data, get_models, get_table
from heart_disease.config import AQUA, BLUE, ORANGE, TARGET, YELLOW

# The workflow from proposal section 12, condensed to six steps.
PIPELINE = [
    ("Collect data", "UCI Heart Disease, Cleveland subset: 303 patient records."),
    ("Prepare", "Clean, binary target (num > 0), one-hot encoding and scaling in pipelines."),
    ("Train & tune", "4 algorithms, GridSearchCV on the training data only."),
    ("Evaluate", "Nested CV, test set, ROC/AUC, repeated CV, learning curves."),
    ("Explain", "Feature importance and SHAP, for the model and each prediction."),
    ("Predict", "Interactive dashboard with what-if analysis and a PDF report."),
]

# (title, description, Material icon, page to open)
EXPLORE = [
    ("Make a prediction", "Enter nine health attributes and get an explained model output, "
     "a what-if analysis and a downloadable PDF.", ":material/monitor_heart:", "Predict"),
    ("Compare the models", "Metrics, confusion matrices, ROC curves, repeated CV, learning "
     "curves and threshold analysis.", ":material/leaderboard:", "Model Comparison"),
    ("See what drives the model", "Feature importance and SHAP summary of the Random Forest.",
     ":material/lightbulb:", "Explainability"),
    ("Explore the dataset", "Class balance, summary statistics and interactive distributions.",
     ":material/table_chart:", "Dataset"),
    ("Heart-health awareness", "WHO warning signs of heart attack and stroke, and how to reduce "
     "risk.", ":material/health_and_safety:", "Health Awareness"),
    ("About the project", "Methods, limitations and ethical considerations.",
     ":material/info:", "About"),
]  # fmt: skip


def render() -> None:
    _, metadata = get_models()
    df = get_data()
    table = get_table("model_comparison.csv")
    best = metadata["best_model"]

    components.hero(
        "AI course project · Metropolitan University, Sylhet",
        "Heart Disease Prediction & Explainable Risk Assessment",
        "Four machine-learning models trained and compared on the UCI Cleveland heart-disease "
        "data — with honest evaluation, explanations for every prediction, and an interactive "
        "dashboard.",
        ["4 ML algorithms", "Nested cross-validation", "SHAP explainability",
         "What-if analysis", "Educational use only"],
    )  # fmt: skip

    st.write("")
    first, second, _ = st.columns([1.2, 1.2, 3])
    first.button(
        "Start a prediction",
        key="cta_predict",
        type="primary",
        icon=":material/arrow_forward:",
        on_click=components.go_to,
        args=("Predict",),
        width="stretch",
    )
    second.button(
        "View model results",
        key="cta_results",
        icon=":material/leaderboard:",
        on_click=components.go_to,
        args=("Model Comparison",),
        width="stretch",
    )

    # Headline numbers ---------------------------------------------------------
    counts = df[TARGET].value_counts()
    kpis = [
        ("Dataset", f"{len(df)} records", f"{counts[1]} disease · {counts[0]} no disease", BLUE),
        ("Selected model", best, "by nested-CV F1, not test score", ORANGE),
    ]
    if table is not None:
        row = table.set_index("Model").loc[best]
        kpis += [
            ("Nested-CV F1", f"{row['CV F1']:.3f}", f"± {row['CV F1 std']:.3f} over 5 folds", AQUA),
            ("Test accuracy", f"{row['Test Accuracy']:.1%}", f"recall {row['Test Recall']:.1%}",
             YELLOW),
            ("Test ROC AUC", f"{row['Test AUC']:.3f}", "1.0 = perfect ranking", BLUE),
        ]  # fmt: skip
    components.kpi_cards(kpis)

    # Leaderboard + findings ---------------------------------------------------
    left, right = st.columns([3, 2], gap="large")
    with left:
        components.section("Model leaderboard", "Mean F1 on unseen folds of the training data")
        if table is not None:
            with st.container(border=True, key="card_leaderboard"):
                st.altair_chart(charts.leaderboard_chart(table, best), width="stretch")
    with right:
        components.section("Key findings", "From the evaluation in this project")
        with st.container(border=True, key="card_findings"):
            st.markdown(
                f"- **{best}** generalises best: highest nested-CV F1 and the smallest "
                f"over-fitting gap.\n"
                f"- The **Decision Tree over-fits** (training F1 ≈ 0.90, validation ≈ 0.67).\n"
                f"- **Asymptomatic chest pain, ST depression and maximum heart rate** influence "
                f"the models most.\n"
                f"- Lowering the threshold to 0.25 catches **≥ 90 % of disease cases**, at the "
                f"cost of more false alarms.\n"
                f"- All results describe **associations in one dataset**, not medical causes."
            )

    # Pipeline -----------------------------------------------------------------
    components.section("How it works", "The machine-learning workflow behind every prediction")
    components.pipeline_steps(PIPELINE)

    # Explore ------------------------------------------------------------------
    components.section("Explore the system")
    columns = st.columns(3)
    for i, (title, text, icon, page) in enumerate(EXPLORE):
        with columns[i % 3].container(border=True, height="stretch", key=f"card_explore_{i}"):
            st.markdown(f"#### {icon} {title}")
            st.caption(text)
            st.button(
                "Open",
                key=f"open_{page}",
                icon=":material/arrow_forward:",
                on_click=components.go_to,
                args=(page,),
            )
