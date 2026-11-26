"""Heart Disease Prediction & Explainable Risk Assessment - Streamlit entry point.

Run from the project root:  streamlit run app.py

This file only sets up the page, the styling, the sidebar navigation and the
footer; each page lives in dashboard/views/. Streamlit re-runs this script after
every interaction, so anything that must survive a re-run lives in st.session_state.

Pages can be linked directly with a URL parameter, e.g. ?page=model-comparison
"""

import json

import streamlit as st

from dashboard import components
from dashboard.loaders import get_table
from dashboard.styles import apply_hover_lift
from dashboard.views import (
    about,
    comparison,
    dataset,
    explainability,
    health,
    history,
    home,
    predict,
)
from heart_disease.config import ALL_MODELS_PATH, METADATA_PATH

# name -> (render function, Material icon, URL slug)
PAGES = {
    "Home": (home.render, ":material/home:", "home"),
    "Predict": (predict.render, ":material/monitor_heart:", "predict"),
    "Model Comparison": (comparison.render, ":material/leaderboard:", "model-comparison"),
    "Explainability": (explainability.render, ":material/lightbulb:", "explainability"),
    "Dataset": (dataset.render, ":material/table_chart:", "dataset"),
    "History": (history.render, ":material/history:", "history"),
    "Health Awareness": (health.render, ":material/health_and_safety:", "health"),
    "About": (about.render, ":material/info:", "about"),
}


def model_status() -> None:
    """Sidebar card with the selected model and its headline scores."""
    if not (ALL_MODELS_PATH.exists() and METADATA_PATH.exists()):
        return
    best = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["best_model"]
    table = get_table("model_comparison.csv")
    if table is None:
        components.sidebar_status(best, None, None)
        return
    row = table.set_index("Model").loc[best]
    components.sidebar_status(best, row["CV F1"], row.get("Test AUC"))


def sidebar() -> str:
    """Draw the sidebar and return the selected page name."""
    names = list(PAGES)
    slugs = {slug: name for name, (_, _, slug) in PAGES.items()}
    requested = slugs.get(st.query_params.get("page", ""), names[0])

    with st.sidebar:
        components.sidebar_brand()
        page = st.radio(
            "Navigation",
            names,
            index=names.index(requested),
            key="page",
            format_func=lambda name: f"{PAGES[name][1]} {name}",
        )
        model_status()
        components.sidebar_disclaimer()  # visible on every page
    st.query_params["page"] = PAGES[page][2]  # keep the URL in sync (shareable links)
    return page


def main() -> None:
    st.set_page_config(
        page_title="Heart Risk AI · Explainable Heart Disease Prediction",
        page_icon="❤️",
        layout="wide",
        initial_sidebar_state="auto",  # open on desktop, collapsed on phones
    )
    components.inject_css()
    apply_hover_lift()  # cards, metrics, charts, forms and expanders rise on hover
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)

    page = sidebar()
    PAGES[page][0]()
    components.footer()


main()
