"""End-to-end tests of the dashboard with Streamlit's AppTest (no browser needed)."""

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.views.predict import SAMPLES
from heart_disease.config import ALL_MODELS_PATH, MODEL_NAMES, ROOT

APP = str(ROOT / "app.py")
PAGES = [
    "Home",
    "Predict",
    "Model Comparison",
    "Explainability",
    "Dataset",
    "History",
    "Health Awareness",
    "About",
]

pytestmark = pytest.mark.usefixtures("trained_models", "clean_df")


def new_app(page: str | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120).run()
    return go_to(app, page) if page else app


def go_to(app: AppTest, page: str) -> AppTest:
    return app.sidebar.radio(key="page").set_value(page).run()


def assert_clean(app: AppTest) -> None:
    """No exception, no error box, and the disclaimer is in the sidebar."""
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert any("not a medical diagnosis" in m.value for m in app.sidebar.markdown)


def predict(app: AppTest, **inputs) -> dict:
    for key, value in inputs.items():
        widget = app.selectbox if key in ("sex", "cp", "exang", "model_name") else app.number_input
        widget(key=key).set_value(value)
    app.button(key="predict_submit").click().run()
    assert_clean(app)
    return app.session_state["last_result"]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads(page):
    assert_clean(new_app(page))


def test_home_is_default_and_buttons_navigate():
    app = new_app()
    assert app.sidebar.radio(key="page").value == "Home"
    app.button(key="cta_predict").click().run()
    assert app.sidebar.radio(key="page").value == "Predict"
    assert_clean(app)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_prediction_with_every_model(model):
    result = predict(new_app("Predict"), model_name=model)
    assert result["model"] == model and 0 <= result["probability"] <= 1
    assert abs(result["base_value"] + result["contributions"].sum() - result["probability"]) < 1e-6
    assert result["pdf"].startswith(b"%PDF")
    # Model consensus: every model gave a probability for the same input
    assert set(result["all_probabilities"]) == set(MODEL_NAMES)
    assert result["all_probabilities"][model] == pytest.approx(result["probability"])


def test_sample_profiles_fill_the_form():
    app = new_app("Predict")
    app.button(key="sample_higher").click().run()
    assert app.number_input(key="thalach").value == SAMPLES["higher"]["thalach"]
    high = predict(app)["probability"]
    app.button(key="sample_lower").click().run()
    assert app.session_state["last_result"] is None  # old result cleared
    low = predict(app)["probability"]
    assert low < 0.2 < 0.8 < high


@pytest.mark.parametrize("feature", ["age", "chol", "oldpeak"])
def test_whatif_analysis(feature):
    app = new_app("Predict")
    predict(app)
    app.selectbox(key="whatif_feature").set_value(feature).run()
    assert_clean(app)


def test_history_records_and_clears():
    app = new_app("Predict")
    predict(app)
    go_to(app, "History")
    assert len(app.dataframe) == 1 and len(app.session_state["history"]) == 1
    app.button(key="clear_history").click().run()
    assert app.session_state["history"] == [] and not app.dataframe


@pytest.mark.parametrize("feature", ["chol", "cp", "sex", "oldpeak"])
def test_dataset_feature_chart(feature):
    app = new_app("Dataset")
    app.selectbox(key="feature").set_value(feature).run()
    assert_clean(app)


def test_deep_link_opens_page():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["page"] = "health"
    app.run()
    assert app.sidebar.radio(key="page").value == "Health Awareness"
    assert_clean(app)


def test_missing_model_shows_training_hint():
    """Temporarily hide the model file; the app must explain, not crash."""
    hidden = ALL_MODELS_PATH.with_suffix(".hidden")
    ALL_MODELS_PATH.rename(hidden)
    try:
        app = new_app("Predict")
        assert not app.exception
        assert any("python -m heart_disease.train" in e.value for e in app.error)
    finally:
        hidden.rename(ALL_MODELS_PATH)
