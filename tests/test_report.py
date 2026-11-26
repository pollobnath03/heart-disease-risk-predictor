"""Single-prediction helpers: SHAP explanation, dataset comparison and the PDF."""

import pandas as pd

from heart_disease.config import FEATURES
from heart_disease.explain import explain_prediction
from heart_disease.report import build_prediction_pdf, compare_with_dataset, readable_value

EXAMPLE = dict(
    age=54, sex=1, cp=4, trestbps=130, chol=240, fbs=0, thalach=150, exang=0, oldpeak=1.0
)


def test_readable_value():
    assert readable_value("cp", 4) == "Asymptomatic (4)"
    assert readable_value("oldpeak", 1.0) == "1"


def test_dataset_comparison_matches_hand_calculation(clean_df):
    table = compare_with_dataset(EXAMPLE, clean_df).set_index("Feature")
    expected = (clean_df["chol"] < 240).mean() * 100
    assert abs(table.loc["chol", "Percentile"] - expected) < 1e-9
    assert (
        table.loc["chol", "Compared with the dataset"] == f"Higher than {expected:.0f}% of records"
    )
    share = (clean_df["cp"] == 4).mean()
    assert table.loc["cp", "Compared with the dataset"] == f"{share:.0%} of records have this value"


def test_shap_values_add_up_to_the_probability(trained_models, split):
    X_train = split[0]
    row = pd.DataFrame([EXAMPLE], columns=FEATURES)
    model = trained_models["Logistic Regression"]
    base_value, contributions = explain_prediction(model, X_train, row)
    probability = model.predict_proba(row)[0, 1]
    assert abs(base_value + contributions.sum() - probability) < 1e-6


def test_pdf_is_created(trained_models, split, clean_df):
    X_train = split[0]
    row = pd.DataFrame([EXAMPLE], columns=FEATURES)
    model = trained_models["Logistic Regression"]
    base_value, contributions = explain_prediction(model, X_train, row)
    result = {
        "model": "Logistic Regression",
        "values": EXAMPLE,
        "probability": float(model.predict_proba(row)[0, 1]),
        "predicted": int(model.predict(row)[0]),
        "base_value": base_value,
        "contributions": contributions,
    }
    pdf = build_prediction_pdf(result, compare_with_dataset(EXAMPLE, clean_df))
    assert pdf.startswith(b"%PDF") and len(pdf) > 10_000
