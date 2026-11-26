"""Presenting ONE prediction: the shared wording, a comparison of the inputs
with the dataset, and a one-page PDF summary.

The PDF is drawn with matplotlib's object-oriented API (Figure, not pyplot),
which is the recommended way on a web server: no global state, no GUI backend.
"""

import io
import textwrap
from datetime import datetime

import pandas as pd
from matplotlib.figure import Figure

from heart_disease.config import (
    BLUE,
    CODE_LABELS,
    DISCLAIMER,
    FEATURE_LABELS,
    FEATURES,
    INK,
    LIGHT_GREY,
    MUTED,
    ORANGE,
    TARGET,
)


def readable_value(feature: str, value) -> str:
    """Show 'Asymptomatic (4)' instead of a bare code."""
    if feature in CODE_LABELS:
        return f"{CODE_LABELS[feature][int(value)]} ({int(value)})"
    return f"{value:g}"


def result_sentence(predicted: int) -> str:
    """The cautious wording used for the model output (proposal section 2)."""
    if predicted == 1:
        return "This input resembles patterns associated with heart disease in the dataset."
    return (
        "This input does not strongly resemble patterns associated with heart disease "
        "in the dataset."
    )


def compare_with_dataset(values: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Where each input falls compared with the dataset records.

    Numbers : percentile rank ("higher than 70 % of records") and the median of
              each class.
    Codes   : how common the same answer is, overall and in each class.
    """
    no_disease, disease = df[df[TARGET] == 0], df[df[TARGET] == 1]
    rows = []
    for feature in FEATURES:
        value = values[feature]
        if feature in CODE_LABELS:
            percentile = None
            text = f"{(df[feature] == value).mean():.0%} of records have this value"
            group_0 = f"{(no_disease[feature] == value).mean():.0%} have it"
            group_1 = f"{(disease[feature] == value).mean():.0%} have it"
        else:
            percentile = (df[feature] < value).mean() * 100  # share strictly below
            text = f"Higher than {percentile:.0f}% of records"
            group_0 = f"median {no_disease[feature].median():g}"
            group_1 = f"median {disease[feature].median():g}"
        rows.append(
            {
                "Feature": feature,
                "Attribute": FEATURE_LABELS[feature],
                "Your value": readable_value(feature, value),
                "Compared with the dataset": text,
                "No-disease group": group_0,
                "Disease group": group_1,
                "Percentile": percentile,
            }
        )
    return pd.DataFrame(rows)


def _wrap(text: str, width: int = 100) -> str:
    return textwrap.fill(text, width)


def build_prediction_pdf(result: dict, comparison: pd.DataFrame) -> bytes:
    """One A4 page: inputs, result, SHAP chart and the disclaimer. Returns PDF bytes."""
    figure = Figure(figsize=(8.27, 11.69))  # A4 portrait, in inches
    left = 0.07

    # Header
    figure.text(
        left,
        0.955,
        "Heart Disease Prediction — Result Summary",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    figure.text(
        left,
        0.935,
        f"Generated {datetime.now():%Y-%m-%d %H:%M} · Model: {result['model']} · "
        "Educational university project",
        fontsize=9,
        color=MUTED,
    )
    figure.text(
        left + 0.005,
        0.900,
        DISCLAIMER,
        fontsize=9,
        weight="bold",
        color="#8a3a12",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#fff4ec", "edgecolor": ORANGE},
    )

    # Result
    figure.text(
        left,
        0.855,
        f"Estimated probability of the 'heart disease' class: {result['probability']:.1%}",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    figure.text(
        left, 0.835, _wrap(result_sentence(result["predicted"])), fontsize=10.5, color=INK, va="top"
    )
    figure.text(
        left,
        0.812,
        _wrap(
            "This is a model output based on historical data, not a confirmed medical "
            "condition. The model can give false positives and false negatives."
        ),
        fontsize=9,
        color=MUTED,
        va="top",
    )

    # Inputs compared with the dataset
    figure.text(left, 0.765, "Submitted input", fontsize=12, weight="bold", color=INK)
    table_axis = figure.add_axes((left, 0.52, 0.86, 0.235))
    table_axis.axis("off")
    columns = ["Attribute", "Your value", "Compared with the dataset"]
    table = table_axis.table(
        cellText=comparison[columns].values.tolist(),
        colLabels=columns,
        colWidths=[0.40, 0.25, 0.35],
        cellLoc="left",
        loc="upper center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.45)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#e7e7e7")
        if row == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(BLUE)

    # SHAP explanation
    figure.text(
        left, 0.495, "Why did the model say this? (SHAP)", fontsize=12, weight="bold", color=INK
    )
    contributions = result.get("contributions")
    if result.get("base_value") is None or not isinstance(contributions, pd.Series):
        figure.text(
            left,
            0.47,
            "The explanation could not be computed for this prediction.",
            fontsize=10,
            color=MUTED,
        )
    else:
        figure.text(
            left,
            0.475,
            _wrap(
                f"Average probability on a sample of training records: {result['base_value']:.1%}. "
                f"Bars show how each input moved this prediction from that average to "
                f"{result['probability']:.1%}. Orange raises, blue lowers."
            ),
            fontsize=9,
            color=MUTED,
            va="top",
        )
        order = contributions.abs().sort_values().index
        labels = [f"{FEATURE_LABELS[f]} = {readable_value(f, result['values'][f])}" for f in order]
        points = contributions[order].values * 100
        chart = figure.add_axes((0.46, 0.15, 0.47, 0.28))
        chart.barh(labels, points, color=[ORANGE if v >= 0 else BLUE for v in points], height=0.65)
        chart.axvline(0, color=LIGHT_GREY, linewidth=1)
        chart.set_xlabel("Change in probability (percentage points)", fontsize=9)
        chart.tick_params(labelsize=8.5)
        chart.spines[["top", "right"]].set_visible(False)

    # Footer
    figure.text(
        left,
        0.090,
        _wrap(
            "Model associations, not medical causes. Dataset: UCI Heart Disease, Cleveland "
            "subset (303 records, 1988). Performance on a public dataset does not establish "
            "clinical validity. Do not start, stop or change any treatment based on this "
            "result.",
            110,
        ),
        fontsize=8,
        color=MUTED,
        va="top",
    )
    figure.text(left, 0.030, DISCLAIMER, fontsize=9, weight="bold", color=INK)

    buffer = io.BytesIO()
    figure.savefig(
        buffer, format="pdf", metadata={"Title": "Heart disease prediction summary (educational)"}
    )
    return buffer.getvalue()
