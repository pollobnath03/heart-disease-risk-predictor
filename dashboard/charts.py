"""Interactive Altair charts used by the pages (hover any mark for details).

Colours come from heart_disease.config, so they match the PNG figures and PDF.
"""

from math import pi

import altair as alt
import numpy as np
import pandas as pd

from heart_disease.config import (
    BLUE,
    CLASS_COLORS,
    CLASS_LABELS,
    CODE_LABELS,
    FEATURE_LABELS,
    METRIC_COLORS,
    MODEL_COLORS,
    NUMERIC_FEATURES,
    ORANGE,
)
from heart_disease.report import readable_value

# Neutral greys that read well on both light and dark backgrounds.
TRACK = "rgba(138, 151, 171, 0.28)"  # unfilled part of the gauge
NEUTRAL = "#8a97ab"  # whiskers, reference lines
LABEL = "#7f8ca3"  # value labels (contrast is acceptable on white and on dark navy)
# Charts placed inside cards use a transparent background so they blend with the card.
TRANSPARENT = "transparent"
GAUGE_WIDTH = 300  # also used by the HTML number drawn over the gauge


def gauge_chart(probability: float) -> alt.Chart:
    """Half-doughnut gauge of the predicted probability (orange at 50 % or more).

    The big number is drawn as HTML over the arc (components.gauge_value), so it
    uses the theme's text colour in both light and dark themes.
    """
    width, height = GAUGE_WIDTH, 170
    cx, cy = width / 2, height - 12  # centre of the half circle, near the bottom
    data = pd.DataFrame(
        {"part": ["value", "rest"], "share": [probability, 1 - probability], "order": [0, 1]}
    )
    color = ORANGE if probability >= 0.5 else BLUE
    arc = (
        alt.Chart(data)
        .mark_arc(innerRadius=92, outerRadius=128, cornerRadius=6, padAngle=0.01)
        .encode(
            theta=alt.Theta(
                "share:Q", stack=True, scale=alt.Scale(domain=[0, 1], range=[-pi / 2, pi / 2])
            ),
            color=alt.Color(
                "part:N",
                scale=alt.Scale(domain=["value", "rest"], range=[color, TRACK]),
                legend=None,
            ),
            order=alt.Order("order:Q"),
            x=alt.value(cx),
            y=alt.value(cy),
            tooltip=alt.value(None),
        )
    )
    return arc.properties(width=width, height=height, background=TRANSPARENT).configure_view(
        stroke=None
    )


def leaderboard_chart(table: pd.DataFrame, best: str) -> alt.LayerChart:
    """Nested-CV F1 of every model, best first; the selected model is highlighted."""
    data = table[["Model", "CV F1", "CV F1 std"]].sort_values("CV F1", ascending=False).copy()
    data["Status"] = np.where(data["Model"] == best, "Selected model", "Other models")
    data["low"], data["high"] = data["CV F1"] - data["CV F1 std"], data["CV F1"] + data["CV F1 std"]
    y = alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=200))
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=5, height=26)
        .encode(
            x=alt.X("CV F1:Q", scale=alt.Scale(domain=[0, 1]), title="Nested-CV F1 (± 1 std)"),
            y=y,
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Selected model", "Other models"], range=[BLUE, "#b8c7dc"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "Model",
                alt.Tooltip("CV F1:Q", format=".3f"),
                alt.Tooltip("CV F1 std:Q", title="std", format=".3f"),
            ],
        )
    )
    whiskers = (
        alt.Chart(data)
        .mark_rule(color=NEUTRAL, strokeWidth=1.5)
        .encode(x="low:Q", x2="high:Q", y=y)
    )
    labels = (
        alt.Chart(data)
        .mark_text(align="left", dx=8, fontWeight=600, color=LABEL)
        .encode(x="high:Q", y=y, text=alt.Text("CV F1:Q", format=".3f"))
    )
    return (bars + whiskers + labels).properties(height=alt.Step(46), background=TRANSPARENT)


def consensus_chart(probabilities: dict[str, float]) -> alt.LayerChart:
    """Probability from each of the four models for the same input."""
    data = pd.DataFrame({"Model": list(probabilities), "Probability": list(probabilities.values())})
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, height=24)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
                title="Probability of the 'heart disease' class",
            ),
            y=alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())),
                legend=None,
            ),
            tooltip=["Model", alt.Tooltip("Probability:Q", format=".1%")],
        )
    )
    # Separate layer (no colour encoding), so labels are not drawn in the bar colour.
    labels = (
        alt.Chart(data)
        .mark_text(align="left", dx=6, fontWeight=600, color=LABEL)
        .encode(
            x="Probability:Q",
            y=alt.Y("Model:N", sort=None),
            text=alt.Text("Probability:Q", format=".0%"),
        )
    )
    cutoff = (
        alt.Chart(pd.DataFrame({"x": [0.5]}))
        .mark_rule(strokeDash=[4, 4], color=NEUTRAL)
        .encode(x="x:Q")
    )
    return (bars + labels + cutoff).properties(height=alt.Step(46))  # 46 px per model row


def whatif_chart(curve: pd.DataFrame, feature: str, current: float, current_p: float) -> alt.Chart:
    """Probability as one numeric input changes, all other inputs held fixed."""
    label = FEATURE_LABELS[feature]
    line = (
        alt.Chart(curve)
        .mark_line(strokeWidth=3, color=BLUE)
        .encode(
            x=alt.X("value:Q", title=label),
            y=alt.Y(
                "probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
                title="Model probability",
            ),
            tooltip=[
                alt.Tooltip("value:Q", title=label, format=".1f"),
                alt.Tooltip("probability:Q", title="Probability", format=".1%"),
            ],
        )
    )
    cutoff = (
        alt.Chart(pd.DataFrame({"y": [0.5]}))
        .mark_rule(strokeDash=[4, 4], color=NEUTRAL)
        .encode(y="y:Q")
    )
    point = (
        alt.Chart(pd.DataFrame({"value": [current], "probability": [current_p]}))
        .mark_point(size=180, filled=True, color=ORANGE, stroke="white", strokeWidth=2, opacity=1)
        .encode(
            x="value:Q",
            y="probability:Q",
            tooltip=[
                alt.Tooltip("value:Q", title=f"Your {label}"),
                alt.Tooltip("probability:Q", title="Probability", format=".1%"),
            ],
        )
    )
    return (cutoff + line + point).properties(height=320)


METRIC_NAMES = list(METRIC_COLORS)
CLASS_SCALE = alt.Scale(
    domain=[CLASS_LABELS[0], CLASS_LABELS[1]], range=[CLASS_COLORS[0], CLASS_COLORS[1]]
)


def class_color() -> alt.Color:
    return alt.Color("Class:N", title=None, legend=alt.Legend(orient="top"), scale=CLASS_SCALE)


def shap_chart(contributions: pd.Series, values: dict) -> alt.Chart:
    """Horizontal bars: how much each input raised or lowered the probability."""
    table = pd.DataFrame(
        {
            "Feature": [
                f"{FEATURE_LABELS[f]} = {readable_value(f, values[f])}" for f in contributions.index
            ],
            "Contribution": contributions.values * 100,
        }
    )
    table["Direction"] = table["Contribution"].map(
        lambda v: "Raises probability" if v >= 0 else "Lowers probability"
    )
    table["Size"] = table["Contribution"].abs()
    return (
        alt.Chart(table)
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X("Contribution:Q", title="Change in probability (percentage points)"),
            y=alt.Y(
                "Feature:N",
                title=None,
                axis=alt.Axis(labelLimit=380),
                sort=alt.EncodingSortField(field="Size", order="descending"),
            ),
            color=alt.Color(
                "Direction:N",
                title=None,
                scale=alt.Scale(
                    domain=["Raises probability", "Lowers probability"], range=[ORANGE, BLUE]
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.1f")],
        )
        .properties(height=340)
    )


def percentile_chart(comparison: pd.DataFrame) -> alt.LayerChart:
    """Percentile rank (0-100) of each numeric input, with a dashed median line."""
    data = comparison.dropna(subset=["Percentile"])
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, height=20, color=BLUE)
        .encode(
            x=alt.X(
                "Percentile:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Percentile in the dataset (share of records with a lower value, %)",
            ),
            y=alt.Y("Attribute:N", title=None, sort=None, axis=alt.Axis(labelLimit=300)),
            tooltip=[
                "Attribute",
                "Your value",
                "Compared with the dataset",
                "No-disease group",
                "Disease group",
            ],
        )
    )
    median = (
        alt.Chart(pd.DataFrame({"x": [50]}))
        .mark_rule(strokeDash=[4, 4], color="#999999")
        .encode(x="x:Q")
    )
    return (bars + median).properties(height=220)


def metrics_chart(table: pd.DataFrame, prefix: str, best: str) -> alt.Chart:
    """Grouped bars of Accuracy/Precision/Recall/F1 per model ('Test' or 'CV')."""
    long = table.melt(
        id_vars="Model",
        value_vars=[f"{prefix} {m}" for m in METRIC_NAMES],
        var_name="Metric",
        value_name="Score",
    )
    long["Metric"] = long["Metric"].str.replace(f"{prefix} ", "", regex=False)
    long["Model"] = long["Model"].replace(best, f"{best} ★")
    return (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
            xOffset=alt.XOffset("Metric:N", sort=METRIC_NAMES),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Metric:N",
                sort=METRIC_NAMES,
                title=None,
                scale=alt.Scale(domain=METRIC_NAMES, range=list(METRIC_COLORS.values())),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")],
        )
        .properties(height=380)
    )


def class_balance_chart(counts: pd.Series) -> alt.Chart:
    balance = pd.DataFrame(
        {"Class": [CLASS_LABELS[i] for i in counts.index], "Records": counts.values}
    )
    return (
        alt.Chart(balance)
        .mark_bar(cornerRadiusEnd=4, height=28)
        .encode(
            x="Records:Q",
            y=alt.Y("Class:N", title=None, sort=None),
            color=class_color(),
            tooltip=["Class", "Records"],
        )
    )


def distribution_chart(df: pd.DataFrame, feature: str, target: str, bins: int) -> alt.Chart:
    """Histogram (numeric) or grouped bars (coded feature), split by class."""
    data = pd.DataFrame({"Value": df[feature], "Class": df[target].map(CLASS_LABELS)})
    if feature in NUMERIC_FEATURES:
        return (
            alt.Chart(data)
            .mark_bar(stroke="white", strokeWidth=1)
            .encode(
                x=alt.X("Value:Q", bin=alt.Bin(maxbins=bins), title=FEATURE_LABELS[feature]),
                y=alt.Y("count():Q", title="Records"),
                color=class_color(),
                tooltip=[
                    alt.Tooltip("Value:Q", bin=alt.Bin(maxbins=bins), title="Range"),
                    "Class:N",
                    alt.Tooltip("count():Q", title="Records"),
                ],
            )
        )
    data["Value"] = data["Value"].map(CODE_LABELS[feature])
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Value:N",
                sort=list(CODE_LABELS[feature].values()),
                title=FEATURE_LABELS[feature],
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset("Class:N"),
            y=alt.Y("count():Q", title="Records"),
            color=class_color(),
            tooltip=["Value:N", "Class:N", alt.Tooltip("count():Q", title="Records")],
        )
    )
