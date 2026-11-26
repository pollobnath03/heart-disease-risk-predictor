"""Model Comparison page: overview, ROC/AUC, repeated CV, learning curves, thresholds."""

import pandas as pd
import streamlit as st

from dashboard import charts, components
from dashboard.loaders import get_models, get_table, show_figure
from heart_disease.config import slug

SCORE_FORMAT = "{:.3f}"


def overview(table: pd.DataFrame, best: str) -> None:
    st.caption(
        "CV columns = nested cross-validation (hyperparameters tuned with GridSearchCV "
        "inside each outer fold). 'Tuning F1' is GridSearchCV's own best score, which is "
        "optimistic because the parameters were chosen to maximise it."
    )
    text_columns = ("Model", "Best params", "TN", "FP", "FN", "TP")
    score_columns = [c for c in table.columns if c not in text_columns]

    def highlight(row):
        style = "background-color: #cce3fd; color: #191919" if row["Model"] == best else ""
        return [style] * len(row)

    st.dataframe(
        table.style.apply(highlight, axis=1).format(dict.fromkeys(score_columns, SCORE_FORMAT)),
        hide_index=True,
        width="stretch",
    )

    source = st.radio("Scores from", ["Test set", "Cross-validation"], horizontal=True)
    prefix = "Test" if source == "Test set" else "CV"
    st.altair_chart(charts.metrics_chart(table, prefix, best), width="stretch")
    st.caption("★ = selected model")

    st.markdown("##### Confusion matrices (test set)")
    columns = st.columns(2)
    for i, name in enumerate(table["Model"]):
        with columns[i % 2]:
            st.markdown(f"**{name}** ★ selected" if name == best else f"**{name}**")
            show_figure(f"confusion_matrix_{slug(name)}.png")


def roc(table: pd.DataFrame) -> None:
    st.markdown(
        "The ROC curve plots recall against the false-positive rate at **every** threshold, "
        "so it compares the models independently of the 0.5 cut-off. AUC is the area under "
        "the curve: 1.0 = perfect ranking, 0.5 = chance."
    )
    show_figure("roc_curves.png")
    repeated = get_table("repeated_cv.csv")
    if repeated is None or "Test AUC" not in table:
        return
    auc = table[["Model", "Test AUC"]].merge(repeated[["Model", "AUC mean", "AUC std"]])
    auc["10×5 CV AUC"] = [
        f"{m:.3f} ± {s:.3f}" for m, s in zip(auc["AUC mean"], auc["AUC std"], strict=True)
    ]
    st.dataframe(
        auc[["Model", "Test AUC", "10×5 CV AUC"]].style.format({"Test AUC": SCORE_FORMAT}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Test AUC is higher than CV AUC for every model: the 61-record test set happens to "
        "be relatively easy. The CV value is the more realistic estimate."
    )


def repeated_cv() -> None:
    repeated = get_table("repeated_cv.csv")
    if repeated is None:
        return
    st.markdown(
        "The 5-fold split is repeated **10 times** with different shuffles, giving 50 scores "
        "per model. This is more reliable than one 61-record test set."
    )
    summary = pd.DataFrame({"Model": repeated["Model"]})
    for metric in ["Accuracy", "Precision", "Recall", "F1", "AUC"]:
        summary[metric] = [
            f"{m:.3f} ± {s:.3f}"
            for m, s in zip(repeated[f"{metric} mean"], repeated[f"{metric} std"], strict=True)
        ]
    st.dataframe(summary, hide_index=True, width="stretch")
    show_figure("repeated_cv_boxplots.png")
    st.caption(
        "Mean ± standard deviation over 50 folds. Hyperparameters were tuned on the same "
        "training data, so these can be slightly optimistic; model selection therefore uses "
        "the nested-CV F1 instead."
    )


def learning() -> None:
    st.markdown(
        "Training F1 (grey, dashed) vs validation F1 (coloured) as the training set grows. "
        "A **large gap** means over-fitting; a validation line that is **still rising** means "
        "more data would probably help."
    )
    show_figure("learning_curves.png")
    curves = get_table("learning_curves.csv")
    if curves is None:
        return
    final = curves.groupby("Model", sort=False).last().reset_index()
    final["Gap"] = final["Training F1"] - final["Validation F1"]
    columns = ["Model", "Training records", "Training F1", "Validation F1", "Gap"]
    st.dataframe(
        final[columns].style.format(
            dict.fromkeys(["Training F1", "Validation F1", "Gap"], SCORE_FORMAT)
        ),
        hide_index=True,
        width="stretch",
    )
    worst = final.loc[final["Gap"].idxmax()]
    st.info(
        f"The largest gap is **{worst['Model']}** ({worst['Gap']:.2f}): it fits the training "
        f"data much better than new data, i.e. it over-fits even after tuning. Validation "
        f"curves are fairly flat at the end, so a bigger dataset would help a little, not "
        f"dramatically."
    )


def threshold(metadata: dict) -> None:
    info = metadata.get("threshold_analysis")
    table = get_table("threshold_analysis.csv")
    test = get_table("threshold_test.csv")
    if info is None or table is None or test is None:
        return
    chosen = info["recall_threshold"]
    st.markdown(
        f"A model predicts 'disease' when its probability is above a **threshold**. Lowering "
        f"it catches more disease cases (higher recall) at the cost of more false alarms "
        f"(lower precision). In a screening setting a missed patient is usually worse than a "
        f"false alarm, so we look for the threshold that reaches "
        f"**recall ≥ {info['target_recall']:.0%}**."
    )
    show_figure(f"threshold_analysis_{slug(info['model'])}.png")

    by_threshold = table.set_index("Threshold")
    default, low = by_threshold.loc[0.5], by_threshold.loc[chosen]
    st.info(
        f"**{info['model']}**, out-of-fold on the training data: at threshold **{chosen:.2f}** "
        f"recall rises from {default['Recall']:.0%} to {low['Recall']:.0%} (missed cases "
        f"{int(default['FN'])} → {int(low['FN'])}), while false alarms rise from "
        f"{int(default['FP'])} to {int(low['FP'])}."
    )
    rates = ["Precision", "Recall", "F1", "Specificity", "Accuracy"]
    st.markdown("##### Checked once on the test set")
    st.dataframe(
        test.drop(columns="Threshold").style.format(dict.fromkeys(rates, SCORE_FORMAT)),
        hide_index=True,
        width="stretch",
    )
    with st.expander("All thresholds (out-of-fold, training data)"):
        st.dataframe(
            table.style.format(dict.fromkeys(rates, SCORE_FORMAT)).format(
                "{:.2f}", subset=["Threshold"]
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        f"The threshold was chosen using training data only. The Predict page keeps the "
        f"standard {info['app_threshold']:.2f} threshold; this is an analysis, not a clinical "
        f"recommendation."
    )


def render() -> None:
    components.page_header(
        "Model Comparison", "How the four algorithms performed, and why one was selected", "chart"
    )
    _, metadata = get_models()
    table = get_table("model_comparison.csv")
    if table is None:
        st.stop()
    best = metadata["best_model"]

    st.success(
        f"Selected model: **{best}** — highest {metadata['selection_metric']}.",
        icon=":material/emoji_events:",
    )
    st.caption(
        f"Stratified 80/20 split (random_state={metadata['random_state']}): "
        f"{metadata['n_train']} training and {metadata['n_test']} test records. With a test "
        f"set this small, one record changes accuracy by about {1 / metadata['n_test']:.1%}."
    )

    tabs = st.tabs(
        ["Overview", "ROC & AUC", "Repeated CV", "Learning curves", "Threshold analysis"]
    )
    with tabs[0]:
        overview(table, best)
    with tabs[1]:
        roc(table)
    with tabs[2]:
        repeated_cv()
    with tabs[3]:
        learning()
    with tabs[4]:
        threshold(metadata)
