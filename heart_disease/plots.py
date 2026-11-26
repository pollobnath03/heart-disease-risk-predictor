"""Every figure saved to reports/figures/. Each function takes results that
heart_disease.evaluation has already computed and only draws them.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402

from heart_disease.config import (  # noqa: E402
    BLUE,
    FEATURE_LABELS,
    FIGURES_DIR,
    GREY,
    GRID,
    LIGHT_GREY,
    METRIC_COLORS,
    METRICS,
    MODEL_COLORS,
    RANDOM_STATE,
    TARGET_RECALL,
    slug,
)
from heart_disease.features import readable_column  # noqa: E402

sns.set_theme(style="white")


def _save(figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _tidy(axis, grid: str | None = None) -> None:
    """Shared look: no top/right frame, optional light grid behind the data."""
    axis.spines[["top", "right"]].set_visible(False)
    if grid:
        axis.grid(True, axis=grid, color=GRID)
        axis.set_axisbelow(True)


# ------------------------------------------------------------ comparison ----
def metrics_bar_chart(table: pd.DataFrame) -> None:
    """Grouped bar chart of the four test-set metrics."""
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(table))
    width = 0.2
    for i, metric in enumerate(METRICS.values()):
        bars = axis.bar(
            positions + (i - 1.5) * width,
            table[f"Test {metric}"],
            width,
            label=metric,
            color=METRIC_COLORS[metric],
            edgecolor="white",
            linewidth=1,
        )
        axis.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    axis.set_xticks(positions, table["Model"])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Test-set metrics by model")
    axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    _tidy(axis)
    _save(figure, "metrics_comparison.png")


def confusion_matrices(matrices: dict) -> None:
    """One PNG per model: confusion_matrix_<model>.png"""
    class_names = ["No disease", "Disease"]
    for name, matrix in matrices.items():
        figure, axis = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            vmin=0,
            linewidths=2,
            annot_kws={"size": 16},
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axis,
        )
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(f"{name} (test set)")
        _save(figure, f"confusion_matrix_{slug(name)}.png")


def roc_curves(curves: dict) -> None:
    """All ROC curves in one chart, with the chance diagonal."""
    figure, axis = plt.subplots(figsize=(6.5, 6))
    for name, curve in curves.items():
        axis.plot(
            curve["fpr"],
            curve["tpr"],
            color=MODEL_COLORS[name],
            linewidth=2,
            label=f"{name} (AUC = {curve['auc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], "--", color=LIGHT_GREY, linewidth=1.5, label="Chance (AUC = 0.500)")
    axis.set_xlim(-0.01, 1.01)
    axis.set_ylim(-0.01, 1.01)
    axis.set_aspect("equal")
    axis.set_xlabel("False positive rate (1 − specificity)")
    axis.set_ylabel("True positive rate (recall)")
    axis.set_title("ROC curves (test set)")
    axis.legend(loc="lower right", frameon=False, fontsize=9)
    _tidy(axis)
    _save(figure, "roc_curves.png")


def repeated_cv_boxplots(per_fold: dict) -> None:
    """Box plots of the 50 F1 and 50 AUC scores of each model."""
    names = list(per_fold)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric in zip(axes, ["F1", "AUC"], strict=True):
        boxes = axis.boxplot(
            [per_fold[n][metric] for n in names],
            patch_artist=True,
            widths=0.55,
            medianprops={"color": "#191919", "linewidth": 2},
            flierprops={"markersize": 4},
        )
        for patch, name in zip(boxes["boxes"], names, strict=True):
            patch.set_facecolor(MODEL_COLORS[name])
            patch.set_edgecolor("white")
        axis.set_xticks(range(1, len(names) + 1), [n.replace(" ", "\n") for n in names])
        axis.set_ylabel(metric)
        axis.set_title(f"{metric} over 50 folds (10 × 5 CV)")
        _tidy(axis, grid="y")
    _save(figure, "repeated_cv_boxplots.png")


def learning_curves(curves: pd.DataFrame) -> None:
    """2 x 2 grid: training (grey, dashed) vs validation (model colour) F1."""
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for axis, (name, data) in zip(axes.flat, curves.groupby("Model", sort=False), strict=True):
        sizes = data["Training records"]
        for prefix, color, style in [
            ("Training", GREY, "--"),
            ("Validation", MODEL_COLORS[name], "-"),
        ]:
            mean, std = data[f"{prefix} F1"], data[f"{prefix} F1 std"]
            axis.plot(
                sizes,
                mean,
                style,
                marker="o",
                markersize=5,
                linewidth=2,
                color=color,
                label=f"{prefix} F1",
            )
            axis.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.15)
        axis.set_title(name)
        axis.set_ylim(0.3, 1.02)
        axis.legend(loc="lower right", frameon=False, fontsize=9)
        _tidy(axis, grid="both")
    for axis in axes[1]:
        axis.set_xlabel("Number of training records")
    for axis in axes[:, 0]:
        axis.set_ylabel("F1")
    figure.suptitle("Learning curves (5-fold CV on training data)", fontsize=13)
    figure.tight_layout()
    _save(figure, "learning_curves.png")


def threshold_chart(table: pd.DataFrame, chosen: float, model_name: str) -> None:
    """Precision, recall and F1 against the decision threshold."""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for metric in ["Precision", "Recall", "F1"]:
        axis.plot(
            table["Threshold"],
            table[metric],
            marker="o",
            markersize=5,
            linewidth=2,
            color=METRIC_COLORS[metric],
            label=metric,
        )
    axis.axvline(0.5, color=GREY, linestyle="--", linewidth=1.5)
    axis.text(0.505, 0.04, "default 0.50", color=GREY, fontsize=9)
    axis.axvline(chosen, color=METRIC_COLORS["Recall"], linestyle=":", linewidth=1.5)
    axis.text(
        chosen - 0.005,
        0.04,
        f"recall ≥ {TARGET_RECALL:.0%}\n→ {chosen:.2f}",
        color=GREY,
        fontsize=9,
        ha="right",
    )
    axis.set_xlabel("Decision threshold (predict 'disease' if probability ≥ threshold)")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.03)
    axis.set_title(f"{model_name}: threshold analysis (out-of-fold, training data)")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    _tidy(axis, grid="both")
    _save(figure, f"threshold_analysis_{slug(model_name)}.png")


# -------------------------------------------------------- explainability ----
def feature_importance(pipeline, name: str) -> None:
    """Impurity-based importance of a tree model.

    The four one-hot chest-pain columns are added together so that the chart
    shows the 9 original attributes.
    """
    columns = pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = pd.Series(pipeline.named_steps["model"].feature_importances_, index=columns)
    importance.index = ["cp" if c.startswith("cp_") else c for c in importance.index]
    importance = importance.groupby(level=0).sum().sort_values()
    importance.index = [FEATURE_LABELS[c] for c in importance.index]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.barh(importance.index, importance.values, color=BLUE)
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axis.set_xlabel("Importance (share of total impurity reduction)")
    axis.set_title(f"{name} feature importance")
    _tidy(axis)
    _save(figure, f"feature_importance_{slug(name)}.png")


def shap_summary(pipeline, X_train, name: str) -> None:
    """SHAP summary (beeswarm) of a tree model, using the fast TreeExplainer."""
    preprocessor = pipeline.named_steps["preprocess"]
    transformed = preprocessor.transform(X_train)
    names = [readable_column(c) for c in preprocessor.get_feature_names_out()]

    values = shap.TreeExplainer(pipeline.named_steps["model"]).shap_values(transformed)
    # Binary classifiers return one set per class; keep class 1 (disease).
    values = values[1] if isinstance(values, list) else values[:, :, 1]

    shap.summary_plot(
        values,
        transformed,
        feature_names=names,
        show=False,
        max_display=len(names),
        rng=np.random.default_rng(RANDOM_STATE),
    )
    figure = plt.gcf()
    plt.title(f"SHAP summary - {name} (training data)")
    _save(figure, f"shap_summary_{slug(name)}.png")
