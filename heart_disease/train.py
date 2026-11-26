"""The full training pipeline: train, evaluate, select, analyse and save.

Steps
  1. Load the clean data and make a stratified 80/20 split.
  2. Tune each model with GridSearchCV and estimate it with nested CV.
  3. Select the best model by nested-CV F1 (never by the test score).
  4. Extra analysis: ROC/AUC, repeated CV, learning curves, thresholds.
  5. Save tables (reports/tables), figures (reports/figures) and models (models/).

Run from the project root:  python -m heart_disease.train
"""

import json

import joblib
import pandas as pd
import sklearn

from heart_disease import evaluation, plots
from heart_disease.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    FEATURES,
    METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET,
    TARGET_RECALL,
)
from heart_disease.data import load_clean_data, split_data
from heart_disease.models import build_models

THRESHOLD_MODEL = "Logistic Regression"  # model used for the threshold analysis

pd.set_option("display.width", 200)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format="{:.3f}".format))


def save_table(table: pd.DataFrame, filename: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES_DIR / filename, index=False)


def mean_std(table: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Format 'X mean' / 'X std' column pairs as 'mean ± std' strings."""
    summary = pd.DataFrame({"Model": table["Model"]})
    for m in metrics:
        pairs = zip(table[f"{m} mean"], table[f"{m} std"], strict=True)
        summary[m] = [f"{a:.3f} ± {b:.3f}" for a, b in pairs]
    return summary


def main() -> None:
    # 1. Data ------------------------------------------------------------------
    section("1. Data")
    df = load_clean_data(verbose=True)
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train: {len(X_train)} rows {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test : {len(X_test)} rows {y_test.value_counts().sort_index().to_dict()}")

    # 2. Tuning, nested CV and test evaluation ---------------------------------
    section("2. Tuning (GridSearchCV) + nested cross-validation + test set")
    table, matrices, models, tuning = evaluation.nested_cv_and_test(
        build_models(), X_train, X_test, y_train, y_test
    )

    # 3. Selection -------------------------------------------------------------
    best_name = evaluation.select_best(table)

    # 4. Extra analysis (does not change the selection) ------------------------
    section("3. Extra analysis")
    print("  ROC curves, repeated CV, learning curves, threshold analysis ...", flush=True)
    curves = evaluation.roc_data(models, X_test, y_test)
    table.insert(
        table.columns.get_loc("TN"), "Test AUC", table["Model"].map(lambda n: curves[n]["auc"])
    )
    repeated, per_fold = evaluation.repeated_cv(models, X_train, y_train)
    learning = evaluation.learning_curves(models, X_train, y_train)
    thresholds, threshold_test, recall_threshold = evaluation.threshold_analysis(
        models[THRESHOLD_MODEL], X_train, y_train, X_test, y_test
    )

    # 5. Save everything -------------------------------------------------------
    save_table(table, "model_comparison.csv")
    save_table(tuning, "tuning_results.csv")
    save_table(repeated, "repeated_cv.csv")
    save_table(learning, "learning_curves.csv")
    save_table(thresholds, "threshold_analysis.csv")
    save_table(threshold_test, "threshold_test.csv")

    plots.metrics_bar_chart(table)
    plots.confusion_matrices(matrices)
    plots.roc_curves(curves)
    plots.repeated_cv_boxplots(per_fold)
    plots.learning_curves(learning)
    plots.threshold_chart(thresholds, recall_threshold, THRESHOLD_MODEL)
    for name in ["Random Forest", "Decision Tree"]:
        plots.feature_importance(models[name], name)
    plots.shap_summary(models["Random Forest"], X_train, "Random Forest")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(models, ALL_MODELS_PATH)
    joblib.dump(models[best_name], BEST_MODEL_PATH)
    metadata = {
        "best_model": best_name,
        "selection_metric": (
            "mean F1 over nested cross-validation on training data "
            "(outer 5-fold; GridSearchCV tuning in inner 5-fold)"
        ),
        "features": FEATURES,
        "models": list(models),
        "best_params": dict(zip(table["Model"], table["Best params"], strict=True)),
        "threshold_analysis": {
            "model": THRESHOLD_MODEL,
            "target_recall": TARGET_RECALL,
            "recall_threshold": recall_threshold,
            "app_threshold": 0.5,
        },
        "target": "target = 1 if num > 0 else 0",
        "random_state": RANDOM_STATE,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "sklearn_version": sklearn.__version__,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Results ------------------------------------------------------------------
    section("Results")
    print("Best hyperparameters (GridSearchCV on all training data):")
    show(table[["Model", "Best params", "Tuning F1"]])
    print("\nNested cross-validation (training data, mean of 5 outer folds):")
    show(table[["Model", "CV Accuracy", "CV Precision", "CV Recall", "CV F1", "CV F1 std"]])
    print("\nTest set:")
    show(
        table[
            [
                "Model",
                "Test Accuracy",
                "Test Precision",
                "Test Recall",
                "Test F1",
                "Test AUC",
                "TN",
                "FP",
                "FN",
                "TP",
            ]
        ]
    )
    print("\nRepeated CV (10 x 5 folds, training data), mean ± std:")
    show(mean_std(repeated, ["Accuracy", "Precision", "Recall", "F1", "AUC"]))
    print("\nLearning curves, at the full training size:")
    final = learning.groupby("Model", sort=False).last().reset_index()
    final["Gap"] = final["Training F1"] - final["Validation F1"]
    show(final[["Model", "Training records", "Training F1", "Validation F1", "Gap"]])
    print(f"\nThreshold analysis ({THRESHOLD_MODEL}, out-of-fold on training data):")
    show(thresholds)
    print(f"Recall-oriented threshold (recall >= {TARGET_RECALL:.0%}): {recall_threshold:.2f}")
    print("Checked once on the test set:")
    show(threshold_test.drop(columns="Threshold"))

    section(f"Selected model (highest nested-CV F1): {best_name}")
    print(f"Tables : {TABLES_DIR}\nFigures: {plots.FIGURES_DIR}\nModels : {MODELS_DIR}")


if __name__ == "__main__":
    main()
