"""Model evaluation. These functions only COMPUTE results (tables, scores);
drawing them is the job of heart_disease.plots.

Selection rule: the best model has the highest nested-CV F1 (see
nested_cv_and_test). Everything after that is extra analysis and does not
change the selection.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
)

from heart_disease.config import CV_FOLDS, CV_REPEATS, METRICS, RANDOM_STATE, TARGET_RECALL
from heart_disease.models import short_params


def _folds(seed: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


# ------------------------------------------------------- main evaluation ----
def nested_cv_and_test(models: dict, X_train, X_test, y_train, y_test):
    """Tune, nested-cross-validate, fit and test every model.

    1. GridSearchCV (inner 5-fold CV, F1) chooses the hyperparameters.
    2. Nested CV: the whole GridSearchCV is evaluated with an OUTER 5-fold CV.
       Each outer fold tunes on 4/5 of the training data and is scored on the
       1/5 it never saw - an honest estimate. GridSearchCV's own best score is
       optimistic, because the parameters were chosen to maximise it.
    3. Tune once more on all training data and evaluate ONCE on the test set.

    Returns (results table, confusion matrices, fitted pipelines, tuning table).
    """
    inner = _folds(RANDOM_STATE)
    outer = _folds(RANDOM_STATE + 1)  # different seed: folds not aligned with inner ones
    rows, matrices, fitted, tuning = [], {}, {}, []

    for name, (pipeline, grid) in models.items():
        print(f"  tuning {name} ...", flush=True)
        search = GridSearchCV(pipeline, grid, scoring="f1", cv=inner, n_jobs=-1)
        scores = cross_validate(search, X_train, y_train, cv=outer, scoring=list(METRICS))

        search.fit(X_train, y_train)  # best_estimator_ is refitted on all training data
        fitted[name] = search.best_estimator_
        results = pd.DataFrame(search.cv_results_)
        tuning.append(
            pd.DataFrame(
                {
                    "Model": name,
                    "Parameters": results["params"].map(short_params),
                    "Mean CV F1": results["mean_test_score"],
                    "Std CV F1": results["std_test_score"],
                    "Rank": results["rank_test_score"],
                }
            ).sort_values("Rank")
        )

        predicted = fitted[name].predict(X_test)
        matrices[name] = confusion_matrix(y_test, predicted, labels=[0, 1])
        tn, fp, fn, tp = matrices[name].ravel()

        row = {"Model": name, "Best params": short_params(search.best_params_)}
        for metric, label in METRICS.items():
            row[f"CV {label}"] = scores[f"test_{metric}"].mean()
        row["CV F1 std"] = scores["test_f1"].std()
        row["Tuning F1"] = search.best_score_  # optimistic; shown for comparison
        row["Test Accuracy"] = accuracy_score(y_test, predicted)
        row["Test Precision"] = precision_score(y_test, predicted, zero_division=0)
        row["Test Recall"] = recall_score(y_test, predicted)
        row["Test F1"] = f1_score(y_test, predicted)
        row.update({"TN": tn, "FP": fp, "FN": fn, "TP": tp})
        rows.append(row)

    return pd.DataFrame(rows), matrices, fitted, pd.concat(tuning, ignore_index=True)


def select_best(table: pd.DataFrame) -> str:
    """Highest nested-CV F1 wins; CV recall breaks a tie. Never the test score."""
    return table.sort_values(["CV F1", "CV Recall"], ascending=False).iloc[0]["Model"]


# ------------------------------------------------------- extra analysis ----
def roc_data(models: dict, X_test, y_test) -> dict:
    """ROC curve points and AUC of every model on the test set.

    The ROC curve shows recall (true positive rate) against the false positive
    rate for EVERY threshold. AUC = area under it: 1.0 perfect, 0.5 chance.
    Returns {model: {"fpr", "tpr", "auc"}}.
    """
    curves = {}
    for name, pipeline in models.items():
        probability = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probability)
        curves[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_score(y_test, probability)}
    return curves


def repeated_cv(models: dict, X_train, y_train):
    """10 x 5 repeated stratified CV of the tuned pipelines on the training data.

    Repeating the 5-fold split 10 times with different shuffles gives 50 scores
    per model, so the mean is more stable and the std shows the spread.
    Note: the hyperparameters were tuned on this same training data, so these
    scores can be slightly optimistic - selection therefore uses nested CV.

    Returns (summary table, {model: {"F1": scores, "AUC": scores}}).
    """
    folds = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )
    names = {**METRICS, "roc_auc": "AUC"}
    rows, per_fold = [], {}
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=folds, scoring=list(names), n_jobs=-1
        )
        row = {"Model": name}
        for metric, label in names.items():
            row[f"{label} mean"] = scores[f"test_{metric}"].mean()
            row[f"{label} std"] = scores[f"test_{metric}"].std()
        rows.append(row)
        per_fold[name] = {"F1": scores["test_f1"], "AUC": scores["test_roc_auc"]}
    return pd.DataFrame(rows), per_fold


def learning_curves(models: dict, X_train, y_train) -> pd.DataFrame:
    """Training and validation F1 (mean and std over 5 folds) for 8 training sizes.

    A large gap between the two = over-fitting; a validation score that is
    still rising at the largest size = more data would probably help.
    """
    rows = []
    for name, pipeline in models.items():
        sizes, train_scores, val_scores = learning_curve(
            pipeline,
            X_train,
            y_train,
            cv=_folds(),
            scoring="f1",
            train_sizes=np.linspace(0.2, 1.0, 8),
            n_jobs=-1,
        )
        for i, size in enumerate(sizes):
            rows.append(
                {
                    "Model": name,
                    "Training records": int(size),
                    "Training F1": train_scores[i].mean(),
                    "Training F1 std": train_scores[i].std(),
                    "Validation F1": val_scores[i].mean(),
                    "Validation F1 std": val_scores[i].std(),
                }
            )
    return pd.DataFrame(rows)


def metrics_at_threshold(y_true, probability, threshold: float) -> dict:
    """Classify 'disease' when probability >= threshold and score the result."""
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall": recall_score(y_true, predicted, zero_division=0),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "Specificity": tn / (tn + fp),
        "Accuracy": accuracy_score(y_true, predicted),
        "FP": int(fp),
        "FN": int(fn),
    }


def threshold_analysis(pipeline, X_train, y_train, X_test, y_test):
    """Precision / recall / F1 of one model at thresholds 0.10 ... 0.90.

    Probabilities are OUT-OF-FOLD predictions on the training data
    (cross_val_predict): each record is predicted by a model that did not see
    it. The recall-oriented threshold is therefore chosen without the test set,
    then checked ONCE on it. The dashboard keeps the standard 0.5 threshold.

    Returns (training table, test table, recall-oriented threshold).
    """
    out_of_fold = cross_val_predict(
        pipeline, X_train, y_train, cv=_folds(), method="predict_proba"
    )[:, 1]
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    table = pd.DataFrame([metrics_at_threshold(y_train, out_of_fold, t) for t in thresholds])

    # Highest threshold that still reaches the target recall = the fewest false
    # alarms among the thresholds that catch enough disease cases.
    chosen = float(table.loc[table["Recall"] >= TARGET_RECALL, "Threshold"].max())

    test_probability = pipeline.predict_proba(X_test)[:, 1]
    test_table = pd.DataFrame(
        [
            {"Setting": "Default (0.50)", **metrics_at_threshold(y_test, test_probability, 0.5)},
            {
                "Setting": f"Recall-oriented ({chosen:.2f})",
                **metrics_at_threshold(y_test, test_probability, chosen),
            },
        ]
    )
    return table, test_table, chosen
