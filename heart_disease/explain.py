"""SHAP explanation for ONE prediction, usable with any of the four models.

SHAP splits the difference between "average predicted probability on a sample of
training patients" (the base value) and "predicted probability for this input"
into one contribution per feature:

        base value + sum(contributions) = predicted probability

We use SHAP's Exact explainer on the 9 ORIGINAL inputs. With 9 features there
are only 2^9 = 512 feature combinations, so exact values are fast to compute.

These values describe how the MODEL behaves; they are not medical causes.
"""

import pandas as pd
import shap

from heart_disease.config import FEATURES, RANDOM_STATE

BACKGROUND_ROWS = 100


def explain_prediction(pipeline, X_train: pd.DataFrame, row: pd.DataFrame):
    """Return (base_value, contributions) for the single-row DataFrame `row`."""
    background = (
        X_train[FEATURES]
        .sample(min(BACKGROUND_ROWS, len(X_train)), random_state=RANDOM_STATE)
        .astype(float)
    )

    def probability_of_disease(values):
        # SHAP passes plain arrays; the pipeline expects named columns.
        frame = pd.DataFrame(values, columns=FEATURES)
        return pipeline.predict_proba(frame)[:, 1]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.explainers.Exact(probability_of_disease, masker)
    result = explainer(row[FEATURES].astype(float))

    contributions = pd.Series(result.values[0], index=FEATURES)
    return float(result.base_values[0]), contributions
