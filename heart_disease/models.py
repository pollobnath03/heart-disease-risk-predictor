"""The four classifiers required by the proposal, each with its hyperparameter grid."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from heart_disease.config import RANDOM_STATE
from heart_disease.features import build_preprocessor


def build_models() -> dict[str, tuple[Pipeline, dict]]:
    """Return {model name: (pipeline, hyperparameter grid)}.

    Grid keys use the form <pipeline step>__<parameter>. For the SVM the SVC is
    wrapped inside CalibratedClassifierCV, hence model__estimator__C.
    """
    return {
        "Logistic Regression": (
            Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=True)),
                    ("model", LogisticRegression(max_iter=1000)),
                ]
            ),
            # C = inverse regularisation strength (small C = simpler model)
            {"model__C": [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 100]},
        ),
        "Decision Tree": (
            Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            # Depth and leaf size control how closely the tree fits the data
            {
                "model__max_depth": [2, 3, 4, 5, 6, 8, None],
                "model__min_samples_leaf": [1, 2, 5, 10, 20],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    ("model", RandomForestClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 3, 5],
            },
        ),
        # SVC alone gives no probabilities; CalibratedClassifierCV adds them.
        "SVM": (
            Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=True)),
                    ("model", CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)),
                ]
            ),
            # C = penalty for misclassified points; gamma = reach of each point
            {
                "model__estimator__C": [0.1, 0.3, 1, 3, 10, 30],
                "model__estimator__gamma": ["scale", 0.003, 0.01, 0.03, 0.1, 0.3],
            },
        ),
    }


def short_params(params: dict) -> str:
    """{'model__estimator__C': 3} -> 'C=3', for readable tables."""
    return ", ".join(f"{key.split('__')[-1]}={value}" for key, value in params.items())
