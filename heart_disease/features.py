"""Feature transformation: the ColumnTransformer used inside every model pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart_disease.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CODE_LABELS,
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    VALID_CODES,
)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Column-wise transformations.

    It is placed inside a Pipeline with the model, so it learns means, standard
    deviations and categories from TRAINING data only (no data leakage).
    Scaling is needed by Logistic Regression and SVM, not by tree models.
    """
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("numeric", numeric_step, NUMERIC_FEATURES),
            (
                "categorical",
                # Fixed categories, so all four chest-pain columns always exist.
                OneHotEncoder(categories=[VALID_CODES["cp"]], sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def readable_column(column: str) -> str:
    """Turn a transformed column such as 'cp_4' into a readable label."""
    if column.startswith("cp_"):
        return f"Chest pain: {CODE_LABELS['cp'][int(column.split('_')[1])]}"
    return FEATURE_LABELS[column]
