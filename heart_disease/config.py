"""Project-wide settings. Every other module imports its constants from here,
so a value (a path, a feature list, a colour) is defined in exactly one place.
"""

from pathlib import Path

# --------------------------------------------------------------------- paths --
ROOT = Path(__file__).resolve().parents[1]  # the repository root

DATA_PATH = ROOT / "data" / "heart_cleveland.csv"

MODELS_DIR = ROOT / "models"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

REPORTS_DIR = ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"

# ------------------------------------------------------------------ settings --
RANDOM_STATE = 42  # fixed seed -> reproducible splits, folds and models
TEST_SIZE = 0.20  # 80 / 20 train / test split
CV_FOLDS = 5  # folds for tuning, nested CV and learning curves
CV_REPEATS = 10  # repeated CV: 10 x 5 folds = 50 scores per model
TARGET_RECALL = 0.90  # threshold analysis: catch at least 90 % of disease cases

# ------------------------------------------------------------------ features --
# The 9 attributes listed in the project proposal (sections 1, 5.1 and 6).
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak"]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]  # standardised
CATEGORICAL_FEATURES = ["cp"]  # one-hot encoded
BINARY_FEATURES = ["sex", "fbs", "exang"]  # already 0/1, passed through
TARGET = "target"  # 1 = heart disease (num > 0), 0 = no heart disease

# All 14 columns of the raw UCI file (13 attributes + the diagnosis `num`).
RAW_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]  # fmt: skip

FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "thalach": "Maximum heart rate",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)",
}
# UCI encodings of the coded attributes.
CODE_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"},
    "exang": {0: "No", 1: "Yes"},
}
CLASS_LABELS = {0: "No heart disease", 1: "Heart disease"}

# Values outside these limits are treated as invalid (data-entry errors).
VALID_RANGES = {
    "age": (1, 120),
    "trestbps": (50, 300),
    "chol": (50, 700),
    "thalach": (50, 250),
    "oldpeak": (0, 10),
    "num": (0, 4),
}
VALID_CODES = {"sex": [0, 1], "cp": [1, 2, 3, 4], "fbs": [0, 1], "exang": [0, 1]}

# ------------------------------------------------------------------- metrics --
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"}
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"]

# -------------------------------------------------------------------- colours --
# Colour-blind-safe categorical palette, used by the PNG figures, the
# dashboard charts and the PDF, so the whole project looks consistent.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GREY, LIGHT_GREY, GRID = "#191919", "#666666", "#666666", "#c2c2c2", "#e7e7e7"
CLASS_COLORS = {0: BLUE, 1: ORANGE}  # no disease / disease
METRIC_COLORS = dict(zip(METRICS.values(), [BLUE, ORANGE, AQUA, YELLOW], strict=True))
MODEL_COLORS = dict(zip(MODEL_NAMES, [BLUE, ORANGE, AQUA, YELLOW], strict=True))


# ---------------------------------------------------------------- disclaimer --
DISCLAIMER = (
    "Educational use only — not a medical diagnosis. Consult a qualified healthcare professional."
)


def slug(name: str) -> str:
    """'Logistic Regression' -> 'logistic_regression' (used in file names)."""
    return name.lower().replace(" ", "_")
