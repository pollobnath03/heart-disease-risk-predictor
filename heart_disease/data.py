"""Data cleaning, binary target and the stratified train/test split.

TARGET CONVERSION
The UCI column `num` records diagnosis severity: 0 = no disease (less than 50 %
diameter narrowing), 1-4 = disease present. The proposal asks for a two-class
problem (present / absent), so:
        target = 1 if num > 0 else 0

Run from the project root to print the cleaning report:
        python -m heart_disease.data
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from heart_disease.config import (
    DATA_PATH,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VALID_CODES,
    VALID_RANGES,
)


def load_clean_data(path: Path = DATA_PATH, verbose: bool = False) -> pd.DataFrame:
    """Return a clean table with the 9 features and the binary target."""
    log = print if verbose else (lambda *args, **kwargs: None)

    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python -m heart_disease.download`.")

    df = pd.read_csv(path)
    log(f"Rows loaded: {len(df)}")

    # 1) Exact duplicate records (checked on ALL original columns, because two
    #    different patients may share the same values for only some columns).
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log(f"Duplicate rows removed: {duplicates}")

    # 2) Keep only the columns this project uses.
    unused = df.drop(columns=FEATURES + ["num"])
    unused_missing = unused.isna().sum()[lambda s: s > 0].to_dict()
    log(f"Missing values in UNUSED columns (no rows removed for these): {unused_missing}")
    df = df[FEATURES + ["num"]].apply(pd.to_numeric, errors="coerce")

    # 3) Rows with missing values in a used column are dropped.
    missing_rows = df.isna().any(axis=1)
    log(f"Rows removed for missing values in used columns: {int(missing_rows.sum())}")
    df = df[~missing_rows]

    # 4) Rows with impossible values are dropped.
    invalid = pd.Series(False, index=df.index)
    for column, (low, high) in VALID_RANGES.items():
        invalid |= ~df[column].between(low, high)
    for column, codes in VALID_CODES.items():
        invalid |= ~df[column].isin(codes)
    log(f"Rows removed for invalid values: {int(invalid.sum())}")
    df = df[~invalid].copy()

    # 5) Binary target (see the module docstring).
    df[TARGET] = (df["num"] > 0).astype(int)
    df = df.drop(columns="num")

    # Whole-number columns are stored as integers.
    integer_columns = [c for c in FEATURES if c != "oldpeak"]
    df[integer_columns] = df[integer_columns].astype(int)

    log(f"Clean rows: {len(df)}")
    log(f"Class distribution: {df[TARGET].value_counts().sort_index().to_dict()}")
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """Stratified 80/20 split: both parts keep the same class proportions.

    Returns X_train, X_test, y_train, y_test.
    """
    return train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    load_clean_data(verbose=True)
