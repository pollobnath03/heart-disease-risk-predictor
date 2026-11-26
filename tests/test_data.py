"""Data loading, cleaning, target conversion and the train/test split."""

import pandas as pd

from heart_disease.config import DATA_PATH, FEATURES, RAW_COLUMNS, TARGET
from heart_disease.data import load_clean_data


def test_clean_data_shape_and_columns(clean_df):
    assert clean_df.shape == (303, len(FEATURES) + 1)
    assert list(clean_df.columns) == FEATURES + [TARGET]
    assert not clean_df.isna().any().any()


def test_target_is_num_greater_than_zero(clean_df):
    raw = pd.read_csv(DATA_PATH)
    assert set(clean_df[TARGET]) == {0, 1}
    assert (clean_df[TARGET].to_numpy() == (raw["num"] > 0).astype(int).to_numpy()).all()
    assert clean_df[TARGET].value_counts().to_dict() == {0: 164, 1: 139}


def test_cleaning_removes_duplicates_missing_and_invalid_rows(tmp_path):
    good = dict(zip(RAW_COLUMNS, [63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6, 0], strict=True))
    rows = [
        good,
        good,  # exact duplicate -> removed
        {**good, "age": 50, "chol": None},  # missing value in a used column -> removed
        {**good, "age": 51, "cp": 9},  # invalid chest-pain code -> removed
        {**good, "age": 52, "trestbps": 0},  # impossible blood pressure -> removed
        {**good, "age": 53, "ca": None, "num": 3},  # missing only in UNUSED column -> kept
    ]
    path = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    df = load_clean_data(path)
    assert df["age"].tolist() == [63, 53]
    assert df[TARGET].tolist() == [0, 1]


def test_split_is_stratified_80_20(split):
    X_train, X_test, y_train, y_test = split
    assert (len(X_train), len(X_test)) == (242, 61)
    assert abs(y_train.mean() - y_test.mean()) < 0.02  # same class balance
    assert not set(X_train.index) & set(X_test.index)  # no record in both
