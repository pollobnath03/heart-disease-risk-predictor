"""Download the UCI Heart Disease (Cleveland) dataset into data/heart_cleveland.csv.

Primary source : the `ucimlrepo` package, fetch_ucirepo(id=45).
Fallback source: the raw processed.cleveland.data file on the UCI archive.

The CSV keeps the ORIGINAL data (13 attributes + `num`). Nothing is cleaned or
converted here; that is the job of heart_disease.data.

Run from the project root:  python -m heart_disease.download
"""

import pandas as pd

from heart_disease.config import DATA_PATH, RAW_COLUMNS

UCI_DATASET_ID = 45
FALLBACK_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
EXPECTED_ROWS = 303


def from_ucimlrepo() -> pd.DataFrame:
    """Fetch dataset id 45 and join the features with the target column `num`."""
    from ucimlrepo import fetch_ucirepo  # imported here: only needed for downloading

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    return df[RAW_COLUMNS]


def from_raw_file() -> pd.DataFrame:
    """Read the raw UCI file; it has no header row and '?' marks a missing value."""
    return pd.read_csv(FALLBACK_URL, header=None, names=RAW_COLUMNS, na_values="?")


def download_dataset() -> pd.DataFrame:
    """Download the data (with fallback), check it, and save it as CSV."""
    try:
        df, source = from_ucimlrepo(), f"ucimlrepo (id={UCI_DATASET_ID})"
    except Exception as error:  # network problem, API change, etc.
        print(f"ucimlrepo failed ({error}); trying the raw UCI file...")
        df, source = from_raw_file(), FALLBACK_URL

    # Safety check: make sure we really got the 303-row Cleveland data.
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    missing = df.isna().sum()
    print(f"Source : {source}")
    print(f"Saved  : {DATA_PATH}")
    print(f"Shape  : {df.shape}")
    print("Missing values per column:")
    print(missing[missing > 0].to_string() or "none")
    return df


if __name__ == "__main__":
    download_dataset()
