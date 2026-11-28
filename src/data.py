"""Loading, cleaning and splitting of the raw marketing campaign dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as cfg


def load_raw(path=None) -> pd.DataFrame:
    """Read the semicolon-separated source file and parse the signup date."""
    path = path or cfg.RAW_DATA_PATH
    df = pd.read_csv(path, sep=cfg.RAW_DATA_SEP)
    if "Dt_Customer" in df.columns:
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], errors="coerce")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the noisy categories of the two categorical columns.

    `Marital_Status` arrives with eight levels, four of which are either joke
    entries (`YOLO`, `Absurd`) or single-person synonyms (`Widow`, `Alone`),
    and `2n Cycle` is the European equivalent of a Master's degree. Collapsing
    them keeps the one-hot and ordinal encodings small and stable.
    """
    df = df.copy()

    if "Marital_Status" in df.columns:
        df["Marital_Status"] = df["Marital_Status"].replace(
            cfg.MARITAL_TO_SINGLE, "Single"
        )
        df["Marital_Status"] = df["Marital_Status"].replace(
            cfg.MARITAL_TO_MARRIED, "Married"
        )

    if "Education" in df.columns:
        df["Education"] = df["Education"].replace(cfg.EDUCATION_TO_MASTER, "Master")

    if "Dt_Customer" in df.columns and not pd.api.types.is_datetime64_any_dtype(
        df["Dt_Customer"]
    ):
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], errors="coerce")

    return df


def split(df: pd.DataFrame):
    """Stratified 75/25 split, matching the notebook (1680 train / 560 test)."""
    train, test = train_test_split(
        df,
        test_size=cfg.TEST_SIZE,
        stratify=df[[cfg.TARGET]],
        random_state=cfg.RANDOM_STATE,
    )
    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def trim_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the handful of impossible rows. Training split only.

    Birth years in the 1890s imply customers well over 110 years old, and a
    single record reports an income of $666,666 — an order of magnitude above
    the next highest. Both are data-entry artefacts, not a long tail, so they
    are removed rather than winsorised.
    """
    before = len(df)
    df = df[~(df["Year_Birth"] <= cfg.MIN_VALID_YEAR_BIRTH)]
    df = df[~(df["Income"] >= cfg.MAX_VALID_INCOME)]
    df = df.reset_index(drop=True)
    df.attrs["rows_trimmed"] = before - len(df)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Headline numbers used on the dashboard home page."""
    exact_duplicates = int(df.duplicated().sum())
    content_duplicates = int(
        df.duplicated(subset=[c for c in df.columns if c != cfg.ID_COL]).sum()
    )
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "response_rate": float(df[cfg.TARGET].mean()) if cfg.TARGET in df else None,
        "missing_income": int(df["Income"].isna().sum()) if "Income" in df else 0,
        "exact_duplicates": exact_duplicates,
        "duplicates_ignoring_id": content_duplicates,
    }
