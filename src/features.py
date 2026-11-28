"""Feature engineering.

This module is the single source of truth for derived features: both
`scripts/train.py` and the Streamlit app import `add_engineered_features`, so
the prediction form can never drift away from the columns the model saw during
training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def age_group(age: float) -> str:
    """Three-band age grouping used throughout the analysis."""
    if age > 45:
        return "Senior Adult"
    if age > 30:
        return "Adult"
    return "Young Adult"


def income_segment(income, q1: float, q3: float) -> str:
    """Quartile-based income tier. `q1`/`q3` are learned on the training split."""
    if income is None or pd.isna(income):
        return "None"
    if income >= q3:
        return "High"
    if income >= q1:
        return "Medium"
    return "Low"


def recency_score(recency: float, bands=None) -> int:
    """Map days-since-last-purchase onto a 0-4 freshness score (higher = fresher)."""
    bands = bands or cfg.RECENCY_BANDS
    for score, cutoff in enumerate(bands):
        if recency <= cutoff:
            return len(bands) - score
    return 0


def add_engineered_features(
    df: pd.DataFrame,
    income_q1: float | None = None,
    income_q3: float | None = None,
) -> pd.DataFrame:
    """Add every derived column used by the models and by the dashboard.

    Parameters
    ----------
    df
        Cleaned frame holding at least the columns in ``cfg.RAW_INPUT_FEATURES``.
    income_q1, income_q3
        Income quartiles used for the ``Income_sgmt`` tier. Pass the values
        learned at training time; if omitted they are computed from ``df``,
        which is only appropriate when ``df`` is the training split itself.
    """
    df = df.copy()

    # --- customer demographics ------------------------------------------- #
    df["Age"] = cfg.REFERENCE_YEAR - df["Year_Birth"]
    df["Age_group"] = df["Age"].apply(age_group)
    df["Has_child"] = np.where(df["Kidhome"] + df["Teenhome"] > 0, 1, 0)
    df["Dependents"] = df["Kidhome"] + df["Teenhome"]

    # --- tenure, in months since the first purchase ----------------------- #
    dt = pd.to_datetime(df["Dt_Customer"], errors="coerce")
    df["Lifetime"] = (cfg.REFERENCE_YEAR - dt.dt.year) * 12 + dt.dt.month
    df["Month_joined"] = dt.dt.month

    # --- spending --------------------------------------------------------- #
    df["Spending"] = df[cfg.PRODUCT_COLS].sum(axis=1)
    # Staples versus discretionary baskets.
    df["Primer_purchase"] = (
        df["MntFruits"] + df["MntMeatProducts"] + df["MntFishProducts"]
    )
    df["Tersier_purchase"] = (
        df["MntWines"] + df["MntSweetProducts"] + df["MntGoldProds"]
    )

    # --- purchase behaviour ----------------------------------------------- #
    df["Total_Purchases"] = df[cfg.PURCHASE_COLS].sum(axis=1)
    df["Conversion_rate_web"] = np.round(
        df["Total_Purchases"] / df["NumWebVisitsMonth"].replace(0, np.nan), 2
    )
    df["Conversion_rate_web"] = (
        df["Conversion_rate_web"].replace([np.inf, -np.inf], 0).fillna(0)
    )

    # --- past campaign engagement ----------------------------------------- #
    campaign_cols = [c for c in cfg.CAMPAIGN_COLS if c in df.columns]
    df["Total_Cmp"] = df[campaign_cols].astype("int64").sum(axis=1)
    df["Ever_Accept"] = (df["Total_Cmp"] >= 1).astype(int)
    df["Total_revenue"] = df["Total_Cmp"] * cfg.Z_REVENUE

    # --- tiers ------------------------------------------------------------- #
    if income_q1 is None:
        income_q1 = float(df["Income"].quantile(0.25))
    if income_q3 is None:
        income_q3 = float(df["Income"].quantile(0.75))
    df["Income_sgmt"] = df["Income"].apply(
        lambda x: income_segment(x, income_q1, income_q3)
    )
    df["Recency_sgmt"] = df["Recency"].apply(recency_score)

    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the categorical columns into the numeric form the model expects.

    `Education`, `Age_group` and `Income_sgmt` carry a natural order, so they
    get a hand-written ordinal map rather than a fitted encoder — that keeps
    the level ordering meaningful and the mapping readable. `Marital_Status`
    has no order, so it is one-hot expanded over the fixed category list in
    ``cfg.MARITAL_CATEGORIES``; writing the categories down instead of fitting
    an encoder means a single-row prediction cannot silently produce a
    different column layout.
    """
    df = df.copy()

    df["Education"] = df["Education"].map(cfg.EDUCATION_MAP)
    if "Age_group" in df.columns:
        df["Age_group"] = df["Age_group"].map(cfg.AGE_GROUP_MAP)
    if "Income_sgmt" in df.columns:
        df["Income_sgmt"] = df["Income_sgmt"].map(cfg.INCOME_SEGMENT_MAP)

    for category in cfg.MARITAL_CATEGORIES:
        df[category] = (df["Marital_Status"] == category).astype(float)

    return df


def build_feature_frame(
    df: pd.DataFrame,
    income_q1: float | None = None,
    income_q3: float | None = None,
) -> pd.DataFrame:
    """Full engineer-then-encode pass, returned in the model's column order."""
    out = encode(add_engineered_features(df, income_q1, income_q3))
    missing = [c for c in cfg.FEATURES if c not in out.columns]
    if missing:
        raise ValueError(f"feature engineering did not produce: {missing}")
    return out[cfg.FEATURES]
