"""The fitted half of the pipeline: imputation, income quartiles, power transform.

Everything that has to *learn* something from the training split lives here and
is persisted as one object, so the Streamlit app reproduces training-time
preprocessing exactly instead of re-deriving statistics from whatever data the
user happens to upload.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import PowerTransformer

from . import config as cfg
from .features import build_feature_frame


class Preprocessor:
    """Fit on the training split, then transform any raw customer frame.

    The transform chain is deliberately identical for train, test and live
    input. The notebook applied a `StandardScaler` to the training split but
    left the matching test-set line commented out, so train and test went
    through different chains; here the Yeo-Johnson transform is fitted once on
    the training split and applied unchanged everywhere else. Random Forest is
    scale-invariant, so this is a correctness fix rather than a tuning change.
    """

    def __init__(self):
        self.imputer: IterativeImputer | None = None
        self.power_transformer: PowerTransformer | None = None
        self.income_q1: float | None = None
        self.income_q3: float | None = None
        self.imputer_features = list(cfg.IMPUTER_FEATURES)
        self.features = list(cfg.FEATURES)
        self.transform_features = list(cfg.TRANSFORM_FEATURES)

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        df = df.copy()

        # Income is missing for 24 customers (~1.1%). The dataset is small
        # enough that dropping them is wasteful, and income is the single
        # strongest predictor, so it is imputed from the other spending and
        # purchase columns rather than filled with a global median.
        self.imputer = IterativeImputer(
            max_iter=10, random_state=cfg.RANDOM_STATE, sample_posterior=False
        )
        self.imputer.fit(df[self.imputer_features])
        df = self._apply_imputer(df)

        self.income_q1 = float(df["Income"].quantile(0.25))
        self.income_q3 = float(df["Income"].quantile(0.75))

        frame = build_feature_frame(df, self.income_q1, self.income_q3)

        self.power_transformer = PowerTransformer(method="yeo-johnson")
        self.power_transformer.fit(frame[self.transform_features])

        return self

    # ------------------------------------------------------------------ #
    # Transforming
    # ------------------------------------------------------------------ #
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.power_transformer is None:
            raise RuntimeError("Preprocessor must be fitted before transform().")

        df = self._apply_imputer(df.copy())
        frame = build_feature_frame(df, self.income_q1, self.income_q3)
        frame[self.transform_features] = self.power_transformer.transform(
            frame[self.transform_features]
        )
        return frame[self.features]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def engineer_only(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute and engineer, but skip encoding and the power transform.

        The dashboard's EDA and segmentation pages want readable values
        (`Income_sgmt == "High"`, `Spending == 1430`), not transformed ones.
        """
        from .features import add_engineered_features

        df = self._apply_imputer(df.copy())
        return add_engineered_features(df, self.income_q1, self.income_q3)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _apply_imputer(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.imputer is None:
            return df
        missing = [c for c in self.imputer_features if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns required for imputation: {missing}")
        if not df[self.imputer_features].isna().to_numpy().any():
            return df
        imputed = pd.DataFrame(
            self.imputer.transform(df[self.imputer_features]),
            columns=self.imputer_features,
            index=df.index,
        )
        # Only Income is ever missing in this dataset; writing back just that
        # column avoids the imputer quietly rewriting clean values.
        df["Income"] = imputed["Income"].to_numpy()
        return df

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path=None) -> None:
        path = path or cfg.PREPROCESSOR_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=None) -> "Preprocessor":
        path = path or cfg.PREPROCESSOR_PATH
        return joblib.load(path)
