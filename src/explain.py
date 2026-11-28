"""SHAP explainability helpers.

Global SHAP values over the test set are computed once during training and
cached to disk, because recomputing them on every dashboard page load is slow.
Single-prediction explanations are cheap and are computed live.
"""

from __future__ import annotations

import numpy as np

from . import config as cfg


def _positive_class_values(values) -> np.ndarray:
    """Normalise SHAP output to a 2-D (rows, features) array for class 1.

    Tree explainers return different shapes depending on the SHAP and
    scikit-learn version: a list of one array per class, or a single array with
    a trailing class axis. Both are collapsed to the positive class here.
    """
    if isinstance(values, list):
        return np.asarray(values[-1])
    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, -1]
    return array


def _positive_class_base(expected_value) -> float:
    array = np.asarray(expected_value)
    if array.ndim == 0:
        return float(array)
    return float(array.ravel()[-1])


def compute_shap(model, X) -> dict:
    """Return SHAP values for the positive class plus the base value."""
    import shap

    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X)
    return {
        "values": _positive_class_values(raw),
        "base_value": _positive_class_base(explainer.expected_value),
        "features": np.asarray(X),
        "feature_names": list(X.columns) if hasattr(X, "columns") else list(cfg.FEATURES),
    }


def save_shap(payload: dict, path=None) -> None:
    path = path or cfg.SHAP_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        values=payload["values"],
        base_value=np.array([payload["base_value"]]),
        features=payload["features"],
        feature_names=np.array(payload["feature_names"], dtype=object),
    )


def load_shap(path=None) -> dict:
    path = path or cfg.SHAP_PATH
    with np.load(path, allow_pickle=True) as data:
        return {
            "values": data["values"],
            "base_value": float(data["base_value"][0]),
            "features": data["features"],
            "feature_names": [str(name) for name in data["feature_names"]],
        }


def explain_row(model, row) -> dict:
    """SHAP contributions for one already-preprocessed customer row."""
    payload = compute_shap(model, row)
    return {
        "values": payload["values"][0],
        "base_value": payload["base_value"],
        "feature_names": payload["feature_names"],
        "feature_values": np.asarray(row).ravel(),
    }


def global_importance(payload: dict):
    """Mean absolute SHAP value per feature, highest first."""
    import pandas as pd

    mean_abs = np.abs(payload["values"]).mean(axis=0)
    return (
        pd.DataFrame(
            {"feature": payload["feature_names"], "mean_abs_shap": mean_abs}
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
