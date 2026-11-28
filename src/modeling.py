"""Model training, hyperparameter search, evaluation and selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier

from . import config as cfg

# A deployable model has to actually find responders. Precision is the primary
# business metric (every contact costs money), but a model that predicts "no
# response" for almost everyone scores beautifully on precision while being
# useless, so candidates must clear this recall floor to be selectable.
MIN_ACCEPTABLE_RECALL = 0.35


@dataclass
class Evaluation:
    name: str
    metrics: dict = field(default_factory=dict)
    train_metrics: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)


def resample(X: pd.DataFrame, y: pd.Series):
    """SMOTE the training split only.

    Responders are 15% of the data. Oversampling is applied after the split so
    no synthetic neighbour of a test-set row can leak into training.
    """
    smote = SMOTE(
        sampling_strategy=cfg.SMOTE_SAMPLING_STRATEGY,
        random_state=cfg.SMOTE_RANDOM_STATE,
    )
    return smote.fit_resample(X, y)


def score(y_true, y_pred, y_proba=None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["tn"] = int(tn)
    out["fp"] = int(fp)
    out["fn"] = int(fn)
    out["tp"] = int(tp)
    return out


def evaluate(model, name: str, X_train, y_train, X_test, y_test) -> Evaluation:
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    train_pred = model.predict(X_train)
    simple_params = {}
    for key, value in model.get_params().items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            simple_params[key] = value
    return Evaluation(
        name=name,
        metrics=score(y_test, test_pred, test_proba),
        train_metrics=score(y_train, train_pred),
        params=simple_params,
    )


def candidate_models() -> dict:
    """The baseline line-up, mirroring the algorithms compared in notebook 2."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=cfg.MODEL_RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=cfg.MODEL_RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            random_state=cfg.MODEL_RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=cfg.MODEL_RANDOM_STATE
        ),
    }
    return add_xgboost(models)


def add_xgboost(models: dict) -> dict:
    """XGBoost is optional so the pipeline still runs without the extra wheel."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return models
    models["XGBoost"] = XGBClassifier(
        random_state=cfg.MODEL_RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
    )
    return models


def tune_random_forest(X_train, y_train, n_iter: int = 30, cv: int = 5):
    """Randomised search around the Random Forest the notebook settled on."""
    grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 6, 8, 10, 14, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
        "criterion": ["gini", "entropy"],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=cfg.MODEL_RANDOM_STATE, n_jobs=-1),
        param_distributions=grid,
        n_iter=n_iter,
        cv=cv,
        # f1 keeps the search from collapsing onto a high-precision model that
        # never predicts the positive class.
        scoring="f1",
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def select_best(evaluations):
    """Pick on precision, the project's stated primary metric, with a recall floor."""
    eligible = [e for e in evaluations if e.metrics["recall"] >= MIN_ACCEPTABLE_RECALL]
    pool = eligible or evaluations
    return max(pool, key=lambda e: (e.metrics["precision"], e.metrics["f1"]))


def comparison_table(evaluations) -> pd.DataFrame:
    rows = []
    for e in evaluations:
        rows.append(
            {
                "Model": e.name,
                "Precision (Train)": round(e.train_metrics["precision"], 3),
                "Precision (Test)": round(e.metrics["precision"], 3),
                "Recall (Train)": round(e.train_metrics["recall"], 3),
                "Recall (Test)": round(e.metrics["recall"], 3),
                "F1 (Train)": round(e.train_metrics["f1"], 3),
                "F1 (Test)": round(e.metrics["f1"], 3),
                "Accuracy (Test)": round(e.metrics["accuracy"], 3),
                "ROC AUC (Test)": round(e.metrics.get("roc_auc", float("nan")), 3),
            }
        )
    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["Precision (Test)", "F1 (Test)"], ascending=[False, False]
    )
    return table.reset_index(drop=True)


def campaign_economics(tp: int, fp: int, cost=None, revenue=None) -> dict:
    """Translate a confusion matrix into campaign money.

    Only customers the model flags get contacted, so cost scales with TP + FP,
    while revenue comes from the true positives alone.
    """
    cost = cfg.Z_COST_CONTACT if cost is None else cost
    revenue = cfg.Z_REVENUE if revenue is None else revenue
    contacted = int(tp) + int(fp)
    gross = int(tp) * revenue
    spend = contacted * cost
    return {
        "contacted": contacted,
        "revenue": float(gross),
        "cost": float(spend),
        "profit": float(gross - spend),
        "roi": float((gross - spend) / spend) if spend else float("nan"),
    }


def threshold_curve(y_true, y_proba, cost=None, revenue=None) -> pd.DataFrame:
    """Profit and classification metrics across every decision threshold."""
    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        row = {
            "threshold": float(threshold),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
        row.update(campaign_economics(tp, fp, cost, revenue))
        rows.append(row)
    return pd.DataFrame(rows)
