"""Train the response-prediction model and write every artefact the app needs.

Run from the repository root:

    python scripts/train.py

Outputs
-------
models/preprocessor.joblib        fitted imputer + income quartiles + power transform
models/model_rf.joblib            the selected classifier
models/metadata.json              feature contract, params, metrics, library versions
models/shap_test.npz              cached SHAP values over the test split
models/segmentation_kmeans.joblib RFM K-Means model and its scaler
reports/metrics.json              headline metrics and the threshold sweep summary
reports/model_comparison.csv      every candidate, train and test
reports/test_predictions.csv      y_true / y_proba, used by the simulation page
reports/figures/*.png             static charts for the README
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg
from src import data as data_mod
from src import explain as explain_mod
from src import modeling, segmentation
from src.preprocess import Preprocessor


def log(message: str) -> None:
    print(f"[train] {message}", flush=True)


def library_versions() -> dict:
    import sklearn

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for name in ("xgboost", "imblearn", "shap"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None
    return versions


def save_figures(comparison: pd.DataFrame, best, curve: pd.DataFrame, shap_payload) -> None:
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Model comparison -------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 4.5))
    table = comparison.set_index("Model")[["Precision (Test)", "Recall (Test)", "F1 (Test)"]]
    table.plot(kind="bar", ax=ax, color=["#1f4e79", "#e31a1c", "#a6cee3"])
    ax.set_title("Model comparison on the held-out test set", fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "model_comparison.png", dpi=140)
    plt.close(fig)

    # Confusion matrix -------------------------------------------------- #
    metrics = best.metrics
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            f"{value}",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="white" if value > matrix.max() / 2 else "#1f4e79",
        )
    ax.set_xticks([0, 1], ["Pred: No Response", "Pred: Response"])
    ax.set_yticks([0, 1], ["No Response", "Response"])
    ax.set_title(f"{best.name} — confusion matrix (test)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Threshold vs profit ----------------------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(curve["threshold"], curve["profit"], color="#1f4e79", linewidth=2.2, label="Net profit")
    best_row = curve.loc[curve["profit"].idxmax()]
    ax.axvline(best_row["threshold"], color="#e31a1c", linestyle="--", linewidth=1.4)
    ax.annotate(
        f"best = {best_row['threshold']:.2f}",
        xy=(best_row["threshold"], best_row["profit"]),
        xytext=(8, 8),
        textcoords="offset points",
        color="#e31a1c",
        fontweight="bold",
    )
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Net profit on the test split")
    ax.set_title("Campaign profit across decision thresholds", fontweight="bold")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "threshold_profit.png", dpi=140)
    plt.close(fig)

    # SHAP global importance -------------------------------------------- #
    importance = explain_mod.global_importance(shap_payload).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(importance["feature"], importance["mean_abs_shap"], color="#1f4e79")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global feature importance (SHAP)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "shap_importance.png", dpi=140)
    plt.close(fig)


def main() -> None:
    started = time.time()
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    log(f"loading {cfg.RAW_DATA_PATH.relative_to(cfg.ROOT_DIR)}")
    raw = data_mod.load_raw()
    summary = data_mod.dataset_summary(raw)
    log(
        f"{summary['rows']} rows x {summary['columns']} cols, "
        f"response rate {summary['response_rate']:.2%}, "
        f"{summary['missing_income']} missing incomes"
    )

    clean = data_mod.clean(raw)
    train_raw, test_raw = data_mod.split(clean)
    train_raw = data_mod.trim_outliers(train_raw)
    rows_trimmed = train_raw.attrs.get("rows_trimmed", 0)
    log(f"train {len(train_raw)} / test {len(test_raw)} (trimmed {rows_trimmed} outlier rows)")

    # ------------------------------------------------------------------ #
    # Preprocessing
    # ------------------------------------------------------------------ #
    log("fitting preprocessor (iterative imputer + yeo-johnson)")
    preprocessor = Preprocessor().fit(train_raw)
    X_train = preprocessor.transform(train_raw)
    X_test = preprocessor.transform(test_raw)
    y_train = train_raw[cfg.TARGET].reset_index(drop=True)
    y_test = test_raw[cfg.TARGET].reset_index(drop=True)

    X_train_res, y_train_res = modeling.resample(X_train, y_train)
    log(
        f"SMOTE: {len(X_train)} -> {len(X_train_res)} rows "
        f"({int(y_train_res.sum())} responders)"
    )

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    evaluations = []
    trained = {}
    for name, model in modeling.candidate_models().items():
        log(f"training {name}")
        model.fit(X_train_res, y_train_res)
        trained[name] = model
        evaluations.append(
            modeling.evaluate(model, name, X_train_res, y_train_res, X_test, y_test)
        )

    log("tuning Random Forest (randomised search, 30 candidates x 5 folds)")
    tuned_rf, best_params = modeling.tune_random_forest(X_train_res, y_train_res)
    trained["Random Forest (tuned)"] = tuned_rf
    evaluations.append(
        modeling.evaluate(
            tuned_rf, "Random Forest (tuned)", X_train_res, y_train_res, X_test, y_test
        )
    )
    log(f"best params: {best_params}")

    comparison = modeling.comparison_table(evaluations)
    log("\n" + comparison.to_string(index=False))

    best = modeling.select_best(evaluations)
    best_model = trained[best.name]
    log(
        f"selected {best.name}: precision {best.metrics['precision']:.3f}, "
        f"recall {best.metrics['recall']:.3f}, f1 {best.metrics['f1']:.3f}, "
        f"roc_auc {best.metrics['roc_auc']:.3f}"
    )

    # Sanity check on the power transform: Random Forest is scale-invariant, so
    # training the same configuration on untransformed features should land in
    # the same place. Recorded in metrics.json as evidence that fixing the
    # notebook's inconsistent train/test scaling did not move the result.
    log("control run: same model, no power transform")
    raw_train_frame = preprocessor.engineer_only(train_raw)
    raw_test_frame = preprocessor.engineer_only(test_raw)
    from src.features import encode

    X_train_plain = encode(raw_train_frame)[cfg.FEATURES]
    X_test_plain = encode(raw_test_frame)[cfg.FEATURES]
    X_plain_res, y_plain_res = modeling.resample(X_train_plain, y_train)
    control = type(best_model)(**best_model.get_params())
    control.fit(X_plain_res, y_plain_res)
    control_eval = modeling.evaluate(
        control, f"{best.name} (no power transform)", X_plain_res, y_plain_res, X_test_plain, y_test
    )
    log(
        f"control precision {control_eval.metrics['precision']:.3f}, "
        f"recall {control_eval.metrics['recall']:.3f}"
    )

    # ------------------------------------------------------------------ #
    # Threshold economics
    # ------------------------------------------------------------------ #
    y_proba = best_model.predict_proba(X_test)[:, 1]
    curve = modeling.threshold_curve(y_test, y_proba)
    best_threshold_row = curve.loc[curve["profit"].idxmax()]
    blanket = modeling.campaign_economics(
        tp=int(y_test.sum()), fp=int((1 - y_test).sum())
    )
    log(
        f"profit-optimal threshold {best_threshold_row['threshold']:.2f} "
        f"-> profit {best_threshold_row['profit']:.0f} vs {blanket['profit']:.0f} "
        "for contacting everyone"
    )

    # ------------------------------------------------------------------ #
    # SHAP
    # ------------------------------------------------------------------ #
    log("computing SHAP values over the test split")
    shap_payload = explain_mod.compute_shap(best_model, X_test)
    explain_mod.save_shap(shap_payload)

    # ------------------------------------------------------------------ #
    # Segmentation
    # ------------------------------------------------------------------ #
    log("fitting RFM segmentation on the full dataset")
    full_engineered = preprocessor.engineer_only(clean)
    rfm, profile, seg_model, seg_scaler = segmentation.run(full_engineered)
    joblib.dump(
        {"model": seg_model, "scaler": seg_scaler}, cfg.SEGMENTATION_PATH
    )
    log(f"{rfm['Segment'].nunique()} RFM segments, largest = {profile.index[0]}")

    # ------------------------------------------------------------------ #
    # Persist
    # ------------------------------------------------------------------ #
    preprocessor.save()
    joblib.dump(best_model, cfg.MODEL_PATH)
    comparison.to_csv(cfg.COMPARISON_PATH, index=False)
    pd.DataFrame({"y_true": y_test.to_numpy(), "y_proba": y_proba}).to_csv(
        cfg.REPORTS_DIR / "test_predictions.csv", index=False
    )
    curve.to_csv(cfg.REPORTS_DIR / "threshold_curve.csv", index=False)
    profile.to_csv(cfg.REPORTS_DIR / "segment_profile.csv")

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": best.name,
        "model_params": best.params,
        "tuned_params": best_params,
        "features": cfg.FEATURES,
        "transform_features": cfg.TRANSFORM_FEATURES,
        "income_q1": preprocessor.income_q1,
        "income_q3": preprocessor.income_q3,
        "reference_year": cfg.REFERENCE_YEAR,
        "train_rows": int(len(X_train)),
        "train_rows_resampled": int(len(X_train_res)),
        "test_rows": int(len(X_test)),
        "rows_trimmed": int(rows_trimmed),
        "dataset": summary,
        "metrics": best.metrics,
        "library_versions": library_versions(),
    }
    cfg.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "selected_model": best.name,
        "test": best.metrics,
        "train": best.train_metrics,
        "control_no_power_transform": control_eval.metrics,
        "default_threshold": 0.5,
        "profit_optimal_threshold": float(best_threshold_row["threshold"]),
        "profit_at_optimal_threshold": float(best_threshold_row["profit"]),
        "profit_at_default_threshold": float(
            curve.loc[curve["threshold"] == 0.5, "profit"].iloc[0]
        ),
        "profit_contact_everyone": blanket["profit"],
        "cost_per_contact": cfg.Z_COST_CONTACT,
        "revenue_per_response": cfg.Z_REVENUE,
    }
    cfg.METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    log("writing figures")
    save_figures(comparison, best, curve, shap_payload)

    log(f"done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
