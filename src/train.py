from datetime import datetime, timezone
import json
import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    DECISION_THRESHOLD,
    HIGH_RISK_MIN,
    LOW_RISK_MAX,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
    MODELING_DATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    TARGET_COL,
)
from src.features import build_preprocessing_pipeline


def train_and_evaluate() -> dict:
    df_mod = pd.read_csv(MODELING_DATA_PATH)
    X = df_mod[RAW_FEATURE_COLS].copy()
    y = df_mod[TARGET_COL].astype(int).copy()

    # Exact same stratified 60% train / 20% val / 20% untouched test split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
    )

    full_pipeline = Pipeline([
        ("preprocessor", build_preprocessing_pipeline()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    # Fit strictly on training set only
    full_pipeline.fit(X_train, y_train)

    # Validation check (sanity check matching Phase 5/6)
    val_probs = full_pipeline.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)

    # Final single evaluation on untouched held-out test set
    test_probs = full_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= DECISION_THRESHOLD).astype(int)
    test_cm = confusion_matrix(y_test, test_preds).tolist()

    metadata = {
        "model_name": "LogisticRegression (class_weight='balanced') + Engineered Feature Pipeline",
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "decision_threshold": DECISION_THRESHOLD,
        "risk_policy": {
            "low_risk_lt": LOW_RISK_MAX,
            "moderate_risk_range": [LOW_RISK_MAX, HIGH_RISK_MIN],
            "high_risk_gte": HIGH_RISK_MIN,
        },
        "dataset_splits": {
            "total_rows": int(len(df_mod)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        },
        "required_input_columns": RAW_FEATURE_COLS,
        "validation_metrics": {
            "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
            "precision": round(float(precision_score(y_val, val_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, val_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_val, val_preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
        },
        "frozen_test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
            "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "confusion_matrix": test_cm,
        },
        "limitations": (
            "Synthetic/weak-signal dataset (ROC-AUC ~0.50). Probabilities reflect relative risk "
            "ranking under balanced class weighting rather than calibrated population churn rates."
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, MODEL_ARTIFACT_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=== FINAL PIPELINE TRAINING & FROZEN TEST EVALUATION ===")
    print(f"Artifact saved : {MODEL_ARTIFACT_PATH}")
    print(f"Metadata saved : {METADATA_PATH}")
    print(f"Sklearn version: {metadata['sklearn_version']}")
    print("Validation Metrics :", metadata["validation_metrics"])
    print("Frozen Test Metrics:", metadata["frozen_test_metrics"])
    return metadata


if __name__ == "__main__":
    train_and_evaluate()