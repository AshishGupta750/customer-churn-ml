from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    DECISION_THRESHOLD,
    HIGH_RISK_MIN,
    LOW_RISK_MAX,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
    RAW_FEATURE_COLS,
)


@lru_cache(maxsize=1)
def load_pipeline(model_path: Path = MODEL_ARTIFACT_PATH):
    """Load and cache the trained Scikit-learn pipeline artifact."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def load_metadata(metadata_path: Path = METADATA_PATH) -> dict[str, Any]:
    """Load saved model metadata JSON."""
    if not Path(metadata_path).exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. Run `python -m src.train` first."
        )
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_input_columns(df: pd.DataFrame) -> None:
    """Verify that all required raw model columns exist in the input DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty; at least one customer record is required.")

    missing_cols = [col for col in RAW_FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required input column(s): {missing_cols}. "
            f"Expected columns: {RAW_FEATURE_COLS}"
        )


def classify_risk_tier(prob: float) -> tuple[str, str]:
    """Map balanced churn risk score to documented risk policy and business guidance."""
    if prob < LOW_RISK_MAX:
        return (
            "Low Risk",
            "Customer sits in the lowest relative risk quintile (< 0.490). No immediate retention incentive required; maintain standard service engagement.",
        )
    if prob < HIGH_RISK_MIN:
        return (
            "Moderate Risk",
            "Customer sits near the baseline decision boundary (0.490–0.504). Monitor billing/usage trends and include in low-cost automated check-in campaigns.",
        )
    return (
        "High Risk",
        "Customer exceeds the high-risk prioritization cutoff (>= 0.505). Prioritize for low-cost retention outreach (e.g., auto-pay enrollment nudge or plan review).",
    )


def predict_batch(
    df: pd.DataFrame,
    threshold: float = DECISION_THRESHOLD,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> pd.DataFrame:
    """Validate and score a batch DataFrame of customer records."""
    validate_input_columns(df)
    pipeline = load_pipeline(model_path)

    probs = pipeline.predict_proba(df[RAW_FEATURE_COLS])[:, 1]
    preds = (probs >= threshold).astype(int)

    tiers_and_notes = [classify_risk_tier(float(p)) for p in probs]
    risk_categories = [item[0] for item in tiers_and_notes]

    scored_df = df.copy()
    scored_df["churn_probability"] = probs.round(4)
    scored_df["churn_prediction"] = preds
    scored_df["churn_label"] = ["Churn" if p == 1 else "No Churn" for p in preds]
    scored_df["risk_category"] = risk_categories
    return scored_df


def predict_one(
    record: dict[str, Any],
    threshold: float = DECISION_THRESHOLD,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Validate and score a single customer record dictionary."""
    if not isinstance(record, dict):
        raise TypeError("`record` must be a dictionary of customer attributes.")

    single_df = pd.DataFrame([record])
    scored_df = predict_batch(single_df, threshold=threshold, model_path=model_path)
    row = scored_df.iloc[0]

    prob = float(row["churn_probability"])
    pred = int(row["churn_prediction"])
    risk_category, interpretation = classify_risk_tier(prob)

    return {
        "churn_prediction": pred,
        "churn_label": str(row["churn_label"]),
        "churn_probability": round(prob, 4),
        "risk_category": risk_category,
        "business_interpretation": interpretation,
        "threshold_used": threshold,
    }


if __name__ == "__main__":
    sample_customer = {
        "gender": "female",
        "tenure": 14,
        "contract": "month_to_month",
        "monthly_charges": 95.50,
        "total_charges": 1337.00,
        "internet_service": "fiber_optic",
        "payment_method": "electronic_check",
    }
    print("=== STANDALONE FRESH-PROCESS PREDICTION TEST ===")
    print("Input :", sample_customer)
    print("Output:", predict_one(sample_customer))