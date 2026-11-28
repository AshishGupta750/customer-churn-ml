import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES_FE, NUMERIC_FEATURES_FE
from src.features import add_engineered_features, build_preprocessing_pipeline


def test_engineered_features_creation_and_schema():
    sample = pd.DataFrame([
        {
            "gender": "Female",
            "tenure": 0,  # Edge case: zero tenure must not divide by zero
            "contract": "M2M",
            "monthly_charges": "$80.00",
            "total_charges": 160.0,
            "internet_service": "Fiber",
            "payment_method": "E-Check",
        },
        {
            "gender": np.nan,
            "tenure": np.nan,
            "contract": np.nan,
            "monthly_charges": np.nan,
            "total_charges": np.nan,
            "internet_service": np.nan,
            "payment_method": np.nan,
        },
    ])

    out = add_engineered_features(sample)
    expected_cols = set(NUMERIC_FEATURES_FE + CATEGORICAL_FEATURES_FE)
    assert set(out.columns) == expected_cols

    # Row 0 checks
    assert out.loc[0, "is_month_to_month"] == 1.0
    assert out.loc[0, "has_internet"] == 1.0
    assert out.loc[0, "uses_automatic_payment"] == 0.0
    assert out.loc[0, "payment_method_group"] == "check"
    assert np.isfinite(out.loc[0, "avg_monthly_spend"])

    # Row 1 checks: NaNs preserved before pipeline imputation
    assert pd.isna(out.loc[1, "is_month_to_month"])
    assert pd.isna(out.loc[1, "tenure_bucket"])


def test_preprocessing_pipeline_handles_missing_and_unseen_categories():
    train_df = pd.DataFrame([
        {
            "gender": "female",
            "tenure": 12,
            "contract": "month_to_month",
            "monthly_charges": 70.0,
            "total_charges": 840.0,
            "internet_service": "dsl",
            "payment_method": "mailed_check",
        },
        {
            "gender": "male",
            "tenure": 36,
            "contract": "two_year",
            "monthly_charges": 90.0,
            "total_charges": 3240.0,
            "internet_service": "fiber_optic",
            "payment_method": "credit_card_automatic",
        },
    ])

    test_df = pd.DataFrame([
        {
            "gender": np.nan,
            "tenure": np.nan,
            "contract": "month_to_month",
            "monthly_charges": 65.0,
            "total_charges": np.nan,
            "internet_service": "satellite",  # Unseen category
            "payment_method": "crypto_pay",   # Unseen category
        }
    ])

    pipe = build_preprocessing_pipeline()
    X_tr = pipe.fit_transform(train_df)
    X_te = pipe.transform(test_df)

    assert X_tr.shape[0] == 2
    assert X_te.shape == (1, X_tr.shape[1])
    arr = X_te.toarray() if hasattr(X_te, "toarray") else np.asarray(X_te)
    assert np.isfinite(arr).all()