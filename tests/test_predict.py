import numpy as np
import pandas as pd
import pytest

from src.predict import predict_batch, predict_one, validate_input_columns


def test_validate_input_columns_raises_on_missing_column():
    bad_df = pd.DataFrame([{"gender": "male", "tenure": 10}])
    with pytest.raises(ValueError, match="Missing required input column"):
        validate_input_columns(bad_df)


def test_predict_one_valid_and_missing_inputs():
    record = {
        "gender": "female",
        "tenure": 14,
        "contract": "month_to_month",
        "monthly_charges": 95.5,
        "total_charges": 1337.0,
        "internet_service": "fiber_optic",
        "payment_method": "electronic_check",
    }
    res = predict_one(record)
    assert res["churn_prediction"] in (0, 1)
    assert res["churn_label"] in ("Churn", "No Churn")
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk_category"] in ("Low Risk", "Moderate Risk", "High Risk")
    assert isinstance(res["business_interpretation"], str) and len(res["business_interpretation"]) > 10

    # Partial missing record should still impute cleanly via saved pipeline
    sparse_record = {
        "gender": np.nan,
        "tenure": 6,
        "contract": "one_year",
        "monthly_charges": np.nan,
        "total_charges": np.nan,
        "internet_service": "dsl",
        "payment_method": np.nan,
    }
    res_sparse = predict_one(sparse_record)
    assert 0.0 <= res_sparse["churn_probability"] <= 1.0


def test_predict_batch_preserves_id_and_adds_predictions():
    batch = pd.DataFrame([
        {
            "customer_id": "CUST-00101",
            "gender": "male",
            "tenure": 5,
            "contract": "month_to_month",
            "monthly_charges": 89.0,
            "total_charges": 445.0,
            "internet_service": "fiber_optic",
            "payment_method": "electronic_check",
        },
        {
            "customer_id": "CUST-00102",
            "gender": "female",
            "tenure": 60,
            "contract": "two_year",
            "monthly_charges": 30.0,
            "total_charges": 1800.0,
            "internet_service": "no",
            "payment_method": "bank_transfer_automatic",
        },
    ])

    scored = predict_batch(batch)
    assert len(scored) == 2
    assert list(scored["customer_id"]) == ["CUST-00101", "CUST-00102"]
    for col in ["churn_probability", "churn_prediction", "churn_label", "risk_category"]:
        assert col in scored.columns