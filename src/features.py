import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES_FE, NUMERIC_FEATURES_FE, RAW_FEATURE_COLS


def normalize_raw_inputs(df_in: pd.DataFrame) -> pd.DataFrame:
    """Standardize raw input types and canonical category tokens without leakage."""
    df_out = df_in[RAW_FEATURE_COLS].copy()

    df_out["tenure"] = pd.to_numeric(df_out["tenure"], errors="coerce")
    df_out.loc[(df_out["tenure"] < 0) | (df_out["tenure"] > 72), "tenure"] = np.nan

    df_out["monthly_charges"] = (
        df_out["monthly_charges"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df_out["monthly_charges"] = pd.to_numeric(df_out["monthly_charges"], errors="coerce")
    df_out.loc[(df_out["monthly_charges"] < 0) | (df_out["monthly_charges"] > 200), "monthly_charges"] = np.nan

    df_out["total_charges"] = pd.to_numeric(df_out["total_charges"], errors="coerce")
    df_out.loc[df_out["total_charges"] < 0, "total_charges"] = np.nan

    cat_maps = {
        "gender": {"f": "female", "female": "female", "m": "male", "male": "male"},
        "contract": {
            "m2m": "month_to_month",
            "month_to_month": "month_to_month",
            "1_year": "one_year",
            "one_year": "one_year",
            "2_year": "two_year",
            "2_years": "two_year",
            "two_year": "two_year",
        },
        "internet_service": {
            "dsl": "dsl",
            "fiber": "fiber_optic",
            "fiber_optic": "fiber_optic",
            "no": "no",
            "no_internet": "no",
        },
        "payment_method": {
            "bank_transfer": "bank_transfer",
            "bank_transfer_automatic": "bank_transfer_automatic",
            "credit_card": "credit_card",
            "credit_card_automatic": "credit_card_automatic",
            "e_check": "electronic_check",
            "electronic_check": "electronic_check",
            "mailed_check": "mailed_check",
        },
    }

    for col, mapping in cat_maps.items():
        cleaned = (
            df_out[col]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"[()]", "", regex=True)
            .str.replace(r"[\s\-]+", "_", regex=True)
        )
        # Keep unknown categories intact if non-null so OneHotEncoder(handle_unknown="ignore") handles them
        mapped = cleaned.map(mapping)
        is_missing = df_out[col].isna() | cleaned.isin(["", "nan", "none", "null", "unknown"])
        df_out[col] = np.where(is_missing, np.nan, mapped.fillna(cleaned)).astype("object")

    return df_out


def add_engineered_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Create the 6 NaN-aware business features from normalized raw columns."""
    df_out = normalize_raw_inputs(df_in)

    df_out["tenure_bucket"] = pd.cut(
        df_out["tenure"],
        bins=[-0.1, 12, 24, 48, 72],
        labels=["0-12_months", "13-24_months", "25-48_months", "49-72_months"],
    ).astype("object")

    df_out["avg_monthly_spend"] = df_out["total_charges"] / df_out["tenure"].clip(lower=1)

    df_out["is_month_to_month"] = np.where(
        df_out["contract"].isna(), np.nan, (df_out["contract"] == "month_to_month").astype(float)
    )
    df_out["has_internet"] = np.where(
        df_out["internet_service"].isna(), np.nan, (df_out["internet_service"] != "no").astype(float)
    )
    auto_methods = {"bank_transfer_automatic", "credit_card_automatic"}
    df_out["uses_automatic_payment"] = np.where(
        df_out["payment_method"].isna(),
        np.nan,
        df_out["payment_method"].isin(auto_methods).astype(float),
    )
    payment_map = {
        "bank_transfer": "bank",
        "bank_transfer_automatic": "bank",
        "credit_card": "card",
        "credit_card_automatic": "card",
        "electronic_check": "check",
        "mailed_check": "check",
    }
    df_out["payment_method_group"] = df_out["payment_method"].map(payment_map)
    return df_out


def build_preprocessing_pipeline() -> Pipeline:
    """Return full leakage-safe feature-engineering + ColumnTransformer pipeline."""
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    col_transformer = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES_FE),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES_FE),
    ])
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
        ("column_transformer", col_transformer),
    ])