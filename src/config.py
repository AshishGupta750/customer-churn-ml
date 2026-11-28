from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT/"data"/"raw"
PROCESSED_DATA_DIR = PROJECT_ROOT/"data"/"processed"

CHURN_FILE = RAW_DATA_DIR/"customer_churn.csv"

RANDOM_STATE = 42

TARGET_COLUMN = "churn"

MODEL_PATH = PROJECT_ROOT/"model"/"churn_pipeline.joblib"

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "customer_churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "processed" / "customer_churn_clean.csv"
MODELING_DATA_PATH = DATA_DIR / "processed" / "customer_churn_modeling.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TARGET_COL = "churn"
ID_COL = "customer_id"

RAW_FEATURE_COLS = [
    "gender",
    "tenure",
    "contract",
    "monthly_charges",
    "total_charges",
    "internet_service",
    "payment_method",
]

NUMERIC_FEATURES_FE = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "avg_monthly_spend",
    "is_month_to_month",
    "has_internet",
    "uses_automatic_payment",
]

CATEGORICAL_FEATURES_FE = [
    "gender",
    "contract",
    "internet_service",
    "payment_method",
    "tenure_bucket",
    "payment_method_group",
]

DECISION_THRESHOLD = 0.50
LOW_RISK_MAX = 0.490
HIGH_RISK_MIN = 0.505

ALLOWED_CATEGORIES = {
    "gender": ["female", "male"],
    "contract": ["month_to_month", "one_year", "two_year"],
    "internet_service": ["dsl", "fiber_optic", "no"],
    "payment_method": [
        "bank_transfer",
        "bank_transfer_automatic",
        "credit_card",
        "credit_card_automatic",
        "electronic_check",
        "mailed_check",
    ],
}