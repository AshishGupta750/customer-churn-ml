# Customer Churn Prediction & Retention Intelligence

An end-to-end, leakage-safe Machine Learning pipeline and interactive **Streamlit** web application for subscription customer churn risk scoring, batch retention prioritization, and decision-threshold analysis.

---

## 1. Project Overview & Business Objective
Subscription businesses lose recurring revenue when at-risk customers cancel unnoticed. This system ingests raw customer billing and contract attributes, engineers domain features inside a reproducible Scikit-learn `Pipeline`, estimates churn risk probabilities, and assigns actionable retention tiers (`Low Risk`, `Moderate Risk`, `High Risk`).

### Key Capabilities
- **Leakage-Safe Preprocessing:** Deterministic cleaning and canonical category normalization separated from training-only imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder(handle_unknown="ignore")`).
- **6 Engineered Business Features:** `tenure_bucket`, `avg_monthly_spend`, `is_month_to_month`, `has_internet`, `uses_automatic_payment`, and `payment_method_group`.
- **Comprehensive Model Benchmarking:** Evaluated 13 configurations across Majority Baseline, Logistic Regression (standard & class-balanced), Gaussian Naive Bayes, K-Nearest Neighbors ($K \in \{3,5,7,9,11\}$), Linear & RBF SVM, Decision Trees (`depth=3, 6, None`), Bagging, AdaBoost, and Random Forest.
- **Validation & Error Governance:** 5-fold `StratifiedKFold` cross-validation, threshold trade-off analysis, confusion-matrix cost modeling, hard-case error inspection, and risk-quintile calibration.
- **Production Inference & Web App:** Standalone `src/predict.py` wrapper (`predict_one`, `predict_batch`), automated `pytest` suite, and a 3-tab Streamlit interface (`app/streamlit_app.py`).

---

## 2. Dataset Audit & Honest Analytical Findings
- **Raw Dataset:** `50,000` rows, `9` columns (`customer_id`, `gender`, `tenure`, `contract`, `monthly_charges`, `total_charges`, `internet_service`, `payment_method`, `churn`).
- **Sequential Cleaning Audit:**
  - Dropped missing/invalid `customer_id`: `50,000 → 49,500`
  - Removed duplicate canonical `customer_id` records: `49,500 → 45,226`
  - Removed unlabeled/unknown `churn` targets (`NaN`, `Pending`): `45,226 → 43,895` (`63.13%` retained / `36.87%` churned)
- **Data Signal & Limitations:** Exploratory analysis and 5-fold cross-validation (`ROC-AUC = 0.5036 ± 0.0065`) demonstrate that the underlying dataset exhibits weak/near-random feature separability. Accordingly, this project avoids fabricating inflated accuracy claims and uses `LogisticRegression(class_weight="balanced")` with quantile-grounded risk tiers (`< 0.490` Low, `0.490–0.504` Moderate, `>= 0.505` High) for relative retention prioritization rather than claiming deterministic churn certainty.

---

## 3. Repository Structure
```text
customer-churn-ml/
├── app/
│   └── streamlit_app.py        # Interactive Streamlit web application
├── data/
│   ├── raw/                    # Raw customer CSV
│   └── processed/              # Cleaned & un-imputed modeling CSV
├── models/
│   ├── churn_pipeline.joblib   # Serialized end-to-end Scikit-learn Pipeline
│   └── model_metadata.json     # Training metadata, frozen test metrics & risk policy
├── notebooks/                  # Step-by-step EDA, feature engineering, model comparison & CV notebooks
├── reports/                    # Model comparison, threshold analysis & error analysis CSVs
├── src/
│   ├── config.py               # Central paths, schemas, thresholds & constants
│   ├── features.py             # Input normalization, feature engineering & ColumnTransformer
│   ├── train.py                # Reproducible training & frozen test evaluation
│   └── predict.py              # Standalone predict_one() and predict_batch() API
├── tests/
│   ├── test_features.py        # Feature & pipeline edge-case tests
│   └── test_predict.py         # Single/batch prediction & validation tests
├── requirements.txt
└── README.md