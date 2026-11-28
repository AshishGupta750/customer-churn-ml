from pathlib import Path
import sys

# Ensure repository root is importable both locally and on Streamlit Community Cloud
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.config import ALLOWED_CATEGORIES, DECISION_THRESHOLD, HIGH_RISK_MIN, LOW_RISK_MAX, RAW_FEATURE_COLS
from src.predict import load_metadata, predict_batch, predict_one

st.set_page_config(
    page_title="Customer Churn Prediction & Retention Intelligence",
    page_icon="📊",
    layout="wide",
)

metadata = load_metadata()

st.title("📊 Customer Churn Prediction & Retention Intelligence")
st.caption(
    "End-to-end subscription churn risk scoring, batch retention prioritization, and transparent model documentation."
)

tab_single, tab_batch, tab_docs = st.tabs(
    ["🔍 Individual Customer Prediction", "📂 Batch CSV Scoring", "📘 Model Documentation & Policy"]
)

# --- TAB 1: INDIVIDUAL CUSTOMER PREDICTION ---
with tab_single:
    st.subheader("Enter Customer Profile")
    st.write("All 7 inputs match the exact raw training schema; engineered business features are computed automatically inside the pipeline.")

    with st.form("single_customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", options=ALLOWED_CATEGORIES["gender"], index=0)
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=14, step=1)
            contract = st.selectbox("Contract Type", options=ALLOWED_CATEGORIES["contract"], index=0)

        with col2:
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=85.0, step=0.5
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=15000.0, value=1190.0, step=10.0
            )

        with col3:
            internet_service = st.selectbox(
                "Internet Service", options=ALLOWED_CATEGORIES["internet_service"], index=1
            )
            payment_method = st.selectbox(
                "Payment Method", options=ALLOWED_CATEGORIES["payment_method"], index=4
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        record = {
            "gender": gender,
            "tenure": tenure,
            "contract": contract,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "internet_service": internet_service,
            "payment_method": payment_method,
        }
        result = predict_one(record, threshold=DECISION_THRESHOLD)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", f"{result['churn_label']} ({result['churn_prediction']})")
        m2.metric("Churn Risk Score", f"{result['churn_probability']:.4f}")
        m3.metric("Risk Category", result["risk_category"])

        if result["risk_category"] == "High Risk":
            st.error(f"**Retention Guidance:** {result['business_interpretation']}")
        elif result["risk_category"] == "Moderate Risk":
            st.warning(f"**Retention Guidance:** {result['business_interpretation']}")
        else:
            st.success(f"**Retention Guidance:** {result['business_interpretation']}")

        st.info(
            "**Disclaimer:** This score estimates relative churn risk based on historical patterns; it does not prove a specific customer will leave."
        )

# --- TAB 2: BATCH CSV PREDICTION ---
with tab_batch:
    st.subheader("Batch Customer Risk Scoring")
    st.write(f"Upload a CSV containing at least these required columns: `{', '.join(RAW_FEATURE_COLS)}` (extra columns like `customer_id` are preserved).")

    sample_template = pd.DataFrame([
        {
            "customer_id": "CUST-00001",
            "gender": "female",
            "tenure": 14,
            "contract": "month_to_month",
            "monthly_charges": 95.50,
            "total_charges": 1337.00,
            "internet_service": "fiber_optic",
            "payment_method": "electronic_check",
        },
        {
            "customer_id": "CUST-00002",
            "gender": "male",
            "tenure": 60,
            "contract": "two_year",
            "monthly_charges": 45.00,
            "total_charges": 2700.00,
            "internet_service": "no",
            "payment_method": "credit_card_automatic",
        },
    ])

    st.download_button(
        label="⬇️ Download Sample Input CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_customers_input.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            scored_df = predict_batch(batch_df, threshold=DECISION_THRESHOLD)

            c1, c2, c3 = st.columns(3)
            c1.metric("Customers Scored", f"{len(scored_df):,}")
            c2.metric("Predicted Churners", f"{int(scored_df['churn_prediction'].sum()):,}")
            c3.metric("High-Risk Segment", f"{int((scored_df['risk_category'] == 'High Risk').sum()):,}")

            st.dataframe(scored_df.head(50), use_container_width=True)

            st.download_button(
                label="⬇️ Download Scored Predictions CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_customer_churn.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")

# --- TAB 3: MODEL DOCUMENTATION & LIMITATIONS ---
with tab_docs:
    st.subheader("Model Card & Governance Documentation")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Artifact & Version Details**")
        st.write(f"- **Model:** `{metadata['model_name']}`")
        st.write(f"- **Artifact Version:** `{metadata['model_version']}`")
        st.write(f"- **Trained At (UTC):** `{metadata['trained_at_utc']}`")
        st.write(f"- **Scikit-learn Version:** `{metadata['sklearn_version']}`")
        st.write(f"- **Decision Threshold:** `{metadata['decision_threshold']}`")

        st.markdown("**Documented Risk Category Policy (Quantile-Grounded)**")
        st.write(f"- **Low Risk (`< {LOW_RISK_MAX:.3f}`):** Bottom risk quintile; standard engagement.")
        st.write(f"- **Moderate Risk (`{LOW_RISK_MAX:.3f}` to `< {HIGH_RISK_MIN:.3f}`):** Baseline boundary region; automated monitoring.")
        st.write(f"- **High Risk (`>= {HIGH_RISK_MIN:.3f}`):** Top risk tier; prioritized for low-cost retention outreach.")

    with d2:
        st.markdown("**Frozen Held-Out Test Metrics (Untouched 20% Split)**")
        test_m = metadata["frozen_test_metrics"]
        st.json(test_m)

    st.warning(f"**Important Model Limitations:** {metadata['limitations']}")