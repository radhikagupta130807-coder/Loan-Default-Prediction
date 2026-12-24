import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

st.set_page_config(
    page_title="CreditRisk AI | Loan Default Prediction",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/decision_tree.pkl")
    medians = joblib.load("models/medians.pkl")
    return model, medians

model, medians = load_artifacts()

st.title("🏦 CreditRisk AI: Loan Default & Underwriting System")
st.markdown("Automated Credit Risk Scoring, Risk Segmentation & Explainable Underwriting Insights")
st.info("ℹ️ **Disclaimer:** Educational ML Risk Scoring System. Final lending decisions require regulatory compliance checks.")

st.sidebar.header("⚙️ Credit Policy Thresholds")
low_thresh = st.sidebar.slider("Low Risk Cutoff (%)", 5, 35, 20) / 100.0
high_thresh = st.sidebar.slider("High Risk Cutoff (%)", 35, 80, 40) / 100.0

with st.form("loan_form"):
    st.subheader("📋 Applicant Financial Profile")
    customer_data = {}
    columns = st.columns(3)

    for i, feature in enumerate(medians.index):
        with columns[i % 3]:
            customer_data[feature] = st.number_input(
                feature,
                value=float(medians[feature]),
                format="%.2f"
            )

    submit = st.form_submit_button("🔍 Evaluate Credit Risk", use_container_width=True)

if submit:
    input_data = pd.DataFrame([customer_data], columns=medians.index)
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    default_probability = float(probabilities[list(model.classes_).index(1)])

    st.divider()
    st.subheader("📊 Underwriting Risk Assessment")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Default Probability", f"{default_probability * 100:.2f}%")
        st.progress(default_probability)

    with col2:
        if default_probability < low_thresh:
            risk_tier = "LOW RISK"
            st.success(f"🟢 Risk Tier: **{risk_tier}**")
            decision = "Auto-Approve (Standard Interest Rate)"
        elif default_probability < high_thresh:
            risk_tier = "MEDIUM RISK"
            st.warning(f"🟡 Risk Tier: **{risk_tier}**")
            decision = "Conditional Review (Request Co-signer / Collateral)"
        else:
            risk_tier = "HIGH RISK"
            st.error(f"🔴 Risk Tier: **{risk_tier}**")
            decision = "Decline / Escalate to Senior Credit Officer"

    with col3:
        st.metric("Model Verdict", "Likely to Default" if prediction == 1 else "Creditworthy")
        st.write(f"**Recommended Action:** {decision}")

    st.subheader("🔎 Key Applicant Risk Drivers (vs. Portfolio Median)")
    deviations = {}
    for feat in medians.index:
        med_val = float(medians[feat])
        cust_val = float(customer_data[feat])
        pct_diff = ((cust_val - med_val) / abs(med_val)) * 100 if med_val != 0 else cust_val * 100
        deviations[feat] = pct_diff

    dev_df = pd.DataFrame({
        "Feature": list(deviations.keys()),
        "Applicant Value": [customer_data[f] for f in medians.index],
        "Portfolio Median": [medians[f] for f in medians.index],
        "% Deviation from Median": [round(deviations[f], 1) for f in medians.index]
    })
    dev_df["Abs_Dev"] = dev_df["% Deviation from Median"].abs()
    top_drivers = dev_df.sort_values(by="Abs_Dev", ascending=False).drop(columns=["Abs_Dev"]).head(5)

    st.dataframe(top_drivers, use_container_width=True, hide_index=True)

    report_df = input_data.copy()
    report_df["Default_Probability_%"] = round(default_probability * 100, 2)
    report_df["Risk_Tier"] = risk_tier
    report_df["Underwriting_Action"] = decision
    report_df["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st.download_button(
        "⬇️ Download Credit Assessment Report (CSV)",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name="credit_risk_assessment.csv",
        mime="text/csv"
    )

st.divider()
st.subheader("🧠 Global Model Explainability (SHAP Feature Importance)")
st.image("shap_summary.png", use_container_width=True)