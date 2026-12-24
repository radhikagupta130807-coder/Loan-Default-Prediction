# 🏦 CreditRisk AI: Loan Default Prediction & Underwriting System

### 🚀 Live Demo: [CreditRisk AI Scoring App](https://creditrisk-underwriting-ai.streamlit.app/)

## 📌 Project Overview
An end-to-end Machine Learning credit risk assessment system built using **Python, Scikit-Learn, SHAP, and Streamlit**. It evaluates applicant financial profiles to predict loan default probability, segment borrowers into risk tiers, and provide explainable underwriting recommendations.

## 🎯 Key Features
- **Real-Time Default Probability & Risk Segmentation:** Classifies applicants into **Low, Medium, or High Risk** tiers with customizable credit policy cutoffs.
- **Applicant Risk Driver Analysis:** Compares borrower metrics against portfolio medians to highlight top risk deviations.
- **Global Model Explainability (SHAP):** Visualizes feature importance across the lending portfolio using SHAP values.
- **Automated Underwriting Memo:** Generates downloadable CSV credit risk assessment reports for audit and compliance.

## 🛠 Tech Stack
- **Language:** Python
- **ML & Explainability:** Scikit-Learn, SHAP, Joblib, Pandas, NumPy
- **Web Framework & Visualization:** Streamlit, Matplotlib

## 📂 Project Structure
```text
Loan-Default-Prediction-/
├── data/                 # Raw and processed credit datasets
├── models/               # Serialized Decision Tree model & feature medians
├── app.py                # Interactive Streamlit Credit Risk Web App
├── train_model.py        # Model training & evaluation pipeline
├── shap_summary.png      # Global SHAP feature importance plot
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation
```
