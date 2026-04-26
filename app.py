import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="centered"
)

# ── Load Model & Scaler ───────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("model/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    return model, scaler, feature_columns

model, scaler, feature_columns = load_artifacts()

# ── UI ────────────────────────────────────────────────────
st.title("📡 Customer Churn Predictor")
st.markdown("Fill in customer details to predict whether they are likely to churn.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Account Info")
    tenure            = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges   = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
    total_charges     = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * 65), step=10.0)
    contract          = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method    = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

with col2:
    st.subheader("🌐 Services")
    internet_service  = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security   = st.selectbox("Online Security",  ["Yes", "No", "No internet service"])
    online_backup     = st.selectbox("Online Backup",    ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection",["Yes", "No", "No internet service"])
    tech_support      = st.selectbox("Tech Support",     ["Yes", "No", "No internet service"])
    streaming_tv      = st.selectbox("Streaming TV",     ["Yes", "No", "No internet service"])
    streaming_movies  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

st.divider()

col3, col4 = st.columns(2)
with col3:
    st.subheader("👤 Demographics")
    gender      = st.selectbox("Gender", ["Male", "Female"])
    senior      = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner     = st.selectbox("Has Partner", ["Yes", "No"])
    dependents  = st.selectbox("Has Dependents", ["Yes", "No"])

with col4:
    st.subheader("📞 Phone Service")
    phone_service   = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines  = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

st.divider()

if st.button("🔍 Predict Churn", use_container_width=True, type="primary"):

    # ── Build raw input dict ──────────────────────────────
    raw = {
        "tenure":            tenure,
        "MonthlyCharges":    monthly_charges,
        "TotalCharges":      total_charges,
        "gender":            1 if gender == "Male" else 0,
        "SeniorCitizen":     1 if senior == "Yes" else 0,
        "Partner":           1 if partner == "Yes" else 0,
        "Dependents":        1 if dependents == "Yes" else 0,
        "PhoneService":      1 if phone_service == "Yes" else 0,
        "PaperlessBilling":  1 if paperless_billing == "Yes" else 0,
    }

    # One-hot encoded columns — match get_dummies(drop_first=True) logic
    ohe_fields = {
        "MultipleLines":    multiple_lines,
        "InternetService":  internet_service,
        "OnlineSecurity":   online_security,
        "OnlineBackup":     online_backup,
        "DeviceProtection": device_protection,
        "TechSupport":      tech_support,
        "StreamingTV":      streaming_tv,
        "StreamingMovies":  streaming_movies,
        "Contract":         contract,
        "PaymentMethod":    payment_method,
    }

    # Create a zero-filled dict for all feature columns
    input_dict = {col: 0 for col in feature_columns}

    # Fill in numeric + binary
    for k, v in raw.items():
        if k in input_dict:
            input_dict[k] = v

    # Fill in one-hot encoded fields
    for field, value in ohe_fields.items():
        col_name = f"{field}_{value}"
        if col_name in input_dict:
            input_dict[col_name] = 1

    input_df = pd.DataFrame([input_dict])[feature_columns]

    # Scale numerical columns
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # ── Predict ───────────────────────────────────────────
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # ── Display Result ────────────────────────────────────
    if prediction == 1:
        st.error(f"### ⚠️ High Churn Risk — {probability*100:.1f}% probability")
        st.markdown("**Recommended Actions:**")
        st.markdown("- Offer a contract upgrade discount")
        st.markdown("- Proactively reach out with retention offer")
        st.markdown("- Review their monthly charges for a better plan")
    else:
        st.success(f"### ✅ Low Churn Risk — {probability*100:.1f}% probability")
        st.markdown("This customer is likely to stay. Continue providing good service!")

    # Probability bar
    st.progress(float(probability), text=f"Churn Probability: {probability*100:.1f}%")

st.markdown("---")
st.caption("Model: XGBoost (Tuned) | Dataset: telecom_churn_data.csv | Balanced with SMOTE")