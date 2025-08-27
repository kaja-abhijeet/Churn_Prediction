# app.py
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(layout="centered", page_title="Churn Predictor Dashboard")
st.title("📊 Customer Churn Predictor — ML Dashboard")

st.write("Enter customer details below and predict churn probability using a trained ML model.")

# Load trained pipeline
model = joblib.load("model.joblib")

with st.form("churn_form"):
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=49.99)
    total_charges = st.number_input("Total charges", min_value=0.0, value=600.0)
    num_services = st.number_input("Number of services", min_value=0, max_value=10, value=3)

    gender = st.selectbox("Gender", ["Male","Female"])
    senior_citizen = st.selectbox("Senior citizen", [0,1])
    contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
    payment_method = st.selectbox("Payment method", ["Electronic check","Mailed check","Bank transfer","Credit card"])
    internet_service = st.selectbox("Internet service", ["DSL","Fiber optic","No"])

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    row = pd.DataFrame([{
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_services": num_services,
        "gender": gender,
        "senior_citizen": senior_citizen,
        "contract": contract,
        "payment_method": payment_method,
        "internet_service": internet_service
    }])
    proba = model.predict_proba(row)[:,1][0]
    st.metric("Churn probability", f"{proba:.2%}")
    st.write("Model prediction (threshold 0.5):", "Churn" if proba>0.5 else "Stay")
