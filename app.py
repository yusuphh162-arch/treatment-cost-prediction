import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Load the trained model
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

st.title("🏥 Treatment Cost Prediction App")

st.write("Enter patient information to predict treatment cost.")

# -----------------------------
# User Inputs
# -----------------------------

age = st.number_input("Age", min_value=0, max_value=120, value=30)
length_of_stay = st.number_input("Length of Stay (Days)", min_value=0, value=1)
med_cost = st.number_input("Medication Cost", min_value=0.0, value=0.0)
surgery_cost = st.number_input("Surgery Cost", min_value=0.0, value=0.0)
lab_cost = st.number_input("Lab Cost", min_value=0.0, value=0.0)
follow_up = st.number_input("Follow-up Visits", min_value=0, value=0)

gender = st.selectbox("Gender", ["Male", "Female", "Unknown"])
diagnosis = st.selectbox("Diagnosis",
                         ["Heart Disease", "Diabetes", "Malaria",
                          "Fracture", "Appendicitis",
                          "Hypertension", "Unknown"])

treatment = st.selectbox("Treatment Type", ["Surgery", "Medication", "Unknown"])
hospital = st.selectbox("Hospital Type", ["Private", "Public", "Unknown"])
insurance = st.selectbox("Insurance Status", ["Insured", "Uninsured", "Unknown"])
severity = st.selectbox("Severity Level", ["Mild", "Moderate", "Severe", "Unknown"])

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Treatment Cost"):

    input_data = {
        "Age": age,
        "length_of_stay": length_of_stay,
        "Medication_cost": med_cost,
        "Surgery_cost": surgery_cost,
        "Lab_cost": lab_cost,
        "follow_up_visits": follow_up,
        "Gender": gender,
        "Diagnosis": diagnosis,
        "Treatment_type": treatment,
        "Hospital_type": hospital,
        "Insurance_status": insurance,
        "Severity_level": severity
    }

    input_df = pd.DataFrame([input_data])

    # Apply one-hot encoding
    input_df = pd.get_dummies(input_df)

    # Add missing columns (important!)
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns to match training
    input_df = input_df[model_columns]

    prediction = model.predict(input_df)

    st.success(f"💰 Estimated Treatment Cost: {prediction[0]:,.0f}")
