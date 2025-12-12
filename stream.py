import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")

# Load model
model = joblib.load("diabetes_model.pkl")

st.title("🩺 Diabetes Risk Prediction App")
st.write("Enter patient data below to estimate the risk of diabetes.")

# Input form
with st.form("input_form"):
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 50, 200, 120)
    blood_pressure = st.number_input("Blood Pressure", 40, 150, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 400, 80)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 18, 100, 30)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Prepare input
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]])

    # Prediction & probability
    prob = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High risk of diabetes\nProbability: {prob:.2f}")
    else:
        st.success(f"✅ Low risk of diabetes\nProbability: {prob:.2f}")

    # Interpretation
    st.write("---")
    st.write("### What this means")
    if prediction == 1:
        st.write("The model suggests that the patient may benefit from medical follow-up or lifestyle changes.")
    else:
        st.write("The model suggests low risk, but regular check-ups are still recommended.")
