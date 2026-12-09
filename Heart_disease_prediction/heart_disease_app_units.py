from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


# -----------------------------
# Load trained model
# -----------------------------
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().with_name("disease_prediction.pkl")
    with open(model_path, "rb") as file:
        return pickle.load(file)


st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's information below.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


# -----------------------------
# Patient inputs
# -----------------------------
st.subheader("Patient Details")

age = st.number_input(
    "Age (years)",
    min_value=1,
    max_value=100,
    value=30,
    step=1,
    help="Allowed input range: 1–100 years."
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

st.subheader("Clinical Measurements")

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    min_value=150,
    max_value=349,
    value=200,
    step=1,
    help="Allowed input range in this model: 150–349 mg/dL."
)

blood_pressure = st.number_input(
    "Blood Pressure (mmHg)",
    min_value=90,
    max_value=179,
    value=120,
    step=1,
    help="Allowed input range in this model: 90–179 mmHg. Confirm whether your dataset records systolic or another blood-pressure measure."
)

heart_rate = st.number_input(
    "Heart Rate (beats per minute, bpm)",
    min_value=60,
    max_value=99,
    value=75,
    step=1,
    help="Allowed input range in this model: 60–99 bpm."
)

blood_sugar = st.number_input(
    "Blood Sugar (mg/dL)",
    min_value=70,
    max_value=199,
    value=100,
    step=1,
    help="Allowed input range in this model: 70–199 mg/dL. Use the same blood-sugar measurement type as the training dataset."
)

st.subheader("Lifestyle and Medical History")

smoking = st.selectbox(
    "Smoking Status",
    ["Current", "Former", "Never"]
)

alcohol_intake = st.selectbox(
    "Alcohol Intake",
    ["Heavy", "Moderate", "None"]
)

exercise_hours = st.number_input(
    "Exercise (hours per week)",
    min_value=0,
    max_value=9,
    value=2,
    step=1,
    help="Allowed input range in this model: 0–9 hours per week. Confirm the time basis used in your training dataset."
)

stress_level = st.number_input(
    "Stress Level (scale: 1–10)",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
    help="Allowed input range: 1–10. This is a scale, not a physical unit."
)

family_history = st.selectbox(
    "Family History of Heart Disease",
    ["No", "Yes"]
)

diabetes = st.selectbox(
    "Diabetes",
    ["No", "Yes"]
)

obesity = st.selectbox(
    "Obesity",
    ["No", "Yes"]
)

exercise_induced_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["No", "Yes"]
)

chest_pain_type = st.selectbox(
    "Chest Pain Type",
    ["Asymptomatic", "Atypical Angina", "Non-anginal Pain", "Typical Angina"]
)


# -----------------------------
# Build input DataFrame
# Keep feature names and order consistent with model training.
# -----------------------------
input_dataframe = pd.DataFrame({
    "Age": [age],
    "Gender": [gender],
    "Cholesterol": [cholesterol],
    "Blood Pressure": [blood_pressure],
    "Heart Rate": [heart_rate],
    "Smoking": [smoking],
    "Alcohol Intake": [alcohol_intake],
    "Exercise Hours": [exercise_hours],
    "Family History": [family_history],
    "Diabetes": [diabetes],
    "Obesity": [obesity],
    "Stress Level": [stress_level],
    "Blood Sugar": [blood_sugar],
    "Exercise Induced Angina": [exercise_induced_angina],
    "Chest Pain Type": [chest_pain_type],
})


# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict", type="primary", use_container_width=True):
    try:
        probabilities = model.predict_proba(input_dataframe)

        highest_probability_index = probabilities[0].argmax()
        highest_probability = probabilities[0][highest_probability_index] * 100
        predicted_class = model.classes_[highest_probability_index]

        st.subheader("Prediction Result")

        if predicted_class == 1:
            st.warning(
                f"Model prediction: Heart disease (class 1) — "
                f"{highest_probability:.2f}% model confidence."
            )
        else:
            st.success(
                f"Model prediction: No heart disease (class 0) — "
                f"{highest_probability:.2f}% model confidence."
            )

        st.caption(
            "This is a machine-learning prediction, not a medical diagnosis. "
            "It should not be used as a substitute for evaluation by a qualified clinician."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
