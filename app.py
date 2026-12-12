
import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature columns
model = joblib.load("rf_final_model.pkl")
model_features = joblib.load("model_features.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    layout="centered"
)

st.title("Student Performance Predictor")

st.write(
    "Enter your lifestyle and academic information "
    "to predict your exam score."
)

st.write(
    "Please note that this is just a predictive model, and will not be exactly what you will get on an exam"
)
st.divider()

st.header("Student Information")

with st.form("prediction_form"):

    study_hours = st.number_input(
        "Study Hours Per Day",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.5
    )

    sleep_hours = st.number_input(
        "Sleep Hours Per Day",
        min_value=0.0,
        max_value=24.0,
        value=8.0,
        step=0.5
    )

    physical_activity = st.number_input(
        "Physical Activity Hours Per Day",
        min_value=0.0,
        max_value=24.0,
        value=1.0,
        step=0.5
    )

    stress_level = st.selectbox(
        "Stress Level",
        ["Low", "Moderate", "High"]
    )

    submitted = st.form_submit_button("Predict Exam Score")

if submitted:
    user_input = pd.DataFrame([{
        "Study_Hours_Per_Day": study_hours,
        "Sleep_Hours_Per_Day": sleep_hours,
        "Physical_Activity_Hours_Per_Day": physical_activity,
        "Stress_Level": stress_level
    }])

    user_input_encoded = pd.get_dummies(
        user_input,
        drop_first=True
    )

    user_input_encoded = user_input_encoded.reindex(
        columns=model_features,
        fill_value=0
    )
    prediction = model.predict(user_input_encoded)[0]

    st.divider()
    st.subheader("Your Prediction")

    st.metric(
        label="Predicted Exam Score Equivalent",
        value=f"{prediction:.2f}"
    )
