import streamlit as st
import numpy as np
import joblib
from keras.models import load_model

# Load saved model and tools
model = load_model("spai_model.keras")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Streamlit UI
st.set_page_config(page_title="SpAI – Satellite Anomaly Detector", layout="centered")
st.title("🛰 SpAI – Satellite Performance & Anomaly Intelligence")
st.markdown("This app predicts whether a satellite telemetry log is *Normal* or *Anomaly* using a deep learning model.")

st.subheader("📥 Enter Telemetry Data")

# Example: 10 input features (adjust as per your real data)
feature_names = [f"Feature {i+1}" for i in range(scaler.mean_.shape[0])]

user_input = []
for fname in feature_names:
    val = st.number_input(fname, format="%.4f")
    user_input.append(val)

# Predict button
if st.button("🚀 Predict"):
    # Preprocess input
    input_array = np.array(user_input).reshape(1, -1)
    scaled_input = scaler.transform(input_array)

    # Predict
    prediction_probs = model.predict(scaled_input)
    predicted_class = np.argmax(prediction_probs, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    confidence = prediction_probs[0][predicted_class]

    # Display results
    if predicted_label == "Anomaly" or predicted_class == 1:
        st.error(f"❗ Predicted: Anomaly (Confidence: {confidence:.2f})")
    else:
        st.success(f"✅ Predicted: Normal (Confidence: {confidence:.2f})")