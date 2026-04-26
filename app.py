import streamlit as st
import pickle
import numpy as np

# Page Config
st.set_page_config(page_title="House Price Predictor", layout="centered")

# Title
st.title("🏠 House Price Prediction App")
st.write("Enter the details below to predict house price")

# Load model + scaler + features
model = pickle.load(open("house_price_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# ==============================
# User Inputs
# ==============================

input_values = []

st.sidebar.header("Input Features")

for feature in features:
    value = st.sidebar.number_input(f"{feature}", value=0.0)
    input_values.append(value)

# ==============================
# Prediction
# ==============================

if st.button("Predict Price"):
    try:
        input_array = np.array([input_values])
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)

        st.success(f"💰 Estimated House Price: ₹ {prediction[0]:,.2f}")

    except Exception as e:
        st.error(f"Error: {e}")

# ==============================
# Footer
# ==============================

st.markdown("---")
st.write("Developed using Streamlit 🚀")