"""Streamlit demo for the crop yield model.
Run:  streamlit run app.py
Put crop_yield_final_model.joblib (created by the notebook) in the same folder."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾")


@st.cache_resource
def load_model():
    return joblib.load("crop_yield_final_model.joblib")


model = load_model()

st.title("🌾 Crop Yield Predictor")
st.caption("Trained on a simulated dataset (2014-2023). Use it to explore the model, not to plan a real harvest.")

col1, col2 = st.columns(2)
with col1:
    crop = st.selectbox("Crop", ["Wheat", "Corn", "Rice", "Barley", "Soybean",
                                 "Cotton", "Sugarcane", "Tomato", "Potato", "Sunflower"])
    soil = st.selectbox("Soil type", ["Peaty", "Loamy", "Sandy", "Saline", "Clay"])
    ph = st.number_input("Soil pH", 4.0, 9.0, 6.5)
    quality = st.number_input("Soil quality", 0.0, 100.0, 37.0)
    month = st.slider("Month", 1, 12, 6)
with col2:
    temp = st.slider("Temperature (°C)", -5.0, 55.0, 22.0)
    hum = st.slider("Humidity (%)", 40.0, 80.0, 75.0)
    wind = st.slider("Wind speed", 0.0, 25.0, 10.0)
    n = st.number_input("Nitrogen (N)", 0.0, 100.0, 65.0)
    p = st.number_input("Phosphorus (P)", 0.0, 100.0, 53.0)
    k = st.number_input("Potassium (K)", 0.0, 100.0, 42.0)

# Same column names as the training data (Year is not a feature)
row = pd.DataFrame([{
    "Crop_Type": crop, "Soil_Type": soil, "Soil_pH": ph, "Temperature": temp,
    "Humidity": hum, "Wind_Speed": wind, "N": n, "P": p, "K": k,
    "Soil_Quality": quality, "Month": month,
}])

if st.button("Predict yield"):
    prediction = max(0.0, float(model.predict(row)[0]))   # yield cannot be negative
    st.success(f"Predicted yield: {prediction:.2f}")
    if temp < 10 or temp > 35 or hum < 65:
        st.info("These weather conditions are outside the range where this dataset ever shows a positive yield.")
