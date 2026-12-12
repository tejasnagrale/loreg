import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Set page title and layout
st.set_page_config(page_title="Smart Logistics Delay Predictor", layout="centered")

st.title("🚚 Smart Logistics Delay Predictor")
st.write("""
This interactive app predicts whether a package delivery will be **Late** or **On-Time** 
using our optimized, class-balanced Random Forest model.
""")

# Load the saved model
@st.cache_resource
def load_model():
    return joblib.load('balanced_rf_model.joblib')

model = load_model()

st.subheader("Enter Shipment Details")

# Numeric features input matching the columns in X_rf exactly
customer_rating = st.slider("Customer Rating (1.0 - 5.0)", 1.0, 5.0, 4.2, 0.1)
discount_percent = st.slider("Discount Percent (%)", 0, 100, 10, 1)
order_value = st.number_input("Order Value ($)", min_value=1.0, max_value=10000.0, value=150.0, step=1.0)
processing_time_hours = st.number_input("Processing Time (Hours)", min_value=0.0, max_value=100.0, value=12.0, step=0.5)
warehouse_distance_km = st.number_input("Warehouse Distance (km)", min_value=0.1, max_value=1000.0, value=15.0, step=1.0)
dispatch_delay_hours = st.number_input("Dispatch Delay (Hours)", min_value=0.0, max_value=72.0, value=2.0, step=0.5)
estimated_delivery_days = st.slider("Estimated Delivery (Days)", 1, 30, 5)
shipping_risk_score = st.slider("Shipping Risk Score (1.0 - 5.0)", 1.0, 5.0, 2.5, 0.1)
delivery_efficiency_score = st.slider("Delivery Efficiency Score (0 - 100)", 0.0, 100.0, 85.0, 1.0)
seller_performance_score = st.slider("Seller Performance Score (0 - 100)", 0.0, 100.0, 90.0, 1.0)

# Categorical features as select boxes
traffic_level = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
weather_condition = st.selectbox("Weather Condition", ["Clear", "Rainy", "Stormy", "Snowy"])

# Binary indicators
holiday_period = st.selectbox("Is it a Holiday Period?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
peak_season = st.selectbox("Is it Peak Season?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Map categories to the encoded columns
traffic_medium = 1 if traffic_level == "Medium" else 0
traffic_low = 1 if traffic_level == "Low" else 0

weather_rainy = 1 if weather_condition == "Rainy" else 0
weather_stormy = 1 if weather_condition == "Stormy" else 0
weather_snowy = 1 if weather_condition == "Snowy" else 0

# Assemble input array in the exact order of features used in X_rf
input_data = {
    'customer_rating': customer_rating,
    'discount_percent': discount_percent,
    'order_value': order_value,
    'processing_time_hours': processing_time_hours,
    'warehouse_distance_km': warehouse_distance_km,
    'dispatch_delay_hours': dispatch_delay_hours,
    'estimated_delivery_days': estimated_delivery_days,
    'shipping_risk_score': shipping_risk_score,
    'delivery_efficiency_score': delivery_efficiency_score,
    'seller_performance_score': seller_performance_score,
    'holiday_period': holiday_period,
    'peak_season': peak_season,
    'traffic_level_Low': traffic_low,
    'traffic_level_Medium': traffic_medium,
    'weather_condition_Rainy': weather_rainy,
    'weather_condition_Snowy': weather_snowy,
    'weather_condition_Stormy': weather_stormy
}

# Streamlit app prediction flow
if st.button("Predict Delay"):
    features_df = pd.DataFrame([input_data])
    
    # Get predictions & probability scores
    prediction = model.predict(features_df)[0]
    probabilities = model.predict_proba(features_df)[0]
    
    st.markdown("--- ")
    if prediction == 1:
        st.error(f"🚨 Prediction: DELAYED (Probability: {probabilities[1]:.2%})")
    else:
        st.success(f"✅ Prediction: ON-TIME (Probability: {probabilities[0]:.2%})")
