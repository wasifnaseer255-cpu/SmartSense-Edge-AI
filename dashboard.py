import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ==========================================
# CONFIGURATION
# ==========================================
st.set_page_config(page_title="SmartSense: AI Maintenance", layout="wide")

# Custom CSS to make it look "Industrial"
st.markdown("""
    <style>
    .big-font { font-size: 30px !important; font-weight: bold; }
    .metric-card { background-color: #1E1E1E; padding: 20px; border-radius: 10px; border: 1px solid #333; }
    .stApp { background-color: #0E1117; color: white; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 1. LOAD DATA & RETRAIN MODEL (Fast)
# ==========================================
@st.cache_resource
def load_system():
    # Load dataset
    df = pd.read_csv("bearing_dataset.csv") # Make sure this file is in the same folder!
    X = df.drop("Label", axis=1)
    y = df["Label"]
    
    # Retrain quickly for the demo
    model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
    model.fit(X, y)
    
    return model, X, y

try:
    model, X, y = load_system()
except FileNotFoundError:
    st.error("Error: 'bearing_dataset.csv' not found. Please download it from Colab and place it next to this script.")
    st.stop()

# ==========================================
# 2. DASHBOARD LAYOUT
# ==========================================
st.title("🏭 SmartSense: Edge AI Predictive Maintenance")
st.markdown("Real-time vibration monitoring and fault detection system.")

col1, col2 = st.columns([2, 1])

# Placeholders for live updates
with col1:
    chart_holder = st.empty()
    
with col2:
    status_holder = st.empty()
    metric_holder = st.empty()

# ==========================================
# 3. LIVE SIMULATION LOOP
# ==========================================
# We simulate a "Live Stream" by iterating through the dataset
start_btn = st.button("▶ Start Monitoring Simulation")

if start_btn:
    # Let's pick a slice of data that transitions from Healthy -> Faulty
    # We use the same range you plotted: 200 to 700
    simulation_data = X.iloc[400:600].reset_index(drop=True) # Shortened for demo speed
    
    history_amp = []
    
    for i in range(len(simulation_data)):
        # 1. Get "Live" Data Point
        row = simulation_data.iloc[i]
        
        # 2. Predict (Inference)
        prediction = model.predict([row])[0]
        
        # 3. Update Visuals
        current_amp = row['Amp_1'] # Use 1st feature as proxy for vibration level
        history_amp.append(current_amp)
        
        # Keep chart moving (show last 50 points)
        if len(history_amp) > 50:
            history_amp.pop(0)
            
        # Draw Chart
        chart_data = pd.DataFrame(history_amp, columns=["Vibration Amplitude"])
        chart_holder.line_chart(chart_data)
        
        # Update Status Panel
        if prediction == 0:
            status_html = """
            <div style='background-color: #00CC00; padding: 20px; border-radius: 10px; text-align: center;'>
                <h2 style='color: white; margin:0;'>✅ SYSTEM HEALTHY</h2>
                <p style='color: white; margin:0;'>Running Normal</p>
            </div>
            """
        else:
            status_html = """
            <div style='background-color: #CC0000; padding: 20px; border-radius: 10px; text-align: center; animation: blink 1s infinite;'>
                <h2 style='color: white; margin:0;'>⚠️ CRITICAL FAULT</h2>
                <p style='color: white; margin:0;'>Bearing Failure Detected!</p>
            </div>
            """
            
        status_holder.markdown(status_html, unsafe_allow_html=True)
        
        # Metrics
        metric_holder.markdown(f"""
        **Live Sensor Data:**
        * Dominant Freq: `{row['Freq_1']:.1f} Hz`
        * Amplitude: `{row['Amp_1']:.4f}`
        * Inference Time: `< 1ms`
        """)
        
        # Speed of simulation
        time.sleep(0.05)