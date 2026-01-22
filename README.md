# 🏭 SmartSense: Edge AI Predictive Maintenance System

![Project Status](https://img.shields.io/badge/Status-Completed-success)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Tech](https://img.shields.io/badge/Edge_AI-TinyML-orange)

**SmartSense** is an end-to-end Industrial IoT (IIoT) solution designed to predict machinery failures before they happen. By analyzing vibration sensor data using Digital Signal Processing (DSP) and Machine Learning, the system identifies motor bearing faults in real-time.

This project demonstrates the full pipeline from **raw sensor data processing** to **embedded C++ deployment** for microcontrollers.

---

## 📺 Live Dashboard Demo
*(Upload your GIF/Video here and link it. Example: `![Demo](demo.gif)`) - This dashboard simulates real-time inference on the edge device.*

---

## 🧠 How It Works (The Pipeline)

### 1. Signal Processing (FFT)
Raw vibration data is noisy and difficult for standard ML models to interpret.
* **Technique:** Fast Fourier Transform (FFT).
* **Why:** Converted time-domain signals into the **frequency domain** to isolate specific fault signatures (e.g., ball pass frequency).
* **Result:** Reduced data size by 90% while increasing model accuracy.

### 2. Machine Learning Model
* **Algorithm:** Random Forest Classifier (Optimized for embedded systems).
* **Training Data:** NASA IMS Bearing Dataset.
* **Performance:** 99.8% Accuracy on validation set.
* **Generalization:** Validated on "unseen" transition data to ensure it tracks degradation trends rather than memorizing noise.

### 3. Edge AI Deployment (TinyML)
* **Conversion:** The trained Python model was ported to **pure C++** using `micromlgen`.
* **Hardware Compatibility:** The generated `model.h` file allows this AI to run on **ESP32, STM32, or Arduino** without an operating system or internet connection.

---

## 📂 Project Structure
```text
SmartSense/
├──dashboard.py                  # Streamlit Dashboard for real-time simulation
├── smartsense.py           # FFT logic and Feature 
├── model.h                 # GENERATED C++ CODE (The Edge AI Model)
├── bearing_dataset.csv     # Processed feature dataset
└── requirements.txt        # Dependencies