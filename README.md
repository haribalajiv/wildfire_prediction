# Wildfire Prediction Dashboard 🌲🔥

A professional machine learning-powered web application built with **Streamlit** to estimate forest fire risk using real-time weather observations and Fire Weather Index (FWI) components. 

The core predictive engine is powered by an optimized **XGBoost Classifier** trained on the Montesinho Natural Park dataset, with input preprocessing managed by a pre-configured **StandardScaler**.

<p align="center">
  <img src="screenshots/interface_1.png" alt="Wildfire Prediction Dashboard" width="100%" style="border-radius: 8px;">
</p>

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have **Python 3.9 to 3.12** installed on your system.

### 2. Installation
Clone or download the project workspace, navigate to the directory, and install the required dependencies:

```bash
# Install required dependencies
pip install -r requirements.txt
```

### 3. Running the Dashboard
Launch the Streamlit app locally:

```bash
streamlit run app.py
```
The app will automatically open in your default browser at `http://localhost:8501`.

---

## 📂 Project Structure

```
wildfire/
├── app.py                  # Main Streamlit dashboard application (UI and Page Layout)
├── models/
│   ├── scaler.pkl          # Pre-trained StandardScaler for input preprocessing
│   └── xgboost_forest_fire_model1.pkl # Pre-trained multi-class XGBClassifier model
├── utils/
│   ├── __init__.py         # Package initialization
│   ├── predict.py          # Model inference, scaler logic, and error handling
│   └── ui_helpers.py       # Custom HTML templates, metrics, and visualization helpers
├── requirements.txt        # Pinned Python package dependencies
└── README.md               # Project documentation (this file)
```

---

## 📊 Feature Reference

The model expects exactly 8 meteorological and FWI features in the following order:

| Feature Name | Category | Description | Standard Range | Historical Mean |
| :--- | :--- | :--- | :--- | :--- |
| **temp** | Weather | Ambient Temperature (°C) | 2.2 to 33.3 °C | **18.93 °C** |
| **RH** | Weather | Relative Humidity (%) | 15.0% to 100.0% | **44.69%** |
| **wind** | Weather | Wind Speed (km/h) | 0.4 to 9.4 km/h | **3.99 km/h** |
| **rain** | Weather | Daily precipitation (mm/m²) | 0.0 to 6.4 mm | **0.02 mm** |
| **FFMC** | FWI | Fine Fuel Moisture Code | 18.7 to 96.2 | **90.80** |
| **DMC** | FWI | Duff Moisture Code | 1.1 to 291.3 | **111.47** |
| **DC** | FWI | Drought Code | 7.9 to 860.6 | **552.76** |
| **ISI** | FWI | Initial Spread Index | 0.0 to 56.1 | **9.08** |

---

## 🧠 Risk Level Mapping

The underlying machine learning model outputs four discrete classes representing fire severity/extent levels ($0, 1, 2, 3$). These classes are mapped dynamically to user-friendly risk alerts:
*   🟢 **Low Risk** (Class 0): Safe or minimal risk.
*   🟡 **Moderate Risk** (Class 1): Moderate potential for ignition/spread.
*   🔴 **High Risk** (Classes 2 & 3): Extremely high potential for rapid propagation.

Confidence scores represent the model's computed probability for each class, with High Risk representing the cumulative probability of Class 2 and Class 3.

---

## ☁️ Streamlit Community Cloud Deployment

This repository is pre-configured and ready to deploy on **Streamlit Community Cloud**:
1. Commit all files (including `models/` directory) and push to a public GitHub repository.
2. Sign in to [Streamlit Share](https://share.streamlit.io/).
3. Click **New App**, select your repository, branch, and specify `app.py` as the main entry point.
4. Click **Deploy**. Streamlit will automatically read `requirements.txt`, install dependencies, and launch the app online.

---

## 📸 Application Gallery

Here is a visual walkthrough of the dashboard components and features:

### 1. Main Dashboard Interface
The primary control panel with real-time parameter adjustment sliders and quick-action metrics.
<p align="center">
  <img src="screenshots/interface_1.png" alt="Main User Interface" width="100%" style="border-radius: 8px;">
</p>

### 2. Probability Breakdown
Visualizing multi-class prediction confidence scores mapped from the XGBoost classifier.
<p align="center">
  <img src="screenshots/probability_breakdown.png" alt="Probability Breakdown" width="100%" style="border-radius: 8px;">
</p>

### 3. Risk Assessment & Safety Measures
Dynamic, color-coded safety recommendations based on predicted fire hazard severity.
<p align="center">
  <img src="screenshots/risk_and_action_safety_measures.png" alt="Risk Assessment & Safety Measures" width="100%" style="border-radius: 8px;">
</p>

### 4. FWI Component Explanations
Educational component detail explaining Fine Fuel Moisture Code, Duff Moisture Code, Drought Code, and Initial Spread Index.
<p align="center">
  <img src="screenshots/component_explain .png" alt="FWI Component Explanation" width="100%" style="border-radius: 8px;">
</p>

### 5. Model Architecture & Pipeline
Detailed walkthrough of the preprocessing scaler and model training pipeline.
<p align="center">
  <img src="screenshots/ml_architecture_explain .png" alt="Machine Learning Model Architecture" width="100%" style="border-radius: 8px;">
</p>

---

## ✍️ Author

**Haribalaji V**  
*Velammal College of Engineering and Technology*
