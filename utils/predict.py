import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Setup paths relative to the current file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_forest_fire_model1.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

@st.cache_resource
def load_prediction_resources():
    """
    Loads and caches the XGBoost classifier and StandardScaler.
    Raises FileNotFoundError with configuration advice if model assets are missing.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        missing = []
        if not os.path.exists(MODEL_PATH):
            missing.append(f"xgboost_forest_fire_model1.pkl (Expected at: {MODEL_PATH})")
        if not os.path.exists(SCALER_PATH):
            missing.append(f"scaler.pkl (Expected at: {SCALER_PATH})")
        
        err_msg = (
            "Model configuration files are missing!\n\n"
            f"Missing files:\n" + "\n".join(f"- {m}" for m in missing) + "\n\n"
            "Please ensure that the trained `.pkl` files are placed inside the `models/` directory."
        )
        raise FileNotFoundError(err_msg)
        
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def predict_wildfire_risk(ffmc, dmc, dc, isi, temp, rh, wind, rain):
    """
    Takes 8 raw meteorological and fire weather indices, scales them using the pre-trained scaler,
    and runs XGBoost classifier prediction.
    
    Returns:
        dict: A dictionary containing predicted class, risk level, confidence score, and risk breakdown.
    """
    model, scaler = load_prediction_resources()
    
    # Construct a DataFrame with exact feature names to prevent scikit-learn warnings
    feature_names = ['FFMC', 'DMC', 'DC', 'ISI', 'temp', 'RH', 'wind', 'rain']
    input_data = pd.DataFrame([[ffmc, dmc, dc, isi, temp, rh, wind, rain]], columns=feature_names)
    
    # Preprocess using the StandardScaler
    scaled_data = scaler.transform(input_data)
    
    # Run XGBoost inference
    pred_class = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]
    
    # Map predictions to 3 risk levels requested: Low, Moderate, High Risk
    # Class 0 -> Low Risk
    # Class 1 -> Moderate Risk
    # Class 2 & 3 -> High Risk
    
    low_prob = float(probabilities[0])
    moderate_prob = float(probabilities[1])
    high_prob = float(probabilities[2] + probabilities[3])
    
    if pred_class == 0:
        risk_level = "Low Risk"
        confidence = low_prob
    elif pred_class == 1:
        risk_level = "Moderate Risk"
        confidence = moderate_prob
    else:  # Class 2 or 3
        risk_level = "High Risk"
        confidence = high_prob
        
    return {
        'predicted_class': int(pred_class),
        'risk_level': risk_level,
        'confidence': confidence,
        'probabilities': {
            'Low Risk': low_prob,
            'Moderate Risk': moderate_prob,
            'High Risk': high_prob
        }
    }
