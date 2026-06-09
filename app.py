import streamlit as st
import numpy as np
import pandas as pd
import os

# Import utilities
from utils.predict import predict_wildfire_risk, load_prediction_resources
from utils.ui_helpers import inject_custom_css, get_risk_badge, draw_gauge, draw_feature_deviations

# 1. Page Configuration
st.set_page_config(
    page_title="Wildfire Risk Prediction Dashboard",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS Styling
inject_custom_css()

# Header Section
st.markdown('<div class="main-title">Wildfire Risk Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Machine Learning Meteorological Danger Index & Behavior Analysis</div>', unsafe_allow_html=True)

# 3. Model Verification & Resource Loading
model_available = True
try:
    model, scaler = load_prediction_resources()
except FileNotFoundError as e:
    st.error("⚠️ System Initialization Failed: Pre-trained Models Missing")
    st.markdown(f"""
    <div class="glass-card" style="border-left: 5px solid #EF4444;">
        <strong>Error Details:</strong><br>
        {str(e)}
        <br><br>
        <strong>How to Resolve:</strong>
        <ol>
            <li>Create a folder named <code>models</code> in your project directory.</li>
            <li>Place your trained model as <code>models/xgboost_forest_fire_model1.pkl</code>.</li>
            <li>Place your fitted scaler as <code>models/scaler.pkl</code>.</li>
            <li>Restart the Streamlit application.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    model_available = False

if model_available:
    # 4. Sidebar Input Layout
    st.sidebar.markdown("### 🎛️ Weather & Fuel Controls")
    st.sidebar.caption("Adjust sliders to update predictions in real-time.")
    
    # Expander 1: Weather Observations
    with st.sidebar.expander("🌡️ Weather Observations", expanded=True):
        temp = st.slider(
            "Temperature (°C)",
            min_value=2.0, max_value=45.0, value=18.9, step=0.1,
            help="Noon temperature in Celsius degrees. (Dataset average: 18.9 °C)",
            key="temp_input"
        )
        rh = st.slider(
            "Relative Humidity (%)",
            min_value=10.0, max_value=100.0, value=44.7, step=0.5,
            help="Relative Humidity in percentage. Lower humidity makes fuels dry out faster. (Dataset average: 44.7%)",
            key="rh_input"
        )
        wind = st.slider(
            "Wind Speed (km/h)",
            min_value=0.4, max_value=20.0, value=4.0, step=0.1,
            help="Wind speed. High winds supply oxygen and accelerate fire spread. (Dataset average: 4.0 km/h)",
            key="wind_input"
        )
        rain = st.slider(
            "Precipitation (mm/m²)",
            min_value=0.0, max_value=10.0, value=0.0, step=0.1,
            help="Precipitation/rain in the last 24 hours. (Dataset average: 0.02 mm)",
            key="rain_input"
        )

    # Expander 2: Fire Weather Index Components
    with st.sidebar.expander("📝 Fire Weather Index (FWI) Codes", expanded=True):
        ffmc = st.slider(
            "Fine Fuel Moisture Code (FFMC)",
            min_value=18.0, max_value=101.0, value=90.8, step=0.1,
            help="Moisture of surface litter & fine fuels. Drier fuels ignite more easily. Range: 18 to 101. (Dataset average: 90.8)",
            key="ffmc_input"
        )
        dmc = st.slider(
            "Duff Moisture Code (DMC)",
            min_value=1.0, max_value=300.0, value=111.5, step=0.1,
            help="Moisture content of loosely compacted organic duff layer. (Dataset average: 111.5)",
            key="dmc_input"
        )
        dc = st.slider(
            "Drought Code (DC)",
            min_value=7.0, max_value=900.0, value=552.8, step=0.1,
            help="Moisture content of deep, compact organic layers. Reflects seasonal drought. (Dataset average: 552.8)",
            key="dc_input"
        )
        isi = st.slider(
            "Initial Spread Index (ISI)",
            min_value=0.0, max_value=60.0, value=9.1, step=0.1,
            help="Expected rate of fire spread, combining wind speed and FFMC. (Dataset average: 9.1)",
            key="isi_input"
        )

    # Sidebar Footer
    st.sidebar.markdown("---")
    st.sidebar.caption("⚡ Model: XGBoost Multi-Class Classifier")
    st.sidebar.caption("📊 Preprocessor: StandardScaler")

    # 5. Core Inference
    prediction = predict_wildfire_risk(ffmc, dmc, dc, isi, temp, rh, wind, rain)
    risk_level = prediction['risk_level']
    confidence = prediction['confidence']
    probs = prediction['probabilities']
    
    # 6. Dashboard Layout
    col_left, col_right = st.columns([1, 1.2], gap="large")
    
    with col_left:
        # Styled Risk Badge
        st.markdown(get_risk_badge(risk_level, confidence), unsafe_allow_html=True)
        
        # Plotly Gauge Chart
        fig_gauge = draw_gauge(probs)
        st.plotly_chart(fig_gauge, use_container_width=True)
        
    with col_right:
        # Compute scaled feature deviations to pass to the bar chart
        # Using the standard scaler parameters we loaded during inspection:
        # features order: FFMC, DMC, DC, ISI, temp, RH, wind, rain
        means = np.array([90.8019370, 111.474092, 552.756901, 9.08256659, 18.9334140, 44.6949153, 3.99491525, 0.02469733])
        stds = np.array([4.28419542, 63.26954316, 248.01366748, 4.65059409, 5.73515536, 16.34121331, 1.73115542, 0.32828001])
        raw_inputs = np.array([ffmc, dmc, dc, isi, temp, rh, wind, rain])
        scaled_deviations = (raw_inputs - means) / stds
        
        feature_names = ['FFMC', 'DMC', 'DC', 'ISI', 'temp', 'RH', 'wind', 'rain']
        
        # Plotly Feature Deviations Chart
        fig_deviations = draw_feature_deviations(scaled_deviations, feature_names)
        st.plotly_chart(fig_deviations, use_container_width=True)

    # 7. Probability Breakdown Section
    st.markdown("""
    <div class="glass-card">
        <div class="glass-card-header">📋 Probability Breakdown by Risk Category</div>
    """, unsafe_allow_html=True)
    
    # Custom colored progress bars for the three risk categories
    p_low = probs['Low Risk']
    p_mod = probs['Moderate Risk']
    p_high = probs['High Risk']
    
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        st.metric("Low Risk Probability", f"{p_low*100:.1f}%")
        st.progress(p_low)
    with col_p2:
        st.metric("Moderate Risk Probability", f"{p_mod*100:.1f}%")
        st.progress(p_mod)
    with col_p3:
        st.metric("High Risk Probability (Cumulative)", f"{p_high*100:.1f}%")
        st.progress(p_high)
        
    st.markdown("</div>", unsafe_allow_html=True)

    # 8. Project Description & Documentation
    st.markdown("""
    <div class="glass-card">
        <div class="glass-card-header">ℹ️ How This Wildfire Prediction System Works</div>
        <p>This system uses a machine learning classifier to estimate forest fire risk based on 
        the Canadian Forest Fire Weather Index (FWI) System combined with direct weather observations. 
        The model analyzes <strong>meteorological factors</strong> and <strong>fuel moisture conditions</strong> to assess 
        both the ease of ignition and the potential rate of fire propagation.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["🔥 FWI Components Explained", "🧠 Machine Learning Architecture", "🛡️ Risk Actions & Safety Protocols"])
    
    with tab1:
        st.markdown("""
        ### Understanding the Fire Weather Index (FWI) Components
        The Canadian Forest Fire Weather Index (FWI) System consists of six components that assess fuel moisture and fire behavior:
        
        1. **Fine Fuel Moisture Code (FFMC) [Slider value: 18.0 - 101.0]**
           - **What it is:** A numerical rating of the moisture content of litter and other cured fine fuels (e.g., needles, twigs, leaves).
           - **Significance:** Represents ease of ignition. Highly sensitive to daily weather changes. Values above **90** indicate dry, highly flammable fuels.
           
        2. **Duff Moisture Code (DMC) [Slider value: 1.0 - 300.0]**
           - **What it is:** A numerical rating of the average moisture content of loosely compacted organic layers of moderate depth.
           - **Significance:** Indicates fuel consumption in medium-sized woody materials and moderate duff layers. Responds slowly to rain.
           
        3. **Drought Code (DC) [Slider value: 7.0 - 900.0]**
           - **What it is:** A numerical rating of the average moisture content of deep, compact organic layers.
           - **Significance:** Reflects seasonal drought effects on forest fuels. High DC values (above **500**) mean deep-smoldering fires that are extremely hard to extinguish.
           
        4. **Initial Spread Index (ISI) [Slider value: 0.0 - 60.0]**
           - **What it is:** A numerical rating of the expected rate of fire spread.
           - **Significance:** Combines wind speed and FFMC. It directly estimates how fast a fire will spread immediately after ignition.
        """)
        
    with tab2:
        st.markdown(f"""
        ### Machine Learning Infrastructure
        
        - **Model Type:** Extreme Gradient Boosting (`XGBClassifier`)
        - **Algorithm Details:** An ensemble of decision trees trained to construct non-linear decision boundaries between weather extremes and fire incidents.
        - **Preprocessing:** All inputs are standardized via a `StandardScaler`. This scales inputs by subtracting their climate mean and dividing by the standard deviation. You can see how the current inputs deviate from the norm in the **Weather & Fuel Deviations** plot on the right.
        - **Dataset:** The model was trained on historical fire observations from the **Montesinho Natural Park** (Portugal), capturing Mediterranean climate conditions.
        
        #### Model Path Settings:
        *   Model Location: `[workspace]/models/xgboost_forest_fire_model1.pkl`
        *   Scaler Location: `[workspace]/models/scaler.pkl`
        """)
        
    with tab3:
        st.markdown("""
        ### Actionable Recommendations by Risk Level
        
        Depending on the current predicted risk level, forest management and emergency personnel should adhere to the following fire safety guidelines:
        
        - 🟢 **Low Risk (FDI 0% - 35%)**
          - **Status:** Ignition is difficult. Safe for standard outdoor activities.
          - **Actions:** Safe for controlled burning if planned. General fire safety checks.
          
        - 🟡 **Moderate Risk (FDI 35% - 70%)**
          - **Status:** Fire can ignite from campfires or sparks. Moderately fast spread in windy conditions.
          - **Actions:** Exercise caution with outdoor machinery and campfires. Ensure all fires are completely extinguished. Monitor local weather updates.
          
        - 🔴 **High Risk (FDI 70% - 100%)**
          - **Status:** Extreme danger! Ignition occurs very easily. Fire spreads explosively and is difficult to control.
          - **Actions:** **Bans on all outdoor burning and open campfires.** Restrict heavy machinery in dry forested areas. Implement fire patrol and prepare evacuation plans.
        """)
        
    # Footer Section
    st.markdown("---")
    st.markdown("<p style='text-align: center; color: #64748B; font-size: 0.9rem;'>Wildfire Risk Prediction Dashboard • Built with Streamlit, Scikit-Learn, and XGBoost • Deployable to Streamlit Community Cloud</p>", unsafe_allow_html=True)
