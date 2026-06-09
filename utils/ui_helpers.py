import plotly.graph_objects as go
import streamlit as st

def inject_custom_css():
    """
    Injects custom CSS to style the Streamlit app with premium dark glassmorphism design.
    """
    st.markdown("""
        <style>
            /* Import premium font */
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
            
            /* Apply font family */
            html, body, [class*="css"], .stMarkdown {
                font-family: 'Outfit', sans-serif;
            }
            
            /* Custom glassmorphism card style */
            .glass-card {
                background: rgba(30, 41, 59, 0.45);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 16px;
                padding: 24px;
                margin-bottom: 20px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
            }
            
            .glass-card-header {
                font-weight: 600;
                font-size: 1.2rem;
                margin-bottom: 12px;
                color: #38BDF8;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
                padding-bottom: 8px;
            }
            
            /* Pulse animation for High Risk badge */
            @keyframes pulse {
                0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
                70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
                100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
            }
            
            .pulse-red {
                animation: pulse 2s infinite;
            }
            
            /* Custom headers */
            .main-title {
                font-size: 2.6rem;
                font-weight: 700;
                background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 50%, #FFD255 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 5px;
            }
            
            .subtitle {
                font-size: 1.1rem;
                color: #94A3B8;
                margin-bottom: 30px;
            }
        </style>
    """, unsafe_allow_html=True)

def get_risk_badge(risk_level, confidence):
    """
    Generates a stylized HTML badge representing the predicted risk level.
    """
    conf_pct = confidence * 100
    
    if risk_level == "Low Risk":
        bg_gradient = "linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.25) 100%)"
        border_color = "rgba(16, 185, 129, 0.4)"
        text_color = "#34D399"
        glow_shadow = "0 4px 20px rgba(16, 185, 129, 0.3)"
        pulse_class = ""
        icon = "🟢"
    elif risk_level == "Moderate Risk":
        bg_gradient = "linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.25) 100%)"
        border_color = "rgba(245, 158, 11, 0.4)"
        text_color = "#FBBF24"
        glow_shadow = "0 4px 20px rgba(245, 158, 11, 0.3)"
        pulse_class = ""
        icon = "🟡"
    else:  # High Risk
        bg_gradient = "linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(220, 38, 38, 0.3) 100%)"
        border_color = "rgba(239, 68, 68, 0.5)"
        text_color = "#F87171"
        glow_shadow = "0 4px 25px rgba(239, 68, 68, 0.4)"
        pulse_class = "pulse-red"
        icon = "🔴"
        
    html = f"""
    <div class="glass-card {pulse_class}" style="text-align: center; border-color: {border_color}; box-shadow: {glow_shadow}; background: {bg_gradient};">
        <div style="font-size: 1.1rem; text-transform: uppercase; letter-spacing: 2px; color: #94A3B8; margin-bottom: 5px;">Current Risk Rating</div>
        <div style="font-size: 2.2rem; font-weight: 700; color: {text_color}; margin-bottom: 8px;">
            {icon} {risk_level.upper()}
        </div>
        <div style="font-size: 1.2rem; font-weight: 500; color: #E2E8F0;">
            Confidence Score: <span style="color: #F8FAFC; font-weight: 700;">{conf_pct:.1f}%</span>
        </div>
    </div>
    """
    return html

def draw_gauge(probabilities):
    """
    Calculates a continuous Fire Danger Score (0-100) based on model probabilities
    and returns a Plotly Gauge chart object.
    
    Score formulation:
    - 0% risk if Low Risk probability = 100%
    - 50% risk if Moderate Risk probability = 100%
    - 100% risk if High Risk probability = 100%
    """
    # Weighted calculation
    score = (probabilities['Moderate Risk'] * 50) + (probabilities['High Risk'] * 100)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Fire Danger Index (FDI)", 'font': {'size': 18, 'color': '#E2E8F0', 'weight': 'bold'}},
        number={'suffix': "%", 'font': {'size': 40, 'color': '#F8FAFC'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': "#0EA5E9", 'thickness': 0.25}, # Sky blue needle/indicator
            'bgcolor': "rgba(15, 23, 42, 0.6)",
            'borderwidth': 1,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 35], 'color': 'rgba(16, 185, 129, 0.2)'},    # Green
                {'range': [35, 70], 'color': 'rgba(245, 158, 11, 0.2)'},   # Orange
                {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.2)'}    # Red
            ],
            'threshold': {
                'line': {'color': "#FF6B6B", 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#F8FAFC", 'family': "Outfit, Inter, sans-serif"},
        height=260,
        margin=dict(l=30, r=30, t=50, b=20)
    )
    return fig

def draw_feature_deviations(scaled_values, feature_names):
    """
    Generates a horizontal bar chart displaying input parameter deviations from historical means.
    """
    labels = {
        'temp': 'Temperature (°C)',
        'RH': 'Relative Humidity (%)',
        'wind': 'Wind Speed (km/h)',
        'rain': 'Precipitation (mm)',
        'FFMC': 'Fine Fuel Moisture (FFMC)',
        'DMC': 'Duff Moisture (DMC)',
        'DC': 'Drought Code (DC)',
        'ISI': 'Initial Spread Index (ISI)'
    }
    
    y_labels = [labels.get(f, f) for f in feature_names]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=scaled_values,
        y=y_labels,
        orientation='h',
        marker=dict(
            color=scaled_values,
            colorscale=[
                [0.0, "rgba(56, 189, 248, 0.8)"],    # Strong blue for below average
                [0.5, "rgba(226, 232, 240, 0.4)"],   # Gray for average
                [1.0, "rgba(239, 68, 68, 0.8)"]      # Strong red for above average
            ],
            cmid=0,
            line=dict(width=1, color='rgba(255,255,255,0.1)')
        ),
        hovertemplate="Feature: %{y}<br>Deviation: %{x:+.2f} std dev<extra></extra>"
    ))
    
    fig.update_layout(
        title={'text': "Weather & Fuel Deviations (vs historical normals)", 'font': {'size': 15, 'color': '#E2E8F0'}},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            title=dict(
                text="Standard Deviations from Normal",
                font=dict(size=12, color="#94A3B8")
            ),
            gridcolor="rgba(148, 163, 184, 0.1)",
            zerolinecolor="rgba(148, 163, 184, 0.4)",
            tickfont=dict(color="#94A3B8")
        ),
        yaxis=dict(
            tickfont=dict(color="#E2E8F0"),
            autorange="reversed"  # Keeps the order matching inputs
        ),
        height=320,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig
