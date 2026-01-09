import streamlit as st
import numpy as np
import pandas as pd
import cv2
import json
import os
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
import plotly.graph_objects as go

# ==========================================
# 1. LOAD CONFIGURATION
# ==========================================
RESULTS_PATH = "results/classical_ml_results.json"
DEFAULT_THRESHOLD = 0.0
DEFAULT_DIRECTION = "greater"

if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH, "r") as f:
        config = json.load(f)
        WEIGHTS = config.get('weights', {})
        DEFAULT_THRESHOLD = config.get('threshold', 0.0)
        DEFAULT_DIRECTION = config.get('direction', 'greater')
else:
    # Defaults
    WEIGHTS = {
        'Mean_R': 0.50, 'StdDev_R': 2.00, 'Mean_G': 0.50, 'StdDev_G': 2.00,
        'Mean_B': 0.50, 'StdDev_B': 2.00, 'Mean_L': 0.00, 'StdDev_L': 0.00,
        'Entropy': -1.50, 'Edge_Density': -3.00, 'Uniformity_StdDev': 2.50
    }

# ==========================================
# 2. UI SETUP & SIDEBAR
# ==========================================
st.set_page_config(page_title="Logo Detector", layout="wide")

st.sidebar.header("⚙️ Calibration")
st.sidebar.info("Adjust slider if result is incorrect.")

# MANUAL SLIDER
custom_threshold = st.sidebar.slider(
    "Decision Threshold", 
    min_value=-20.0, 
    max_value=20.0, 
    value=float(DEFAULT_THRESHOLD),
    step=0.1
)

st.sidebar.write(f"**Threshold:** {custom_threshold:.4f}")

# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================
def extract_features(image):
    img_cv = np.array(image.convert('RGB')) 
    r, g, b = cv2.split(img_cv)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)

    features = {
        'Mean_R': np.mean(r)/255.0, 'StdDev_R': np.std(r)/255.0,
        'Mean_G': np.mean(g)/255.0, 'StdDev_G': np.std(g)/255.0,
        'Mean_B': np.mean(b)/255.0, 'StdDev_B': np.std(b)/255.0,
    }

    hls = cv2.cvtColor(img_cv, cv2.COLOR_RGB2HLS)
    l_c = hls[:, :, 1]
    features['Mean_L'] = np.mean(l_c)/255.0
    features['StdDev_L'] = np.std(l_c)/255.0

    features['Entropy'] = shannon_entropy(gray)
    edges = cv2.Canny(gray, 100, 200)
    features['Edge_Density'] = np.sum(edges > 0) / edges.size
    
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    features['Uniformity_StdDev'] = graycoprops(glcm, 'homogeneity')[0, 0]

    return features

def calculate_score(features):
    score = 0
    for key, weight in WEIGHTS.items():
        if key in features:
            score += features[key] * weight
    return score

# ==========================================
# 4. MAIN APP LOGIC
# ==========================================
st.title("🛡️ Fake Logo Detection System")
st.write("Upload a logo to check authenticity.")

col1, col2 = st.columns([1, 1])

uploaded_file = st.file_uploader(label="Upload Logo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    feats = extract_features(image)
    final_score = calculate_score(feats)
    
    # DECISION LOGIC
    if DEFAULT_DIRECTION == "greater":
        is_fake = final_score > custom_threshold
    else:
        is_fake = final_score < custom_threshold
    
    result_text = "FAKE" if is_fake else "REAL"
    color = "red" if is_fake else "green"
    
    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 20px; background-color: {color}; color: white; border-radius: 10px; margin-top: 20px;">
            <h1 style="margin:0; font-size: 50px;">{result_text}</h1>
            <h3 style="margin:0;">Score: {final_score:.4f}</h3>
        </div>
        """, unsafe_allow_html=True)

        st.info(f"Score: **{final_score:.2f}** vs Threshold: **{custom_threshold:.2f}**")

        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = final_score,
            title = {'text': "Authenticity Meter"},
            delta = {'reference': custom_threshold, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
            gauge = {
                'axis': {'range': [final_score - 5, final_score + 5]},
                'bar': {'color': "darkblue"},
                'threshold': {'line': {'color': "orange", 'width': 4}, 'thickness': 0.75, 'value': custom_threshold}
            }
        ))
        st.plotly_chart(fig, use_container_width=True)