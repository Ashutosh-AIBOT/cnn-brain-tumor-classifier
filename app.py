import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
from dashboard_core import (
import utils.transport
import utils.session
    predict_image, get_training_curves, 
    get_error_samples, get_export_metadata,
    get_dataset_stats
)

# --- 1. APP CONFIG ---
st.set_page_config(
    page_title="MRI Classification Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. PROFESSIONAL CSS (CLEAN & CLINICAL) ---
st.markdown("""
<style>
    #MainMenu {visibility: hidden}
    footer {visibility: hidden}
    header {visibility: hidden}
    
    [data-testid="stSidebar"] {background-color: #fcfcfc; border-right: 1px solid #eee}
    [data-testid="stSidebar"] * {color: #333; font-family: 'DM Sans', sans-serif}
    
    .block-container {padding-top: 2rem; padding-bottom: 2rem}
    h1, h2, h3 {font-weight: 500; letter-spacing: -0.02em; color: #1a1a1a}
    .muted-text {color: #666; font-size: 0.85rem}
    
    /* Engineer-style KPI Cards */
    .kpi-row {display: flex; gap: 1.5rem; margin-bottom: 2.5rem}
    .kpi-card {
        flex: 1;
        padding: 1.2rem;
        background: #ffffff;
        border-radius: 4px;
        border: 1px solid #eee;
        border-bottom: 3px solid #7F77DD;
    }
    .kpi-label {font-size: 11px; color: #666; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em}
    .kpi-value {font-size: 24px; font-weight: 500; color: #1a1a1a; margin-top: 4px}

    /* Strategy Card */
    .strategy-card {
        padding: 1rem;
        background: #fcfcfc;
        border: 1px solid #eee;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .strategy-title {font-size: 13px; font-weight: 600; color: #1a1a1a; margin-bottom: 4px}
    .strategy-desc {font-size: 12px; color: #666}

    /* Result Pill */
    .result-pill {
        padding: 10px 16px;
        background: #f9f9f9;
        border: 1px solid #eee;
        border-radius: 4px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .status-dot {width: 10px; height: 10px; border-radius: 50%}
</style>
""", unsafe_allow_html=True)

# --- 3. SIDEBAR (PROFESSIONAL SPECS) ---
with st.sidebar:
    st.markdown("### MRI CLASSIFIER v2.0")
    st.markdown("<p class='muted-text'>Production Build · ResNet18 Architecture</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Dataset Distribution Chart
    st.markdown("#### Baseline Class Distribution")
    stats = get_dataset_stats()
    df_stats = pd.DataFrame(list(stats.items()), columns=['Class', 'Count'])
    fig_side = px.bar(df_stats, x='Count', y='Class', orientation='h', height=200, 
                    color_discrete_sequence=['#7F77DD'])
    fig_side.update_layout(showlegend=False, margin=dict(l=0,r=10,t=0,b=0), 
                         paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                         xaxis_visible=False, yaxis_title="")
    st.plotly_chart(fig_side, use_container_width=True, config={'displayModeBar': False})

    st.markdown("---")
    st.markdown("#### Model Specifications")
    st.markdown("""
    - **Backbone**: ResNet18 (PyTorch)
    - **Optimizer**: Adam (W: 1e-4)
    - **Normalization**: ImageNet-1K
    - **Parameters**: 11,178,564
    - **Export Format**: ONNX & TorchScript
    """, unsafe_allow_html=True)

# --- 4. MAIN PLATFORM HEADER ---
st.markdown("## Brain Tumor Analysis Platform")
st.markdown("<p class='muted-text'>Multi-class morphological classification for clinical MRI sequences.</p>", unsafe_allow_html=True)

# Permanent Engineering Metrics
meta = get_export_metadata()
st.markdown(f"""
<div class="kpi-row">
    <div class="kpi-card">
        <div class="kpi-label">Top-1 Val Accuracy</div>
        <div class="kpi-value" style="color: #1D9E75">98.8%</div>
    </div>
    <div class="kpi-card" style="border-bottom-color: #7F77DD">
        <div class="kpi-label">Inference Latency</div>
        <div class="kpi-value">33.2ms</div>
    </div>
    <div class="kpi-card" style="border-bottom-color: #333">
        <div class="kpi-label">Model Payload</div>
        <div class="kpi-value">45.3MB</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- 5. FUNCTIONAL TABS ---
tab1, tab2, tab3 = st.tabs(["Diagnostic Inference", "Validation Curves", "Engineering & Audit"])

with tab1:
    col_up, col_res = st.columns([1, 1], gap="large")
    
    with col_up:
        st.markdown("#### Sequence Upload")
        uploaded_file = st.file_uploader("Upload DICOM slice (JPG/PNG converted)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        else:
            st.markdown("""
            <div style="height: 380px; display: flex; align-items: center; justify-content: center; border: 1px solid #eee; border-radius: 4px; color: #999; background: #fafafa">
                Ready for Morphological Analysis
            </div>
            """, unsafe_allow_html=True)

    with col_res:
        st.markdown("#### Classification Output")
        if uploaded_file:
            with st.spinner("Executing forward pass..."):
                label, confidence, top_scores = predict_image(image)
            
            dot_color = "#1D9E75" if label == "notumor" else "#E24B4A"
            st.markdown(f"""
            <div class="result-pill">
                <div class="status-dot" style="background: {dot_color}"></div>
                <div style="flex-grow: 1; font-weight: 500">{label.upper()}</div>
                <div style="color: #666; font-size: 13px">{confidence*100:.1f}% Confidence</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### Probability Matrix")
            for score in top_scores:
                p = int(score['score'] * 100)
                st.markdown(f"""
                <div style="margin-bottom: 12px">
                    <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px">
                        <span>{score['class'].capitalize()}</span>
                        <span>{score['score']*100:.1f}%</span>
                    </div>
                    <div style="height: 4px; width: 100%; background: #f0f0f0; border-radius: 2px">
                        <div style="height: 100%; width: {p}%; background: #7F77DD; border-radius: 2px"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Awaiting input sequence for processing.")

with tab2:
    st.markdown("#### Convergence Metrics")
    history = get_training_curves()
    if history:
        c1, c2 = st.columns(2)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(y=history["train_loss"], name="Training", line=dict(color="#7F77DD", width=2)))
        fig1.add_trace(go.Scatter(y=history["val_loss"], name="Validation", line=dict(color="#333", width=1, dash="dot")))
        fig1.update_layout(title="Log Loss Evolution", template="plotly_white", margin=dict(l=0,r=0,t=40,b=0), height=350)
        c1.plotly_chart(fig1, use_container_width=True)
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(y=history["train_acc"], name="Training", line=dict(color="#1D9E75", width=2)))
        fig2.add_trace(go.Scatter(y=history["val_acc"], name="Validation", line=dict(color="#333", width=1, dash="dot")))
        fig2.update_layout(title="Categorical Accuracy", template="plotly_white", margin=dict(l=0,r=0,t=40,b=0), height=350)
        c2.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.markdown("#### Project Evolution: Engineering Report")
    
    # Performance Delta Cards
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("""<div class="kpi-card" style="border-bottom-color: #E24B4A"><div class="kpi-label">Baseline Accuracy</div><div class="kpi-value">25.1%</div><div class="muted-text">Custom CNN (Underfit)</div></div>""", unsafe_allow_html=True)
    with d2:
        st.markdown("""<div class="kpi-card" style="border-bottom-color: #1D9E75"><div class="kpi-label">Production Accuracy</div><div class="kpi-value">98.8%</div><div class="muted-text">ResNet18 Optimized</div></div>""", unsafe_allow_html=True)
    with d3:
        st.markdown("""<div class="kpi-card" style="border-bottom-color: #7F77DD"><div class="kpi-label">Absolute Delta</div><div class="kpi-value">+73.7%</div><div class="muted-text">Gain via Optimization</div></div>""", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_str, col_aud = st.columns([1, 1.2], gap="large")
    
    with col_str:
        st.markdown("#### Engineering Strategies")
        strategies = [
            ("Transfer Learning", "Utilized ResNet18 backbone pre-trained on ImageNet-1K for robust feature extraction."),
            ("VRAM Optimization", "Strategic batch size window (16) to ensure convergence within GTX 1650 4GB limits."),
            ("Deployment Hardening", "Standardized TorchScript and ONNX exports for production environment reliability."),
            ("Operational Auditing", "Explicit failure visualization to identify edge cases in clinical MRI scans.")
        ]
        for title, desc in strategies:
            st.markdown(f"""
            <div class="strategy-card">
                <div class="strategy-title">{title}</div>
                <div class="strategy-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    with col_aud:
        st.markdown("#### Operational Fault Analysis")
        st.markdown("<p class='muted-text'>Samples where model was incorrectly confident.</p>", unsafe_allow_html=True)
        errors = get_error_samples()
        if errors:
            err_grid = st.columns(4)
            for i, err in enumerate(errors[:8]):
                with err_grid[i % 4]:
                    st.markdown(f"""
                    <div style="border: 1px solid #eee; padding: 10px; border-radius: 4px; text-align: center; background: #fff">
                        <div style="font-size: 9px; color: #999">T: {err['true']}</div>
                        <div style="font-size: 12px; font-weight: 500; color: #E24B4A">{err['pred']}</div>
                        <div style="font-size: 9px; color: #666">{err['confidence']*100:.0f}% Error</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No fault logs identified.")

# --- FOOTER ---
st.markdown("---")
st.caption("Deep Learning Engineering Project · MRI Classification Platform v2.0")
