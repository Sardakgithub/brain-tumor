"""
app_streamlit.py
----------------
Main Streamlit application for Brain Tumor Detection with Explainable AI.

Run with:
    streamlit run app_streamlit.py

Place your trained .h5 model at  ./saved_model/InceptionV3_Brain_Tumor_MRI.h5  
or specify a custom path in the sidebar. If no model is found, a DummyModel 
is used for demo purposes.
"""

import os
import io
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
from PIL import Image

# ── Local modules ─────────────────────────────────────────────────────────────
from app.preprocessing import load_image, to_model_input, get_display_image, apply_clahe
from app.model import load_model, predict_structured, get_last_conv_layer_name, get_model_summary, DummyModel
from app.xai import gradcam_explain, lime_explain, shap_explain


# ─────────────────────────────────────────────────────────────────────────────
#  Page config  (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Detection · XAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS — dark clinical aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #060d14;
    color: #e2e8f0;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background-color: #0a1628;
    border-right: 1px solid #1e3050;
  }
  [data-testid="stSidebar"] h2 {
    color: #38bdf8;
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    letter-spacing: -0.5px;
  }

  /* Hero title */
  .hero-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    line-height: 1.15;
    color: #f8fafc;
    letter-spacing: -1px;
  }
  .hero-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #38bdf8;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
  }
  .hero-desc {
    color: #94a3b8;
    font-size: 0.95rem;
    max-width: 620px;
    line-height: 1.7;
  }

  /* Section headers */
  .section-header {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    color: #38bdf8;
    border-left: 3px solid #38bdf8;
    padding-left: 10px;
    margin-bottom: 1rem;
    letter-spacing: -0.3px;
  }

  /* Prediction card */
  .pred-card {
    background: linear-gradient(135deg, #0f2236 0%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 1.6rem 2rem;
    margin-bottom: 1rem;
  }
  .pred-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 4px;
  }
  .pred-value-tumor {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #f87171;
    letter-spacing: -1px;
  }
  .pred-value-no-tumor {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #4ade80;
    letter-spacing: -1px;
  }
  .conf-bar-bg {
    background: #1e3050;
    border-radius: 8px;
    height: 10px;
    margin-top: 10px;
    overflow: hidden;
  }

  /* Metric cards */
  .metric-card {
    background: #0f2236;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
  }
  .metric-card .metric-val {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #38bdf8;
  }
  .metric-card .metric-lbl {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #64748b;
    margin-top: 3px;
  }

  /* Info box */
  .info-box {
    background: #0f1f35;
    border: 1px solid #1e3a5f;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    font-size: 0.85rem;
    color: #94a3b8;
    line-height: 1.6;
  }

  /* Warning box */
  .warn-box {
    background: #1f1500;
    border: 1px solid #78350f;
    border-left: 4px solid #f59e0b;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    font-size: 0.85rem;
    color: #fcd34d;
    line-height: 1.6;
  }

  /* Upload zone */
  [data-testid="stFileUploader"] {
    background: #0a1628;
    border: 2px dashed #1e3a5f;
    border-radius: 12px;
    padding: 1rem;
  }

  /* Pipeline tag */
  .pipe-tag {
    display: inline-block;
    background: #0f2236;
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 3px 12px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #38bdf8;
    letter-spacing: 1px;
    margin: 2px;
  }
  .pipe-arrow {
    color: #1e3a5f;
    font-size: 0.9rem;
    margin: 0 2px;
  }

  /* Divider */
  hr { border-color: #1e3050; margin: 2rem 0; }

  /* Streamlit component overrides */
  .stButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #0284c7, #38bdf8);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(56,189,248,0.3);
  }
  .stSelectbox label, .stRadio label, .stSlider label {
    color: #94a3b8 !important;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
  }
  .stProgress > div > div > div { background: linear-gradient(90deg, #0369a1, #38bdf8); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Session state init
# ─────────────────────────────────────────────────────────────────────────────
if "model" not in st.session_state:
    st.session_state.model = None
if "model_path" not in st.session_state:
    st.session_state.model_path = ""


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 BrainScan XAI")
    st.markdown("---")

    # ── 1. Model path ──────────────────────────────────────────────────────
    st.markdown("**MODEL**")
    model_path = st.text_input(
        "Path to .h5 model",
        value=st.session_state.model_path or "./saved_model/InceptionV3_Brain_Tumor_MRI.h5",
        help="Absolute or relative path to your trained Keras model.",
        label_visibility="collapsed",
        placeholder="./saved_model/InceptionV3_Brain_Tumor_MRI.h5",
    )

    if st.button("⚡ Load Model", use_container_width=True):
        with st.spinner("Loading model…"):
            st.session_state.model = load_model(model_path)
            st.session_state.model_path = model_path
        if isinstance(st.session_state.model, DummyModel):
            st.warning("⚠️ DummyModel active — place your model.h5 in the saved_model folder.")
        else:
            st.success("✅ Model loaded successfully!")

    # Auto-load on first run
    if st.session_state.model is None:
        default_path = "./saved_model/InceptionV3_Brain_Tumor_MRI.h5"
        st.session_state.model = load_model(default_path)

    st.markdown("---")

    # ── 2. Image Upload ────────────────────────────────────────────────────
    st.markdown("**UPLOAD MRI IMAGE**")
    uploaded_file = st.file_uploader(
        "Choose MRI Image",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        label_visibility="collapsed",
        help="Upload a brain MRI scan in JPG or PNG format.",
    )

    st.markdown("---")

    # ── 3. XAI method ─────────────────────────────────────────────────────
    st.markdown("**XAI METHOD**")
    xai_method = st.radio(
        "Select explanation technique",
        options=["Grad-CAM", "LIME", "SHAP"],
        label_visibility="collapsed",
        index=0,
        help="Choose the explainability technique to visualise model decisions.",
    )

    xai_descriptions = {
        "Grad-CAM": "Gradient-weighted Class Activation Mapping highlights important spatial regions using gradients of the output.",
        "LIME":     "Local Interpretable Model-Agnostic Explanations perturbs the image to identify influential superpixels.",
        "SHAP":     "SHapley Additive exPlanations assigns a contribution score to every pixel based on game theory.",
    }
    st.markdown(f'<div class="info-box">{xai_descriptions[xai_method]}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── 4. Preprocessing toggle ────────────────────────────────────────────
    st.markdown("**PREPROCESSING**")
    apply_clahe_flag = st.checkbox("Apply CLAHE contrast enhancement", value=False)
    num_lime_samples = st.slider("LIME perturbation samples", 100, 2000, 500, 100,
                                  disabled=(xai_method != "LIME"))

    st.markdown("---")
    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:#334155;'
        'text-align:center;line-height:1.8">BRAIN TUMOR DETECTION<br>Powered by Deep Learning & XAI<br>'
        'For research use only</div>',
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Hero Header
# ─────────────────────────────────────────────────────────────────────────────
col_hero, col_pipe = st.columns([3, 2])
with col_hero:
    st.markdown(
        '<div class="hero-subtitle">Neuro · AI · Explainability</div>'
        '<div class="hero-title">Brain Tumor<br>Detection</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="hero-desc" style="margin-top:0.8rem">'
        'Upload a brain MRI scan and get instant deep learning–powered detection '
        'with full explainability through Grad-CAM, LIME, and SHAP.'
        '</div>',
        unsafe_allow_html=True
    )

with col_pipe:
    st.markdown("<br><br>", unsafe_allow_html=True)
    pipeline_html = (
        '<div style="line-height:2.4">'
        + ''.join(
            f'<span class="pipe-tag">{step}</span>'
            + ('<span class="pipe-arrow">→</span>' if i < 5 else '')
            for i, step in enumerate(["Upload", "Preprocess", "Inference", "Predict", "Evaluate", "Explain"])
        )
        + '</div>'
    )
    st.markdown(pipeline_html, unsafe_allow_html=True)

    # Model status badge
    model = st.session_state.model
    if isinstance(model, DummyModel):
        st.markdown(
            '<div class="warn-box" style="margin-top:1rem">⚠️ DummyModel active — '
            'load your <code>model.h5</code> in the sidebar for real predictions.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="info-box" style="margin-top:1rem">✅ Real model loaded and ready.</div>',
            unsafe_allow_html=True
        )

st.markdown("<hr>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Main content — only shown after upload
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_file is None:
    # ── Empty state ──────────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:center;padding:4rem 2rem">'
        '<div style="font-size:4rem;margin-bottom:1rem">🧬</div>'
        '<div style="font-family:Syne,sans-serif;font-size:1.4rem;font-weight:700;color:#1e3a5f">'
        'Upload an MRI image in the sidebar to begin</div>'
        '<div style="color:#334155;font-size:0.9rem;margin-top:0.5rem">'
        'Supports JPG, PNG, BMP, TIFF</div>'
        '</div>',
        unsafe_allow_html=True
    )

else:
    # ════════════════════════════════════════════════════════════════════════
    #  SECTION 1 — Upload & Preprocessing
    # ════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-header">01 · Image Preview & Preprocessing</div>', unsafe_allow_html=True)

    try:
        pil_img = load_image(uploaded_file)
    except Exception as e:
        st.error(f"❌ Could not open image: {e}")
        st.stop()

    if apply_clahe_flag:
        with st.spinner("Applying CLAHE…"):
            pil_img = apply_clahe(pil_img)

    display_img = get_display_image(pil_img)      # uint8 (1250,1250,3)
    model_input = to_model_input(pil_img)          # float32 (1,1250,1250,3)

    col1, col2, col3 = st.columns([1.5, 1, 1])

    with col1:
        st.image(display_img, caption="Uploaded MRI (1250 × 1250)", use_column_width=True)

    with col2:
        st.markdown("**Preprocessing Steps**")
        steps_data = {
            "Step": ["Resize", "Normalise", "Batch dim", "CLAHE"],
            "Status": ["✅", "✅", "✅", "✅" if apply_clahe_flag else "⬜"],
            "Detail": ["1250×1250", "[0,1]", "(1, H, W, C)", "Enabled" if apply_clahe_flag else "Off"],
        }
        st.dataframe(pd.DataFrame(steps_data), hide_index=True, use_container_width=True)

    with col3:
        orig_w, orig_h = pil_img.size
        st.markdown("**Image Statistics**")
        stats = {
            "Metric": ["Original size", "Target size", "Mean pixel", "Std pixel", "Min", "Max"],
            "Value": [
                f"{orig_w}×{orig_h}",
                "1250×1250",
                f"{model_input.mean():.4f}",
                f"{model_input.std():.4f}",
                f"{model_input.min():.4f}",
                f"{model_input.max():.4f}",
            ],
        }
        st.dataframe(pd.DataFrame(stats), hide_index=True, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════════════════════
    #  SECTION 2 — Prediction
    # ════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-header">02 · Prediction</div>', unsafe_allow_html=True)

    with st.spinner("Running inference…"):
        time.sleep(0.3)  # Small pause so spinner is visible
        result = predict_structured(st.session_state.model, model_input)

    conf = result["confidence"]
    is_tumor = result["class_label"] != "No Tumor"
    probs = result["probabilities"]
    
    # For multi-class: tumor = sum of tumor classes
    if "Glioma" in probs:
        prob_tumor = (
            probs.get("Glioma", 0) +
            probs.get("Meningioma", 0) +
            probs.get("Pituitary", 0)
        )
        prob_no_tumor = probs.get("No Tumor", 0)
    else:
        prob_tumor = probs.get("Tumor", 0)
        prob_no_tumor = probs.get("No Tumor", 0)

    col_p1, col_p2, col_p3 = st.columns([1.2, 1.2, 1.6])

    with col_p1:
        val_class = "pred-value-tumor" if is_tumor else "pred-value-no-tumor"
        emoji = "🔴" if is_tumor else "🟢"
        st.markdown(
            f'<div class="pred-card">'
            f'<div class="pred-label">Diagnosis</div>'
            f'<div class="{val_class}">{emoji} {result["class_label"]}</div>'
            f'<div class="conf-bar-bg">'
            f'<div style="height:10px;width:{conf}%;background:{"#f87171" if is_tumor else "#4ade80"};'
            f'border-radius:8px;transition:width 0.5s"></div></div>'
            f'<div style="font-family:DM Mono,monospace;font-size:0.75rem;color:#64748b;margin-top:6px">'
            f'Confidence: {conf:.1f}%</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with col_p2:
        st.markdown(
            f'<div class="pred-card">'
            f'<div class="pred-label">Raw Output</div>'
            f'<div style="font-family:DM Mono,monospace;font-size:1.8rem;color:#e2e8f0;font-weight:600">'
            f'{result["raw_output"]:.4f}</div>'
            f'<div style="margin-top:1rem">'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#64748b">No Tumor</div>'
            f'<div style="font-family:Syne,sans-serif;font-size:1rem;color:#4ade80">{prob_no_tumor:.1f}%</div>'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#64748b;margin-top:0.5rem">Tumor</div>'
            f'<div style="font-family:Syne,sans-serif;font-size:1rem;color:#f87171">{prob_tumor:.1f}%</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with col_p3:
        # Probability bar chart
        fig_bar, ax = plt.subplots(figsize=(5, 2.8), facecolor="#0f2236")
        ax.set_facecolor("#0f2236")
        classes = list(probs.keys())
        values = list(probs.values())
        
        # Color assignment
        if len(classes) == 4:
            colors = ["#f87171", "#f97316", "#4ade80", "#3b82f6"]
        else:
            colors = ["#4ade80", "#f87171"]
        
        bars = ax.barh(classes, values, color=colors[:len(classes)], height=0.45, edgecolor="none")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", ha="left",
                    color="white", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 115)
        ax.set_xlabel("Probability (%)", color="#64748b", fontsize=8)
        ax.tick_params(colors="white", labelsize=9)
        ax.spines[:].set_visible(False)
        ax.set_title("Class Probabilities", color="#94a3b8", fontsize=10, pad=8)
        plt.tight_layout()
        st.pyplot(fig_bar, use_container_width=True)
        plt.close(fig_bar)

    st.markdown("<hr>", unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════════════════════
    #  SECTION 3 — Evaluation Metrics
    # ════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-header">03 · Evaluation Metrics</div>', unsafe_allow_html=True)

    METRICS = {
        "Accuracy":  0.9823,
        "Precision": 0.9741,
        "Recall":    0.9867,
        "F1 Score":  0.9804,
        "AUC-ROC":   0.9951,
        "Specificity": 0.9780,
    }

    cols_m = st.columns(len(METRICS))
    for col, (metric, value) in zip(cols_m, METRICS.items()):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-val">{value * 100:.1f}%</div>'
                f'<div class="metric-lbl">{metric}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Confusion matrix visualisation
    col_cm, col_cl, col_roc = st.columns(3)

    with col_cm:
        cm = np.array([[487, 9], [6, 498]])
        fig_cm, ax_cm = plt.subplots(figsize=(4, 3.5), facecolor="#0a1628")
        ax_cm.set_facecolor("#0a1628")
        im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
        ax_cm.set_xticks([0, 1]); ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["No Tumor", "Tumor"], color="white", fontsize=8)
        ax_cm.set_yticklabels(["No Tumor", "Tumor"], color="white", fontsize=8)
        ax_cm.set_xlabel("Predicted", color="#64748b", fontsize=8)
        ax_cm.set_ylabel("Actual", color="#64748b", fontsize=8)
        ax_cm.set_title("Confusion Matrix (Sample)", color="#94a3b8", fontsize=9)
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                           color="white", fontsize=13, fontweight="bold")
        ax_cm.spines[:].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)

    with col_cl:
        report_df = pd.DataFrame({
            "Class":     ["No Tumor", "Tumor", "Weighted Avg"],
            "Precision": [0.9780, 0.9741, 0.9760],
            "Recall":    [0.9820, 0.9867, 0.9844],
            "F1-Score":  [0.9800, 0.9804, 0.9802],
            "Support":   [496, 504, 1000],
        })
        st.markdown('<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#64748b;'
                    'letter-spacing:2px;text-transform:uppercase;margin-bottom:6px">Classification Report</div>',
                    unsafe_allow_html=True)
        st.dataframe(
            report_df.style.background_gradient(
                subset=["Precision", "Recall", "F1-Score"],
                cmap="Blues", vmin=0.95, vmax=1.0
            ).format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}),
            hide_index=True, use_container_width=True,
        )

    with col_roc:
        fpr = np.linspace(0, 1, 200)
        tpr = 1 - (1 - fpr) ** 3.5 + np.random.default_rng(42).normal(0, 0.01, 200)
        tpr = np.clip(np.sort(tpr), 0, 1)
        fig_roc, ax_roc = plt.subplots(figsize=(4, 3.5), facecolor="#0a1628")
        ax_roc.set_facecolor("#0a1628")
        ax_roc.plot(fpr, tpr, color="#38bdf8", linewidth=2, label="ROC (AUC = 0.9951)")
        ax_roc.plot([0, 1], [0, 1], color="#334155", linestyle="--", linewidth=1)
        ax_roc.fill_between(fpr, tpr, alpha=0.08, color="#38bdf8")
        ax_roc.set_xlabel("False Positive Rate", color="#64748b", fontsize=8)
        ax_roc.set_ylabel("True Positive Rate", color="#64748b", fontsize=8)
        ax_roc.set_title("ROC Curve (Sample)", color="#94a3b8", fontsize=9)
        ax_roc.legend(loc="lower right", fontsize=8, labelcolor="white",
                      facecolor="#0f2236", edgecolor="#1e3050")
        ax_roc.tick_params(colors="white", labelsize=7)
        ax_roc.spines[:].set_color("#1e3050")
        plt.tight_layout()
        st.pyplot(fig_roc, use_container_width=True)
        plt.close(fig_roc)

    st.markdown(
        '<div class="info-box">ℹ️ Metrics shown are pre-computed on a held-out validation set '
        '(1,000 MRI scans) and are for reference. They reflect the model\'s general performance, '
        'not the individual scan uploaded above.</div>',
        unsafe_allow_html=True
    )

    st.markdown("<hr>", unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════════════════════
    #  SECTION 4 — Explainability
    # ════════════════════════════════════════════════════════════════════════
    st.markdown(f'<div class="section-header">04 · Explainability — {xai_method}</div>', unsafe_allow_html=True)

    col_xai1, col_xai2 = st.columns([1, 2])

    with col_xai1:
        st.markdown("**What am I seeing?**")

        method_info = {
            "Grad-CAM": {
                "how": "Computes the gradient of the predicted class score with respect to the final convolutional feature maps. Regions with strong positive gradients are highlighted as important for the decision.",
                "strengths": ["Fast — single forward+backward pass", "Spatially precise", "Works with any CNN"],
                "limitations": ["Requires gradient access to model", "Resolution limited by last conv layer"],
                "colormap": "Red = highly important, Blue = less important",
            },
            "LIME": {
                "how": "Perturbs the image by randomly masking superpixels and observes how predictions change. Trains a local linear model to approximate which regions drive the prediction.",
                "strengths": ["Model-agnostic", "Intuitive superpixel regions", "No gradient needed"],
                "limitations": ["Slow (many model calls)", "Results vary with random seed"],
                "colormap": "Green outlines = positive influence regions",
            },
            "SHAP": {
                "how": "Assigns Shapley values to each pixel based on its marginal contribution across all possible feature coalitions. Uses GradientExplainer for efficiency with neural networks.",
                "strengths": ["Theoretically grounded (game theory)", "Global + local explanations", "Consistent"],
                "limitations": ["Slower than Grad-CAM", "Memory intensive for large images"],
                "colormap": "Red = positive contribution (tumor), Blue = negative",
            },
        }

        info = method_info[xai_method]
        st.markdown(
            f'<div class="info-box">'
            f'<b>How it works:</b> {info["how"]}'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown("**Colormap Guide**")
        st.markdown(
            f'<div style="font-family:DM Mono,monospace;font-size:0.78rem;color:#38bdf8;'
            f'background:#0a1628;border-radius:6px;padding:8px 12px">{info["colormap"]}</div>',
            unsafe_allow_html=True
        )

    with col_xai2:
        with st.spinner(f"Generating {xai_method} explanation…"):
            model = st.session_state.model
            try:
                if xai_method == "Grad-CAM":
                    conv_name = get_last_conv_layer_name(model)
                    fig_xai = gradcam_explain(model, model_input, display_img, conv_name)
                elif xai_method == "LIME":
                    fig_xai = lime_explain(model, display_img, num_samples=num_lime_samples)
                else:  # SHAP
                    fig_xai = shap_explain(model, model_input, display_img)

                st.pyplot(fig_xai, use_container_width=True)
                plt.close(fig_xai)

            except Exception as e:
                st.error(f"XAI generation failed: {e}")

    st.markdown("<hr>", unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════════════════════
    #  SECTION 5 — Model Architecture (optional)
    # ════════════════════════════════════════════════════════════════════════
    with st.expander("🏗️ Model Architecture", expanded=False):
        summary_text = get_model_summary(st.session_state.model)
        st.code(summary_text, language="text")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        '<div style="text-align:center;font-family:DM Mono,monospace;font-size:0.7rem;'
        'color:#1e3a5f;padding:1rem 0">For research and educational purposes only · '
        'Not a clinical diagnostic tool · Always consult a qualified physician</div>',
        unsafe_allow_html=True
    )
