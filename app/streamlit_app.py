import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import config
from src.predict import _model_img_size, load_model, predict
from src.utils import emoji_for, pretty

st.set_page_config(page_title="Fruit Recognition", page_icon="🍎", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
footer {visibility: hidden;}
#MainMenu {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent !important;}

/* ---- Dark Frosted Translucence Canvas + Ambient Chromatic Orbs ---- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(620px circle at 6% 10%, rgba(192, 38, 211, 0.30), transparent 62%),
    radial-gradient(560px circle at 92% 48%, rgba(6, 182, 212, 0.24), transparent 60%),
    radial-gradient(520px circle at 46% 96%, rgba(245, 158, 11, 0.18), transparent 58%),
    linear-gradient(160deg, #07080f 0%, #0a0c16 55%, #07080e 100%) !important;
  color: #eef2ff;
}

.block-container {
  max-width: 1240px;
  padding-top: 1.4rem;
  padding-bottom: 3rem;
}

/* ---- Frosted Sidebar ---- */
[data-testid="stSidebar"] {
  background: rgba(12, 15, 27, 0.72) !important;
  backdrop-filter: blur(20px) saturate(140%);
  -webkit-backdrop-filter: blur(20px) saturate(140%);
  border-right: 1px solid rgba(255, 255, 255, 0.10);
}
[data-testid="stSidebar"] .stMarkdown h3 {
  font-size: 0.78rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #94a3b8;
  font-family: 'JetBrains Mono', monospace;
  margin-top: 1rem;
}

/* ---- Top Glass Bar (Frosted Translucence reference) ---- */
.glass-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.8rem;
  padding: 0.65rem 1rem;
  margin-bottom: 1.35rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.04);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.12);
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.12);
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  flex-wrap: wrap;
}
.topbar-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  padding: 0.34rem 0.85rem;
  border-radius: 999px;
  background: linear-gradient(145deg, rgba(168, 85, 247, 0.42), rgba(109, 40, 217, 0.35));
  border: 1px solid rgba(216, 180, 254, 0.28);
  color: #f3e8ff;
  box-shadow: inset 0 1px 2px rgba(255, 255, 255, 0.28);
}
.topbar-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: rgba(226, 232, 240, 0.68);
}
.topbar-right {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.spec-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.3rem 0.75rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #67e8f9;
}

/* ---- Editorial Hero ---- */
.hero-wrap {
  padding: 0.4rem 0.2rem 1.2rem 0.2rem;
}
.micro-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.32rem 0.85rem;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: #c4b5fd;
  background: rgba(124, 92, 255, 0.16);
  border: 1px solid rgba(167, 139, 250, 0.28);
  margin-bottom: 0.75rem;
}
.hero-title {
  margin: 0;
  font-size: clamp(2.1rem, 4vw, 3.1rem);
  line-height: 1.06;
  letter-spacing: -0.03em;
}
.hero-title .light {
  font-weight: 300;
  color: #f8fafc;
}
.hero-title .accent {
  font-weight: 800;
  background: linear-gradient(95deg, #f8fafc 0%, #c084fc 48%, #38bdf8 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-desc {
  margin: 0.65rem 0 0 0;
  max-width: 680px;
  font-size: 0.98rem;
  line-height: 1.55;
  color: rgba(203, 213, 225, 0.78);
}

/* ---- Dark Frosted Glass Mini-Page Cards ---- */
.glass-card {
  position: relative;
  background: rgba(18, 22, 36, 0.56);
  backdrop-filter: blur(18px) saturate(135%);
  -webkit-backdrop-filter: blur(18px) saturate(135%);
  border: 1px solid rgba(255, 255, 255, 0.13);
  border-radius: 24px;
  padding: 1.35rem 1.5rem;
  margin-bottom: 1.1rem;
  box-shadow:
    0 14px 40px rgba(0, 0, 0, 0.42),
    inset 0 1px 0 rgba(255, 255, 255, 0.14);
}
.glass-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.85rem;
}
.glass-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #67e8f9;
}
.glass-status {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: rgba(148, 163, 184, 0.85);
}
.glass-title {
  margin: 0 0 0.35rem 0;
  font-size: 1.2rem;
  font-weight: 700;
  color: #f8fafc;
}
.glass-sub {
  margin: 0;
  font-size: 0.88rem;
  color: rgba(203, 213, 225, 0.72);
}

/* ---- Chubby & Tactile Claymorphism Buttons (Global Streamlit Controls) ---- */
div.stButton > button,
div.stDownloadButton > button {
  border-radius: 22px !important;
  padding: 0.7rem 1.25rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.02em !important;
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
  transition: transform 0.16s cubic-bezier(.34,1.56,.64,1), box-shadow 0.2s ease, filter 0.2s ease !important;
}

/* Secondary Clay Button (dark pillowy lavender-slate) */
div.stButton > button[kind="secondary"],
div.stDownloadButton > button {
  background: linear-gradient(145deg, #2b2948 0%, #1d1b33 100%) !important;
  color: #e9e5ff !important;
  box-shadow:
    0 10px 22px rgba(0, 0, 0, 0.45),
    0 3px 8px rgba(124, 92, 255, 0.16),
    inset 0 3px 5px rgba(255, 255, 255, 0.18),
    inset 0 -5px 10px rgba(7, 5, 18, 0.55) !important;
}
div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button:hover {
  transform: translateY(-2px) scale(1.01);
  filter: brightness(1.1);
  box-shadow:
    0 14px 28px rgba(0, 0, 0, 0.5),
    0 4px 16px rgba(124, 92, 255, 0.30),
    inset 0 3px 6px rgba(255, 255, 255, 0.24),
    inset 0 -5px 10px rgba(7, 5, 18, 0.55) !important;
}

/* Primary Clay Button (inflated vibrant purple clay, like "Squeeze Pillowy Surface") */
div.stButton > button[kind="primary"] {
  background: linear-gradient(145deg, #9174ff 0%, #6d47f5 55%, #5a32e6 100%) !important;
  color: #ffffff !important;
  border: 1px solid rgba(226, 212, 255, 0.34) !important;
  box-shadow:
    0 12px 26px rgba(109, 71, 245, 0.46),
    0 4px 10px rgba(0, 0, 0, 0.42),
    inset 0 4px 7px rgba(255, 255, 255, 0.36),
    inset 0 -6px 12px rgba(42, 16, 128, 0.52) !important;
}
div.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px) scale(1.015);
  filter: brightness(1.06);
}
div.stButton > button:active,
div.stDownloadButton > button:active {
  transform: translateY(2px) scale(0.97) !important;
  box-shadow:
    0 4px 10px rgba(0, 0, 0, 0.45),
    inset 0 3px 8px rgba(0, 0, 0, 0.35),
    inset 0 -2px 4px rgba(255, 255, 255, 0.14) !important;
}

/* ---- Clay Tabs ---- */
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.65rem;
  background: rgba(255, 255, 255, 0.04);
  padding: 0.42rem;
  border-radius: 22px;
  border: 1px solid rgba(255, 255, 255, 0.10);
  margin-bottom: 0.85rem;
}
[data-testid="stTabs"] button[role="tab"] {
  border-radius: 18px !important;
  padding: 0.52rem 1.15rem !important;
  font-weight: 700 !important;
  color: #cbd5e1 !important;
  border: none !important;
  transition: all 0.18s ease !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: linear-gradient(145deg, #8b6cff, #6842f5) !important;
  color: #ffffff !important;
  box-shadow:
    0 6px 16px rgba(104, 66, 245, 0.42),
    inset 0 3px 5px rgba(255, 255, 255, 0.32),
    inset 0 -4px 8px rgba(38, 15, 118, 0.48) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  display: none !important;
}

/* ---- Frosted Inputs / Uploader / Expander ---- */
[data-testid="stFileUploaderDropzone"] {
  background: rgba(15, 19, 34, 0.62) !important;
  border: 1px dashed rgba(167, 139, 250, 0.38) !important;
  border-radius: 20px !important;
  padding: 1.1rem !important;
}
[data-testid="stExpander"] {
  background: rgba(18, 22, 36, 0.50) !important;
  border: 1px solid rgba(255, 255, 255, 0.11) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(14px);
}
[data-testid="stImage"] img {border-radius: 18px;}
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {
  border-radius: 18px;
  border: 1px solid rgba(255, 255, 255, 0.14);
}

/* ---- Step Tiles (Clay inside Glass) ---- */
.steps {display: flex; gap: 0.85rem; margin-top: 0.6rem; flex-wrap: wrap;}
.step {
  flex: 1;
  min-width: 135px;
  padding: 1rem 0.9rem;
  border-radius: 20px;
  text-align: center;
  background: linear-gradient(155deg, rgba(44, 41, 74, 0.72), rgba(23, 24, 43, 0.78));
  border: 1px solid rgba(255, 255, 255, 0.12);
  box-shadow:
    0 8px 20px rgba(0, 0, 0, 0.32),
    inset 0 2px 4px rgba(255, 255, 255, 0.16),
    inset 0 -4px 8px rgba(6, 7, 16, 0.45);
}
.step .n {font-size: 1.65rem;}
.step .t {font-weight: 700; color: #f8fafc; margin-top: 0.3rem;}
.step .d {font-size: 0.8rem; color: rgba(203, 213, 225, 0.72); margin-top: 0.15rem;}

/* ---- Prediction Ring + Badges ---- */
.result {display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap;}
.ring {
  --p: 0;
  position: relative;
  width: 148px;
  height: 148px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  flex: none;
  background: conic-gradient(var(--c, #34d399) calc(var(--p) * 1%), rgba(148, 163, 184, 0.16) 0);
  box-shadow: 0 0 28px rgba(124, 92, 255, 0.22), inset 0 2px 6px rgba(255, 255, 255, 0.18);
  animation: fill 1s ease-out;
}
@keyframes fill {from {--p: 0;}}
.ring-in {
  width: 116px;
  height: 116px;
  border-radius: 50%;
  background: radial-gradient(circle at 30% 25%, #1d2238, #0f1220);
  border: 1px solid rgba(255, 255, 255, 0.10);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}
.ring-in .e {font-size: 2.25rem; line-height: 1;}
.ring-in .v {font-size: 1.15rem; font-weight: 800; color: #f8fafc; margin-top: 0.2rem;}
.res-name {font-size: 2.1rem; font-weight: 800; line-height: 1.1; color: #ffffff;}
.badge {
  display: inline-block;
  margin: 0.55rem 0.45rem 0 0;
  padding: 0.3rem 0.8rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  box-shadow: inset 0 2px 3px rgba(255, 255, 255, 0.22), inset 0 -2px 4px rgba(0, 0, 0, 0.3);
}
.b-high {background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.38);}
.b-med {background: rgba(245, 158, 11, 0.22); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.38);}
.b-low {background: rgba(244, 63, 94, 0.22); color: #fda4af; border: 1px solid rgba(251, 113, 133, 0.38);}
.b-info {background: rgba(124, 92, 255, 0.24); color: #ddd6fe; border: 1px solid rgba(167, 139, 250, 0.38);}

/* ---- Glowing Probability Bars ---- */
.bar-row {display: flex; align-items: center; gap: 0.75rem; margin: 0.65rem 0;}
.bar-label {width: 150px; font-weight: 600; color: #e2e8f0;}
.bar-track {
  flex: 1;
  height: 13px;
  background: rgba(255, 255, 255, 0.08);
  border-radius: 999px;
  overflow: hidden;
  box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.45);
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #8b5cf6 0%, #38bdf8 100%);
  box-shadow: 0 0 12px rgba(56, 189, 248, 0.45);
  animation: grow 0.85s ease-out;
}
@keyframes grow {from {width: 0;}}
.bar-val {
  width: 58px;
  text-align: right;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.85rem;
  font-weight: 600;
  color: #67e8f9;
}

/* ---- Pillowy Clay Fruit Chips ---- */
.chip {
  display: inline-block;
  padding: 0.34rem 0.78rem;
  margin: 0.22rem 0.28rem 0.22rem 0;
  border-radius: 999px;
  font-size: 0.84rem;
  font-weight: 600;
  color: #eef2ff;
  background: linear-gradient(145deg, rgba(53, 49, 89, 0.85), rgba(30, 29, 54, 0.9));
  border: 1px solid rgba(255, 255, 255, 0.14);
  box-shadow:
    0 4px 10px rgba(0, 0, 0, 0.35),
    inset 0 2px 3px rgba(255, 255, 255, 0.18),
    inset 0 -3px 6px rgba(7, 6, 18, 0.48);
}

/* ---- Metric Mini-Slabs ---- */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.1rem;
}
.metric-slab {
  padding: 1.1rem 1.25rem;
  border-radius: 22px;
  background: rgba(18, 22, 36, 0.58);
  backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.13);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.14);
}
.metric-slab .ml {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: #94a3b8;
}
.metric-slab .mv {
  font-size: 1.85rem;
  font-weight: 800;
  color: #f8fafc;
  margin-top: 0.25rem;
}

/* ---- Footer ---- */
.glass-footer {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 2rem;
  padding-top: 0.95rem;
  border-top: 1px solid rgba(255, 255, 255, 0.09);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: rgba(148, 163, 184, 0.72);
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model(name):
    return load_model(name)


def level(conf):
    if conf >= 0.85:
        return "High confidence", "b-high", "#34d399"
    if conf >= 0.60:
        return "Medium confidence", "b-med", "#fbbf24"
    return "Low confidence", "b-low", "#f87171"


def timed_predict(model, rgb, threshold):
    t0 = time.perf_counter()
    out = predict(model, rgb, threshold)
    return out, (time.perf_counter() - t0) * 1000


if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.last_hash = None
if "page" not in st.session_state:
    st.session_state.page = "Scanner"

# ---------------- Sidebar (Frosted Controls) ----------------
with st.sidebar:
    st.markdown("### ⚙️ Control Deck")
    models = config.available_models()
    if models:
        idx = models.index(config.BEST_MODEL) if config.BEST_MODEL in models else 0
        model_name = st.selectbox("Active Model", models, index=idx)
    else:
        model_name = None
        st.info("No model files in models/. Demo mode is on.")

    threshold = st.slider(
        "Minimum confidence",
        0.30,
        0.95,
        float(config.CONF_THRESHOLD),
        0.05,
        help="Predictions below this value are shown as Unknown.",
    )
    compare = st.toggle(
        "Compare all models",
        value=False,
        help="Runs every available model on the same image.",
    )

    st.markdown("### 🍓 Known Fruits")
    st.markdown(
        "".join(f'<span class="chip">{emoji_for(c)} {pretty(c)}</span>' for c in config.CLASS_NAMES),
        unsafe_allow_html=True,
    )

    st.markdown("### 🧹 Session")
    if st.button("Clear history", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_hash = None
        st.rerun()

model = get_model(model_name) if model_name else None
active_size = _model_img_size(model) if model is not None else config.IMG_SIZE
mode_label = f"{model_name} · {active_size[0]}x{active_size[1]}" if model_name else "DEMO MODE"

# ---------------- Top Glass Bar ----------------
page_index = {"Scanner": "01", "Models": "02", "History": "03"}[st.session_state.page]
st.markdown(
    f"""
<div class="glass-topbar">
  <div class="topbar-left">
    <span class="topbar-tag">{page_index} // FRUIT VISION</span>
    <span class="topbar-sub">OPTICAL CLASSIFICATION &amp; NEURAL SUBSTRATE</span>
  </div>
  <div class="topbar-right">
    <span class="spec-pill">{len(config.CLASS_NAMES)} CLASSES</span>
    <span class="spec-pill">{mode_label}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------- Editorial Hero + Tactile Mini-Page Dock ----------------
hero_col, nav_col = st.columns([7, 5], vertical_alignment="bottom")
with hero_col:
    st.markdown(
        """
<div class="hero-wrap">
  <div class="micro-badge">✦ MULTI-MODEL NEURAL VISION</div>
  <h1 class="hero-title"><span class="light">Frosted</span> <span class="accent">Fruit Lab.</span></h1>
  <p class="hero-desc">
    Point a camera at a fruit or upload a photo. Switch between CNN and ANN models,
    inspect confidence distributions, and track predictions across frosted mini-pages.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

with nav_col:
    n1, n2, n3 = st.columns(3, gap="small")
    if n1.button(
        "📷 Scanner",
        type="primary" if st.session_state.page == "Scanner" else "secondary",
        use_container_width=True,
    ):
        st.session_state.page = "Scanner"
        st.rerun()
    if n2.button(
        "🧠 Models",
        type="primary" if st.session_state.page == "Models" else "secondary",
        use_container_width=True,
    ):
        st.session_state.page = "Models"
        st.rerun()
    hist_count = len(st.session_state.history)
    hist_label = f"📊 History ({hist_count})" if hist_count else "📊 History"
    if n3.button(
        hist_label,
        type="primary" if st.session_state.page == "History" else "secondary",
        use_container_width=True,
    ):
        st.session_state.page = "History"
        st.rerun()

if model is None:
    st.warning("Demo mode: no model file found, so predictions are random.", icon="⚠️")


# ==============================================================================
# MINI-PAGE 1: SCANNER
# ==============================================================================
if st.session_state.page == "Scanner":
    col_in, col_out = st.columns([5, 6], gap="large")
    image, image_bytes = None, b""

    with col_in:
        st.markdown(
            """
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">01 // INPUT SUBSTRATE</span>
    <span class="glass-status">READY</span>
  </div>
  <div class="glass-title">Give it a fruit</div>
  <p class="glass-sub">Capture from your webcam or drop a JPG/PNG image below.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        tab_cam, tab_up = st.tabs(["📷 Camera", "🖼️ Upload"])
        with tab_cam:
            shot = st.camera_input("Take a photo", label_visibility="collapsed")
        with tab_up:
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

        src_file = up if up is not None else shot
        if src_file is not None:
            image_bytes = src_file.getvalue()
            image = Image.open(src_file)

        with st.expander("💡 Tips for better results"):
            st.markdown(
                "- Show **one fruit** at a time\n"
                "- Use **good light** and a **plain background**\n"
                "- Keep the fruit **centered** and fill most of the frame\n"
                "- Avoid blur and strong shadows"
            )

    with col_out:
        if image is None:
            st.markdown(
                """
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">02 // OPTICAL OUTPUT</span>
    <span class="glass-status">AWAITING FRAME</span>
  </div>
  <div class="glass-title">Prediction Preview</div>
  <p class="glass-sub">Your classification ring, latency, and top-3 probabilities will appear here.</p>
  <div class="steps">
    <div class="step"><div class="n">📸</div><div class="t">Capture</div><div class="d">Take or upload a photo</div></div>
    <div class="step"><div class="n">🧠</div><div class="t">Analyze</div><div class="d">CNN or ANN scans pixels</div></div>
    <div class="step"><div class="n">✅</div><div class="t">Result</div><div class="d">Label &amp; confidence score</div></div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            rgb = np.array(image.convert("RGB"))
            (label, conf, probs), ms = timed_predict(model, rgb, threshold)
            lvl_text, lvl_cls, color = level(conf)
            unknown = label == "Unknown"

            digest = hashlib.md5(image_bytes + str(model_name).encode()).hexdigest()
            if st.session_state.last_hash != digest:
                st.session_state.last_hash = digest
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Model": model_name or "Demo",
                    "Prediction": label,
                    "Confidence (%)": round(conf * 100, 1),
                    "Time (ms)": round(ms, 1),
                })
            if unknown:
                color = "#f87171"

            speed_cls, speed_txt = ("b-high", f"⚡ {ms:.0f} ms") if ms < 1000 else ("b-low", f"🐢 {ms:.0f} ms")
            title = "Unknown fruit" if unknown else pretty(label)
            emoji = "❓" if unknown else emoji_for(label)

            st.markdown(
                f"""
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">02 // OPTICAL OUTPUT</span>
    <span class="glass-status">FROSTED READY</span>
  </div>
  <div class="result">
    <div class="ring" style="--p:{conf * 100:.1f}; --c:{color};">
      <div class="ring-in"><div class="e">{emoji}</div><div class="v">{conf * 100:.0f}%</div></div>
    </div>
    <div>
      <div class="res-name">{title}</div>
      <span class="badge {lvl_cls}">{lvl_text}</span>
      <span class="badge {speed_cls}">{speed_txt}</span>
      <span class="badge b-info">{model_name or 'Demo'} · {active_size[0]}x{active_size[1]}</span>
    </div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            rows = ""
            for i in np.argsort(probs)[::-1][:3]:
                n = config.CLASS_NAMES[i]
                pct = probs[i] * 100
                rows += (
                    f'<div class="bar-row"><span class="bar-label">{emoji_for(n)} {pretty(n)}</span>'
                    f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                    f'<span class="bar-val">{pct:.1f}%</span></div>'
                )
            st.markdown(
                f"""
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">03 // PROBABILITY SPECTRUM</span>
    <span class="glass-status">TOP 3 CLASSES</span>
  </div>
  {rows}
</div>
""",
                unsafe_allow_html=True,
            )

            if unknown:
                st.info("The model is not sure. Try better light, a plainer background, or lower the minimum confidence.")

            with st.expander("🖼️ Your image", expanded=False):
                st.image(image)

            if compare:
                table = []
                for name in (models or ["Demo"]):
                    m = get_model(name) if models else None
                    (l, c, _), t = timed_predict(m, rgb, threshold)
                    sz = _model_img_size(m) if m is not None else config.IMG_SIZE
                    table.append({
                        "Model": name,
                        "Input": f"{sz[0]}x{sz[1]}",
                        "Prediction": f"{emoji_for(l)} {pretty(l)}" if l != "Unknown" else "❓ Unknown",
                        "Confidence": f"{c * 100:.1f}%",
                        "Time (ms)": round(t, 1),
                    })
                st.markdown(
                    '<div class="glass-card"><div class="glass-card-header">'
                    '<span class="glass-kicker">04 // MULTI-MODEL COMPARISON</span>'
                    '<span class="glass-status">LIVE BENCHMARK</span></div></div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)


# ==============================================================================
# MINI-PAGE 2: MODELS & PIPELINE
# ==============================================================================
elif st.session_state.page == "Models":
    m_left, m_right = st.columns([6, 5], gap="large")

    with m_left:
        st.markdown(
            """
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">01 // LOADED NETWORKS</span>
    <span class="glass-status">MODEL REGISTRY</span>
  </div>
  <div class="glass-title">Available Models</div>
  <p class="glass-sub">Select any model from the sidebar or enable Compare All Models to benchmark them together.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        if models:
            for name in models:
                m_obj = get_model(name)
                sz = _model_img_size(m_obj) or config.IMG_SIZE
                file_p = config.model_path(name)
                fname = file_p.name if file_p else "missing"
                is_active = name == model_name
                status_badge = '<span class="badge b-high">Active</span>' if is_active else '<span class="badge b-info">Ready</span>'
                st.markdown(
                    f"""
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">{name} ARCHITECTURE</span>
    <span class="glass-status">{fname}</span>
  </div>
  <div class="glass-title">{name} Classifier</div>
  <p class="glass-sub">Auto-resized input: <strong>{sz[0]}x{sz[1]} RGB</strong> · Outputs: <strong>{len(config.CLASS_NAMES)} classes</strong></p>
  {status_badge}
</div>
""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No `.keras` or `.h5` files found in `models/`.")

    with m_right:
        chips_html = "".join(f'<span class="chip">{emoji_for(c)} {pretty(c)}</span>' for c in config.CLASS_NAMES)
        st.markdown(
            f"""
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">02 // CLASS VOCABULARY</span>
    <span class="glass-status">{len(config.CLASS_NAMES)} LABELS</span>
  </div>
  <div class="glass-title">Trained Fruit Classes</div>
  <div style="margin-top:0.75rem;">{chips_html}</div>
</div>
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">03 // INFERENCE PIPELINE</span>
    <span class="glass-status">HOW IT WORKS</span>
  </div>
  <p class="glass-sub" style="line-height:1.7;">
    1. Image is converted to RGB and resized automatically to match the active model (<strong>{active_size[0]}x{active_size[1]}</strong>).<br/>
    2. Built-in <code>Rescaling(1/255)</code> normalizes pixels inside the neural network.<br/>
    3. The classifier outputs probabilities across all <strong>{len(config.CLASS_NAMES)}</strong> fruit classes.<br/>
    4. Predictions below the confidence threshold (<strong>{int(threshold * 100)}%</strong>) are labeled <strong>Unknown</strong>.
  </p>
</div>
""",
            unsafe_allow_html=True,
        )


# ==============================================================================
# MINI-PAGE 3: SESSION HISTORY
# ==============================================================================
else:
    hist = st.session_state.history
    if not hist:
        st.markdown(
            """
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">01 // SESSION TELEMETRY</span>
    <span class="glass-status">EMPTY</span>
  </div>
  <div class="glass-title">No predictions yet</div>
  <p class="glass-sub">Head over to the Scanner mini-page and classify a fruit to populate your session log.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("📷 Go to Scanner", type="primary"):
            st.session_state.page = "Scanner"
            st.rerun()
    else:
        df = pd.DataFrame(hist)
        st.markdown(
            f"""
<div class="metric-grid">
  <div class="metric-slab"><div class="ml">Total Predictions</div><div class="mv">{len(df)}</div></div>
  <div class="metric-slab"><div class="ml">Average Confidence</div><div class="mv">{df['Confidence (%)'].mean():.1f}%</div></div>
  <div class="metric-slab"><div class="ml">Average Latency</div><div class="mv">{df['Time (ms)'].mean():.0f} ms</div></div>
</div>
<div class="glass-card">
  <div class="glass-card-header">
    <span class="glass-kicker">01 // RECENT PREDICTIONS</span>
    <span class="glass-status">LATEST {min(len(df), 20)} ENTRIES</span>
  </div>
  <div class="glass-title">Session Log</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.dataframe(df.iloc[::-1].head(20), hide_index=True, use_container_width=True)

        b1, b2, _ = st.columns([3, 3, 6])
        b1.download_button(
            "⬇️ Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if b2.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.history = []
            st.session_state.last_hash = None
            st.rerun()

# ---------------- Footer ----------------
st.markdown(
    """
<div class="glass-footer">
  <span>FRUIT RECOGNITION SYSTEM · AI LAB (CSL-325)</span>
  <span>SYED YARIQ BIN FAISAL · SADIA SAEED · AYESHA KHAN</span>
</div>
""",
    unsafe_allow_html=True,
)
