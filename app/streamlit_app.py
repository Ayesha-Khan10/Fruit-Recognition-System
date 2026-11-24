import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st
from PIL import Image

from src import config
from src.predict import load_model, predict
from src.utils import emoji_for, pretty

st.set_page_config(page_title="Fruit Recognition", page_icon="🍎", layout="centered")

st.markdown(
    """
<style>
.block-container {max-width: 900px; padding-top: 2rem;}
.hero {
    background: linear-gradient(135deg, #ff7e5f 0%, #feb47b 45%, #86e3a1 100%);
    border-radius: 20px; padding: 2rem 2rem 1.6rem 2rem; margin-bottom: 1.4rem;
    color: #1f2937; box-shadow: 0 8px 24px rgba(0,0,0,0.12);
}
.hero h1 {margin: 0; font-size: 2.2rem; color: #1f2937;}
.hero p {margin: .4rem 0 0 0; font-size: 1.05rem; color: #374151;}
.result-card {
    border-radius: 18px; padding: 1.4rem; text-align: center; margin-bottom: 1rem;
    box-shadow: 0 6px 18px rgba(0,0,0,0.10);
}
.result-ok {background: linear-gradient(135deg, #d1fae5, #a7f3d0); color: #064e3b;}
.result-unknown {background: linear-gradient(135deg, #fee2e2, #fecaca); color: #7f1d1d;}
.result-card .emoji {font-size: 3.4rem; line-height: 1;}
.result-card .name {font-size: 1.8rem; font-weight: 700; margin-top: .3rem;}
.result-card .conf {font-size: 1rem; opacity: .85;}
.bar-row {display: flex; align-items: center; gap: .6rem; margin: .45rem 0; font-size: .95rem;}
.bar-label {width: 130px;}
.bar-track {flex: 1; height: 12px; background: rgba(128,128,128,.22); border-radius: 8px; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 8px; background: linear-gradient(90deg, #ff7e5f, #86e3a1);}
.bar-val {width: 52px; text-align: right; font-variant-numeric: tabular-nums;}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>🍎 Fruit Recognition</h1>
  <p>Show a fruit to the camera or upload a photo, and the neural network will name it.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model(name):
    return load_model(name)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    models = config.available_models()
    if models:
        default_idx = models.index(config.BEST_MODEL) if config.BEST_MODEL in models else 0
        model_name = st.selectbox("Model", models, index=default_idx)
    else:
        model_name = None
        st.info("No model files found in models/. Running in demo mode.")
    threshold = st.slider("Unknown below confidence", 0.30, 0.95, float(config.CONF_THRESHOLD), 0.05)
    st.markdown("**Fruits it knows**")
    st.write(" ".join(f"{emoji_for(c)} {pretty(c)}" for c in config.CLASS_NAMES))

model = get_model(model_name) if model_name else None
if model is None:
    st.warning("Demo mode: model file not found, predictions are random.")

# ---------------- input ----------------
image = None
tab_cam, tab_up = st.tabs(["📷 Camera", "🖼️ Upload"])
with tab_cam:
    shot = st.camera_input("Take a photo of a fruit")
    if shot:
        image = Image.open(shot)
with tab_up:
    up = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])
    if up:
        image = Image.open(up)

# ---------------- result ----------------
if image is not None:
    rgb = np.array(image.convert("RGB"))
    label, conf, probs = predict(model, rgb, threshold)

    st.divider()
    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.image(image, use_container_width=True)

    with col_res:
        if label == "Unknown":
            st.markdown(
                f'<div class="result-card result-unknown"><div class="emoji">❓</div>'
                f'<div class="name">Unknown</div>'
                f'<div class="conf">Best guess confidence {conf * 100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-card result-ok"><div class="emoji">{emoji_for(label)}</div>'
                f'<div class="name">{pretty(label)}</div>'
                f'<div class="conf">Confidence {conf * 100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("**Top predictions**")
        rows = ""
        for i in np.argsort(probs)[::-1][:3]:
            name = config.CLASS_NAMES[i]
            pct = probs[i] * 100
            rows += (
                f'<div class="bar-row"><span class="bar-label">{emoji_for(name)} {pretty(name)}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                f'<span class="bar-val">{pct:.1f}%</span></div>'
            )
        st.markdown(rows, unsafe_allow_html=True)
else:
    st.info("Take a photo or upload an image to get a prediction. Use a single fruit, good light, plain background.")
