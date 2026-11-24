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
from src.predict import load_model, predict
from src.utils import emoji_for, pretty

st.set_page_config(page_title="Fruit Recognition", page_icon="🍎", layout="wide")

CSS = """
<style>
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }
footer {visibility: hidden;}
.block-container {max-width: 1250px; padding-top: 1.6rem; padding-bottom: 3rem;}

.hero {
  background: linear-gradient(120deg, #fb923c 0%, #f43f5e 50%, #22c55e 100%);
  background-size: 200% 200%; animation: shift 10s ease infinite alternate;
  border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
  box-shadow: 0 12px 40px rgba(244,63,94,.25);
}
@keyframes shift {from {background-position: 0% 50%;} to {background-position: 100% 50%;}}
.hero h1 {margin: 0; font-size: 2.5rem; font-weight: 800; color: #fff; letter-spacing: -.5px;}
.hero p {margin: .5rem 0 1rem 0; font-size: 1.08rem; color: rgba(255,255,255,.92);}
.pill {
  display: inline-block; padding: .3rem .85rem; margin-right: .5rem; border-radius: 999px;
  background: rgba(255,255,255,.22); color: #fff; font-size: .85rem; font-weight: 600;
  backdrop-filter: blur(6px);
}

.card {
  background: #ffffff; border: 1px solid #e5e7eb; box-shadow: 0 2px 12px rgba(15,23,42,.06);
  border-radius: 18px; padding: 1.3rem 1.4rem; margin-bottom: 1rem;
}
.card h4 {margin: 0 0 .6rem 0; font-size: 1.05rem; color: #475569; font-weight: 600;}

.steps {display: flex; gap: .8rem; margin-top: .4rem; flex-wrap: wrap;}
.step {
  flex: 1; min-width: 130px; padding: .9rem; border-radius: 14px;
  background: #f8fafc; border: 1px dashed #cbd5e1; text-align: center;
}
.step .n {font-size: 1.6rem;}
.step .t {font-weight: 700; margin-top: .2rem;}
.step .d {font-size: .82rem; opacity: .7;}

.result {display: flex; align-items: center; gap: 1.6rem; flex-wrap: wrap;}
.ring {
  --p: 0; position: relative; width: 150px; height: 150px; border-radius: 50%;
  display: grid; place-items: center; flex: none;
  background: conic-gradient(var(--c, #34d399) calc(var(--p) * 1%), rgba(148,163,184,.22) 0);
  animation: fill 1.1s ease-out;
}
@keyframes fill {from {--p: 0;}}
.ring-in {
  width: 118px; height: 118px; border-radius: 50%; background: #ffffff;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-in .e {font-size: 2.3rem; line-height: 1;}
.ring-in .v {font-size: 1.15rem; font-weight: 800; margin-top: .15rem;}
.res-name {font-size: 2.2rem; font-weight: 800; line-height: 1.1;}
.badge {
  display: inline-block; margin: .5rem .4rem 0 0; padding: .25rem .7rem; border-radius: 999px;
  font-size: .8rem; font-weight: 700;
}
.b-high {background: #d1fae5; color: #047857;}
.b-med {background: #fef3c7; color: #b45309;}
.b-low {background: #fee2e2; color: #b91c1c;}
.b-info {background: #e2e8f0; color: #334155;}

.bar-row {display: flex; align-items: center; gap: .7rem; margin: .6rem 0;}
.bar-label {width: 140px; font-weight: 600;}
.bar-track {flex: 1; height: 14px; background: rgba(148,163,184,.2); border-radius: 10px; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 10px; background: linear-gradient(90deg, #fb923c, #22c55e); animation: grow .9s ease-out;}
@keyframes grow {from {width: 0;}}
.bar-val {width: 58px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600;}

.chip {
  display: inline-block; padding: .25rem .65rem; margin: .15rem .2rem .15rem 0;
  border-radius: 999px; background: #ffffff; border: 1px solid #dbe3ec; font-size: .88rem;
}
.footer {text-align: center; opacity: .55; font-size: .85rem; margin-top: 2rem;}
[data-testid="stImage"] img {border-radius: 16px;}
[data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {border-radius: 16px;}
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

# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    models = config.available_models()
    if models:
        idx = models.index(config.BEST_MODEL) if config.BEST_MODEL in models else 0
        model_name = st.selectbox("Model", models, index=idx)
    else:
        model_name = None
        st.info("No model files in models/. Demo mode is on.")
    threshold = st.slider("Minimum confidence", 0.30, 0.95, float(config.CONF_THRESHOLD), 0.05,
                          help="Predictions below this value are shown as Unknown.")
    compare = st.toggle("Compare all models", value=False,
                        help="Runs every available model on the same image.")
    st.markdown("### 🍓 Known fruits")
    st.markdown("".join(f'<span class="chip">{emoji_for(c)} {pretty(c)}</span>' for c in config.CLASS_NAMES),
                unsafe_allow_html=True)
    if st.button("Clear history"):
        st.session_state.history = []
        st.session_state.last_hash = None
        st.rerun()

model = get_model(model_name) if model_name else None

# ---------------- hero ----------------
mode = f"Model: {model_name}" if model_name else "Demo mode"
st.markdown(
    f"""
<div class="hero">
  <h1>🍎 Fruit Recognition</h1>
  <p>Point a camera at a fruit or upload a photo. A neural network names it in a fraction of a second.</p>
  <span class="pill">{len(config.CLASS_NAMES)} fruit classes</span>
  <span class="pill">{config.IMG_SIZE[0]}x{config.IMG_SIZE[1]} input</span>
  <span class="pill">{mode}</span>
</div>
""",
    unsafe_allow_html=True,
)
if model is None:
    st.warning("Demo mode: no model file found, so predictions are random.", icon="⚠️")

# ---------------- input / result ----------------
col_in, col_out = st.columns([5, 6], gap="large")
image, image_bytes = None, b""

with col_in:
    st.markdown('<div class="card"><h4>1. Give it a fruit</h4>Take a photo with the camera or upload one.</div>', unsafe_allow_html=True)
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
            "- Show **one fruit** at a time\n- Use **good light** and a **plain background**\n"
            "- Keep the fruit **centered** and fill most of the frame\n- Avoid blur and strong shadows"
        )

# RESULT_SECTION
with col_out:
    if image is None:
        st.markdown(
            """
<div class="card"><h4>2. Result</h4>
<div class="steps">
  <div class="step"><div class="n">📸</div><div class="t">Capture</div><div class="d">Take or upload a photo</div></div>
  <div class="step"><div class="n">🧠</div><div class="t">Analyze</div><div class="d">The model scans the image</div></div>
  <div class="step"><div class="n">✅</div><div class="t">Result</div><div class="d">Fruit name and confidence</div></div>
</div></div>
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
<div class="card"><h4>2. Result</h4>
<div class="result">
  <div class="ring" style="--p:{conf * 100:.1f}; --c:{color};">
    <div class="ring-in"><div class="e">{emoji}</div><div class="v">{conf * 100:.0f}%</div></div>
  </div>
  <div>
    <div class="res-name">{title}</div>
    <span class="badge {lvl_cls}">{lvl_text}</span>
    <span class="badge {speed_cls}">{speed_txt}</span>
    <span class="badge b-info">{model_name or 'Demo'}</span>
  </div>
</div></div>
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
        st.markdown(f'<div class="card"><h4>Top predictions</h4>{rows}</div>', unsafe_allow_html=True)

        if unknown:
            st.info("The model is not sure. Try better light, a plainer background, or lower the minimum confidence.")

        with st.expander("🖼️ Your image", expanded=False):
            st.image(image)

        if compare:
            table = []
            for name in (models or ["Demo"]):
                m = get_model(name) if models else None
                (l, c, _), t = timed_predict(m, rgb, threshold)
                table.append({
                    "Model": name,
                    "Prediction": f"{emoji_for(l)} {pretty(l)}" if l != "Unknown" else "❓ Unknown",
                    "Confidence": f"{c * 100:.1f}%",
                    "Time (ms)": round(t, 1),
                })
            st.markdown("##### Model comparison")
            st.dataframe(pd.DataFrame(table), hide_index=True)

# ---------------- session stats / history ----------------
hist = st.session_state.history
if hist:
    st.markdown("---")
    st.markdown("### 📊 This session")
    df = pd.DataFrame(hist)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predictions", len(df))
    c2.metric("Average confidence", f"{df['Confidence (%)'].mean():.1f}%")
    c3.metric("Average time", f"{df['Time (ms)'].mean():.0f} ms")
    st.dataframe(df.iloc[::-1].head(10), hide_index=True)
    st.download_button("⬇️ Download history (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="prediction_history.csv", mime="text/csv")

with st.expander("🔬 How it works"):
    st.markdown(
        f"1. The image is resized to **{config.IMG_SIZE[0]}x{config.IMG_SIZE[1]}** pixels.\n"
        "2. Pixel values are scaled to the range 0 to 1.\n"
        "3. A trained neural network (ANN or CNN) produces one score per fruit.\n"
        "4. The highest score is the prediction. Below the minimum confidence it is shown as Unknown."
    )

st.markdown(
    '<div class="footer">Fruit Recognition System · AI Lab (CSL-325) · '
    "Syed Yariq Bin Faisal, Sadia Saeed, Ayesha Khan</div>",
    unsafe_allow_html=True,
)
