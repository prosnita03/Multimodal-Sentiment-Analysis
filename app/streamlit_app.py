"""Streamlit demo for the multimodal sentiment model.

Run:  streamlit run app/streamlit_app.py

Design system — "editorial research lab":
  deep brown #2B211B · black #111111 · white #FFFFFF · off-white #F5F0E8
No blue, purple, neon, or gradients anywhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import Predictor  # noqa: E402
from src.utils.config import load_config  # noqa: E402

st.set_page_config(page_title="MVSA · Sentiment Lab", layout="wide",
                   page_icon="◼")

CONFIG = load_config()
CKPT_DIR = Path(CONFIG["paths"]["checkpoints_dir"])
CLASS_NAMES = CONFIG["data"]["class_names"]

# ============================================================ custom CSS ====
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {
  --brown: #2B211B;
  --black: #111111;
  --white: #FFFFFF;
  --paper: #F5F0E8;
  --line: rgba(43, 33, 27, 0.14);
  --muted: rgba(17, 17, 17, 0.58);
}

html, body, [class*="css"] {
  font-family: 'Inter', system-ui, sans-serif;
  background: var(--paper);
  color: var(--black);
}

h1, h2, h3, .serif { font-family: 'Fraunces', Georgia, serif; }

/* ---------- hero ---------- */
.hero {
  background: var(--black);
  color: var(--paper);
  border-radius: 18px;
  padding: 44px 48px 40px;
  margin-bottom: 8px;
  position: relative;
  overflow: hidden;
}
.hero::after {
  content: "";
  position: absolute; right: -60px; top: -60px;
  width: 260px; height: 260px;
  border: 1px solid rgba(245, 240, 232, 0.18);
  border-radius: 50%;
}
.hero .kicker {
  font-size: 11px; letter-spacing: 0.22em; text-transform: uppercase;
  color: #C9BBA9; margin-bottom: 14px;
}
.hero h1 {
  font-size: 40px; font-weight: 500; line-height: 1.08;
  margin: 0 0 10px; color: var(--paper); letter-spacing: -0.01em;
}
.hero p { margin: 0; color: rgba(245,240,232,0.72); font-size: 15px; max-width: 640px; }
.hero .rule { width: 56px; height: 2px; background: var(--brown); margin: 18px 0 0; }

/* ---------- section labels ---------- */
.sec-label {
  font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase;
  color: var(--muted); margin: 34px 0 12px;
}
.sec-label::after { content:""; display:block; height:1px; background:var(--line); margin-top:10px; }

/* ---------- cards ---------- */
.card {
  background: var(--white);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 22px 24px;
  height: 100%;
  box-shadow: 0 1px 2px rgba(17,17,17,0.03);
}
.card h3 { font-size: 19px; margin: 0 0 4px; font-weight: 500; }
.card .sub { font-size: 12.5px; color: var(--muted); margin-bottom: 14px; }

/* ---------- form controls ---------- */
.stButton > button, .stDownloadButton > button {
  background: var(--brown) !important;
  color: var(--paper) !important;
  border: none !important;
  border-radius: 999px !important;
  font-weight: 500 !important;
  letter-spacing: 0.02em;
  padding: 10px 26px !important;
  transition: background 0.18s ease, transform 0.12s ease;
}
.stButton > button:hover { background: #1D1712 !important; }
.stButton > button:active { transform: translateY(1px); }

[data-testid="stFileUploaderDropzone"] {
  background: var(--white) !important;
  border: 1.5px dashed rgba(43,33,27,0.3) !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--brown) !important; }

/* ---------- radio ---------- */
[role="radiogroup"] label {
  background: var(--white);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px 14px !important;
  margin-bottom: 8px;
}
[role="radiogroup"] label:has(input:checked) {
  border-color: var(--brown);
  box-shadow: inset 0 0 0 1px var(--brown);
}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
  background: var(--black) !important;
}
section[data-testid="stSidebar"] * { color: var(--paper) !important; }
section[data-testid="stSidebar"] .stSelectbox label { color: rgba(245,240,232,0.6) !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(255,255,255,0.06) !important;
  border-color: rgba(245,240,232,0.15) !important;
}

/* ---------- result blocks ---------- */
.pred-card {
  background: var(--black); color: var(--paper);
  border-radius: 16px; padding: 26px 30px; margin-top: 8px;
}
.pred-card .cls {
  font-family: 'Fraunces', serif; font-size: 34px; font-weight: 500;
  letter-spacing: 0.01em;
}
.pred-card .cond {
  font-size: 11px; letter-spacing: 0.18em; text-transform: uppercase;
  color: #C9BBA9; margin-top: 6px;
}

.prob-row { margin: 10px 0 4px; }
.prob-row .lbl {
  display:flex; justify-content:space-between;
  font-size:12.5px; margin-bottom:5px; color: var(--black);
}
.prob-row .track { height:8px; background: rgba(43,33,27,0.10); border-radius:999px; overflow:hidden; }
.prob-row .fill { height:100%; background: var(--brown); border-radius:999px; }
.prob-row.top .fill { background: var(--black); }

.metric-tile {
  background: var(--white); border: 1px solid var(--line);
  border-radius: 12px; padding: 14px 16px; text-align:center;
}
.metric-tile .v { font-family:'Fraunces',serif; font-size:26px; font-weight:500; }
.metric-tile .k { font-size:11px; letter-spacing:0.14em; text-transform:uppercase; color:var(--muted); }

/* ---------- info / warning ---------- */
[data-testid="stAlert"] {
  border-radius: 12px !important;
  border: 1px solid var(--line) !important;
  background: var(--white) !important;
}

footer { visibility: hidden; }
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------- helpers --
def html_prob_bar(name: str, p: float, top: bool) -> str:
    pct = max(0.0, min(1.0, p)) * 100
    cls = "prob-row top" if top else "prob-row"
    return (f'<div class="{cls}"><div class="lbl"><span>{name.capitalize()}</span>'
            f'<span>{p:.1%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div></div>')


def svg_hist(values: list[float], color: str, w: int = 420, h: int = 120) -> str:
    """Tiny inline SVG histogram, palette-safe."""
    import numpy as np
    arr = np.asarray(values, dtype=float)
    counts, edges = np.histogram(arr, bins=40, range=(0, 1))
    bw = w / len(counts)
    mx = counts.max() or 1
    bars = []
    for i, c in enumerate(counts):
        bh = (c / mx) * (h - 20)
        bars.append(f'<rect x="{i*bw:.1f}" y="{h-14-bh:.1f}" width="{bw-1:.1f}" '
                    f'height="{bh:.1f}" fill="{color}" opacity="0.85"/>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
            f'preserveAspectRatio="none">{"".join(bars)}'
            f'<line x1="0" y1="{h-14}" x2="{w}" y2="{h-14}" stroke="#2B211B" stroke-width="1"/>'
            f'</svg>')


# ----------------------------------------------------------------- header ---
st.markdown(
    '<div class="hero">'
    '<div class="kicker">Multimodal Sentiment Analysis · MVSA-Single</div>'
    '<h1>Missing-Modality-Aware<br>Adaptive Feature Importance</h1>'
    '<p>Image + text sentiment classification under full, image-missing, and '
    'text-missing conditions. Frozen ResNet-18 and all-MiniLM-L6-v2 encoders '
    'feed a gated fusion module that learns per-feature importance from an '
    'explicit availability mask.</p>'
    '<div class="rule"></div></div>',
    unsafe_allow_html=True,
)

# -------------------------------------------------------------- checkpoint --
checkpoints = sorted(CKPT_DIR.glob("*_best.pt")) if CKPT_DIR.exists() else []
if not checkpoints:
    st.markdown(
        '<div class="card"><h3>No trained checkpoint yet</h3>'
        '<p class="sub">Train a model first, then reload this page.</p>'
        '<code>python -m src.training.train --model all</code></div>',
        unsafe_allow_html=True,
    )
    st.stop()

ckpt_names = [p.name for p in checkpoints]

with st.sidebar:
    st.markdown('<div class="kicker" style="color:#C9BBA9">Run config</div>',
                unsafe_allow_html=True)
    chosen = st.selectbox("Checkpoint", ckpt_names)
    st.divider()
    st.caption(f"**Run:** `{chosen.replace('_best.pt','')}`")

ckpt_path = CKPT_DIR / chosen


@st.cache_resource
def get_predictor(path_str: str) -> Predictor:
    return Predictor(path_str, CONFIG)


try:
    predictor = get_predictor(str(ckpt_path))
except Exception as e:  # noqa: BLE001
    st.error(f"Failed to load checkpoint `{chosen}`: {e}")
    st.stop()

st.sidebar.caption(f"Device: `{predictor.device}` · "
                   f"{predictor.ckpt.get('run_name')}")

# ------------------------------------------------------------------- inputs --
st.markdown('<div class="sec-label">Inputs</div>', unsafe_allow_html=True)
col_img, col_txt = st.columns(2)
with col_img:
    st.markdown('<div class="card"><h3>Image modality</h3>'
                '<div class="sub">Optional · JPEG / PNG</div>',
                unsafe_allow_html=True)
    img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed")
    pil_img = Image.open(img_file) if img_file else None
    if pil_img:
        st.image(pil_img, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_txt:
    st.markdown('<div class="card"><h3>Text modality</h3>'
                '<div class="sub">Optional · tweet text</div>',
                unsafe_allow_html=True)
    text = st.text_area("Tweet text", height=180, label_visibility="collapsed",
                        placeholder="e.g. best day ever!! #sunshine")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------- condition -----
st.markdown('<div class="sec-label">Inference condition</div>',
            unsafe_allow_html=True)
use_image = pil_img is not None
use_text = bool(text and text.strip())
cond = st.radio(
    "Modality availability",
    ["Both image + text", "Text only — image missing", "Image only — text missing"],
    index=0 if (use_image and use_text) else (1 if use_text else 2),
    label_visibility="collapsed",
)

send_image = use_image and cond != "Text only — image missing"
send_text = use_text and cond != "Image only — text missing"

# ------------------------------------------------------------------ predict --
if st.button("Predict sentiment", type="primary"):
    if not send_image and not send_text:
        st.error("The selected condition requires at least one available "
                 "modality. Upload an image or enter text.")
    else:
        with st.spinner("Running inference …"):
            result = predictor.predict(
                image=pil_img if send_image else None,
                text=text if send_text else None,
            )

        probs = result["probabilities"]
        top_name = max(probs, key=probs.get)

        st.markdown('<div class="sec-label">Prediction</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="pred-card"><div class="cond">condition · '
            f'{result["condition"]}</div>'
            f'<div class="cls">{result["predicted_class"].capitalize()}</div>'
            f'<div class="cond" style="margin-top:10px">confidence · '
            f'{probs[result["predicted_class"]]:.1%}</div></div>',
            unsafe_allow_html=True,
        )

        tiles = "".join(
            f'<div class="metric-tile"><div class="v">{probs[n]:.1%}</div>'
            f'<div class="k">{n}</div></div>'
            for n in CLASS_NAMES
        )
        st.markdown(f'<div style="display:grid;grid-template-columns:repeat(3,1fr);'
                    f'gap:12px;margin-top:14px">{tiles}</div>',
                    unsafe_allow_html=True)

        st.markdown('<div class="sec-label">Class probabilities</div>',
                    unsafe_allow_html=True)
        bars = "".join(
            html_prob_bar(n, probs[n], top=(n == top_name))
            for n in CLASS_NAMES
        )
        st.markdown(f'<div class="card" style="padding:20px 24px">{bars}</div>',
                    unsafe_allow_html=True)

        # ------------------------------------------------- AFI gate explorer --
        if "importance_weights" in result:
            st.markdown('<div class="sec-label">AFI gate explorer</div>',
                        unsafe_allow_html=True)
            import numpy as np
            w = np.array(result["importance_weights"], dtype=float)
            img_w = w[: result["img_dim"]]
            txt_w = w[result["img_dim"]:]

            st.markdown(
                f'<div class="card"><div class="sub">Per-feature sigmoid gate '
                f'values A ∈ (0,1). Mean image-block gate '
                f'<strong>{img_w.mean():.3f}</strong> · mean text-block gate '
                f'<strong>{txt_w.mean():.3f}</strong>. Values near 1 pass the '
                f'feature through; near 0 suppress it.</div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:20px">'
                f'<div><div class="k" style="font-size:11px;letter-spacing:.14em;'
                f'text-transform:uppercase;color:var(--muted);margin-bottom:8px">'
                f'Image block · {result["img_dim"]} features</div>'
                f'{svg_hist(img_w.tolist(), "#2B211B")}</div>'
                f'<div><div class="k" style="font-size:11px;letter-spacing:.14em;'
                f'text-transform:uppercase;color:var(--muted);margin-bottom:8px">'
                f'Text block · {result["txt_dim"]} features</div>'
                f'{svg_hist(txt_w.tolist(), "#111111")}</div></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="card"><div class="sub">This checkpoint is the '
                'baseline model — concat + MLP with no adaptive gate, so there '
                'are no importance weights to visualize.</div></div>',
                unsafe_allow_html=True,
            )
