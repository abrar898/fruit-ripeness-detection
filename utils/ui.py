"""
utils/ui.py
-----------
Things every page of the Streamlit app shares: the 4 app colours, the CSS,
the saved values (session state) and small drawing helpers.
"""

import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from hardware import arduino_controller as arduino
from predict import CONFIDENCE_THRESHOLD, load_model

BASE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_IMAGE_SIDE = 1000     # big photos are made smaller so the app stays fast

# ---------------- The 4 app colours ----------------
FOREST = "#1B4332"    # sidebar, headings, text
LEAF = "#2D6A4F"      # buttons, "Unripe"
MANGO = "#F4A261"     # highlights, "Ripe"
CREAM = "#FBF7F0"     # page background

# How each result is shown. Semi-ripe = half green, half mango.
LABEL_BACKGROUND = {
    "Unripe": LEAF,
    "Semi-ripe": f"linear-gradient(120deg, {LEAF} 0%, {MANGO} 100%)",
    "Ripe": MANGO,
    "Unknown": "#6B7F75",
}
LABEL_TEXT_COLOR = {"Unripe": CREAM, "Semi-ripe": CREAM, "Ripe": FOREST, "Unknown": CREAM}
LABEL_ICONS = {"Unripe": "🟢", "Semi-ripe": "🟠", "Ripe": "🟡", "Unknown": "❔"}
LABEL_MEANING = {
    "Unripe": "Mostly green - not ready to eat yet.",
    "Semi-ripe": "Green mixed with its ripe colour - ripening, ready in a few days.",
    "Ripe": "No green left - fully yellow, orange, red, purple or black.",
    "Unknown": f"The model was less than {CONFIDENCE_THRESHOLD * 100:.0f}% sure, so it does not guess.",
}

CSS = f"""
<style>
.block-container {{padding-top: 1.5rem !important; max-width: 1250px;}}

/* ---- Hide Streamlit's top toolbar (Deploy / Share / menu) so nothing covers the page ---- */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{display: none !important;}}
[data-testid="stMain"] {{padding-top: 0 !important;}}
[data-testid="stSidebarHeader"] {{display: none !important;}}
h1, h2, h3 {{color: {FOREST};}}

/* ---- Sidebar always visible: no hide/show buttons ---- */
section[data-testid="stSidebar"] {{transform: none !important; visibility: visible !important;
    width: 270px !important; min-width: 270px !important; max-width: 270px !important;}}
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarResizeHandle"],
section[data-testid="stSidebar"] div[style*="col-resize"] {{display: none !important;}}

/* ---- Sidebar page links ---- */
[data-testid="stSidebarNav"] a {{border-radius: 10px; margin: 2px 0; padding: 6px 10px;}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{background: {MANGO} !important;}}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{color: {FOREST} !important; font-weight: 700;}}
[data-testid="stNavSectionHeader"] {{color: {MANGO} !important; letter-spacing: 0.06em;}}
.brand {{display: flex; align-items: center; gap: 10px; padding: 4px 4px 14px 4px;
         font-weight: 800; font-size: 1.15rem; color: {CREAM};}}
.brand .logo {{background: {MANGO}; color: {FOREST}; width: 38px; height: 38px; border-radius: 10px;
               display: flex; align-items: center; justify-content: center; font-size: 1.3rem;}}
.brand small {{display: block; font-weight: 400; font-size: 0.75rem; opacity: 0.75;}}

/* ---- Status tags (chips) ---- */
.tag {{display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.8rem;
       font-weight: 600; margin: 2px 4px 2px 0; white-space: nowrap;}}
.tag-leaf {{background: {LEAF}; color: {CREAM};}}
.tag-mango {{background: {MANGO}; color: {FOREST};}}
.tag-cream {{background: {CREAM}; color: {FOREST};}}
.tag-outline {{border: 1px solid rgba(251,247,240,0.45); color: {CREAM};}}
.side-box {{background: rgba(251,247,240,0.07); border-radius: 12px; padding: 10px 12px; margin-top: 8px;
            font-size: 0.85rem; color: {CREAM};}}
.side-box b {{color: {MANGO};}}

/* ---- Page header ---- */
.hero {{background: {FOREST}; border-radius: 18px; color: {CREAM}; margin-bottom: 18px;
        padding: clamp(16px, 3vw, 28px) clamp(16px, 3vw, 32px); border-left: 8px solid {MANGO};}}
.hero h1 {{color: {CREAM}; margin: 0; padding: 0; font-size: clamp(1.4rem, 4vw, 2.1rem); line-height: 1.2;}}
.hero p {{margin: 6px 0 0 0; font-size: clamp(0.9rem, 2vw, 1.02rem); opacity: 0.85;}}

/* ---- Cards ---- */
.stat {{background: white; border: 1px solid #E6DFD0; border-radius: 14px; padding: 14px 16px; height: 100%;}}
.stat .label {{font-size: 0.8rem; opacity: 0.7; text-transform: uppercase; letter-spacing: 0.05em;}}
.stat .value {{font-size: clamp(1.2rem, 2.4vw, 1.6rem); font-weight: 800; color: {FOREST};
               word-break: normal; overflow-wrap: normal; line-height: 1.25;}}
.stat .bar {{height: 4px; width: 40px; border-radius: 4px; background: {MANGO}; margin-top: 6px;}}
.step-title {{font-size: 1.1rem; font-weight: 700; margin-bottom: 4px; color: {FOREST};}}
.step-number {{display: inline-block; width: 28px; height: 28px; border-radius: 50%;
               background: {MANGO}; color: {FOREST}; text-align: center; line-height: 28px;
               margin-right: 8px; font-size: 0.95rem; font-weight: 800;}}
.result-card {{padding: 18px 22px; border-radius: 14px; margin-bottom: 12px;}}
.result-card h1 {{margin: 0; padding: 0; font-size: clamp(1.7rem, 5vw, 2.4rem);}}
.result-card p {{margin: 4px 0 0 0; font-size: 1.02rem;}}
.led-box {{text-align: center; padding: 6px;}}
.led {{width: clamp(44px, 8vw, 60px); height: clamp(44px, 8vw, 60px); border-radius: 50%;
       margin: 0 auto 8px auto; border: 3px solid {FOREST};}}

/* ---- Camera: hide Streamlit's "Learn how to allow access" link (own steps are shown) ---- */
[data-testid="stCameraInput"] a {{display: none !important;}}

/* ---- Tablets: a narrower sidebar ---- */
@media (max-width: 1024px) {{
  section[data-testid="stSidebar"] {{width: 230px !important; min-width: 230px !important;
      max-width: 230px !important;}}
  /* stat cards and quick links: two per row instead of four/five */
  [data-testid="stHorizontalBlock"]:has(.stat),
  [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) {{flex-wrap: wrap !important;}}
  [data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) > [data-testid="stColumn"] {{
      min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important;}}
}}

/* ---- Phones: the sidebar becomes a full-width menu ABOVE the page ---- */
@media (max-width: 700px) {{
  [data-testid="stAppViewContainer"] {{flex-direction: column !important; overflow-y: auto !important;}}
  section[data-testid="stSidebar"] {{position: relative !important; width: 100% !important;
      min-width: 100% !important; max-width: 100% !important; height: auto !important; z-index: auto !important;}}
  section[data-testid="stSidebar"] > div {{height: auto !important;}}
  [data-testid="stSidebarUserContent"] {{padding-top: 0.5rem !important; padding-bottom: 1rem !important;}}
  [data-testid="stMain"] {{position: relative !important; height: auto !important; overflow: visible !important;}}
  /* page links as two columns of tags */
  [data-testid="stSidebarNavItems"] {{display: grid !important; grid-template-columns: 1fr 1fr; gap: 4px;}}
  [data-testid="stNavSectionHeader"] {{grid-column: 1 / -1;}}
  [data-testid="stHorizontalBlock"] {{flex-wrap: wrap !important;}}
  /* stat cards and quick links: two per row instead of one */
  [data-testid="stHorizontalBlock"]:has(.stat) > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"]:has([data-testid="stPageLink"]) > [data-testid="stColumn"] {{
      min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important;}}
  .block-container {{padding: 1rem 0.8rem !important;}}
  .step-title {{font-size: 1rem;}}
}}
</style>
"""


# ===============================================================
# Saved values (Streamlit re-runs the page on every click)
# ===============================================================
def init_state():
    for name, start_value in [("connection", None), ("image", None), ("image_source", ""),
                              ("image_number", 0), ("box", None), ("result", None),
                              ("arduino_message", ""), ("history", []), ("use_arduino", True),
                              ("last_camera", None), ("last_upload", None)]:
        if name not in st.session_state:
            st.session_state[name] = start_value


@st.cache_resource
def get_model():
    """Load the trained model once and share it with every page."""
    return load_model()


# ===============================================================
# Small helpers
# ===============================================================
def decode_image(file_bytes):
    """Turn the bytes of a JPG/PNG file into an OpenCV (BGR) picture."""
    array = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def set_new_image(image, source_name):
    """Remember a new picture (made smaller if it is very big) and forget the old result."""
    if image is None:
        st.error("Could not read that picture.")
        return
    height, width = image.shape[:2]
    scale = MAX_IMAGE_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    st.session_state.image = image
    st.session_state.image_source = source_name
    st.session_state.image_number += 1      # a new number resets the selection box
    st.session_state.result = None


def get_device_type():
    """Guess phone / tablet / desktop from the browser's User-Agent text."""
    user_agent = st.context.headers.get("User-Agent", "")
    if re.search(r"Mobi|iPhone", user_agent):
        return "phone"
    if re.search(r"iPad|Tablet|Android", user_agent):
        return "tablet"
    return "desktop"


def arduino_connected():
    return arduino.is_connected(st.session_state.connection)


def describe_training_data(model_name):
    """One honest line about which images the model was trained on."""
    if "PRACTICE" in model_name:
        csv_path = os.path.join(BASE_FOLDER, "practice_web", "practice_data.csv")
        text = "Trained on {} labelled fruit images (colour features)."
    else:
        csv_path = os.path.join(BASE_FOLDER, "dataset", "collected_data.csv")
        text = "Trained on {} images from our own collected dataset."
    if not os.path.exists(csv_path):
        return ""
    return text.format(len(pd.read_csv(csv_path)))


def results_folder_for(model_name):
    """The practice model's graphs are in results/practice, the real ones in results/."""
    if "PRACTICE" in model_name:
        return os.path.join(BASE_FOLDER, "results", "practice")
    return os.path.join(BASE_FOLDER, "results")


def read_best_model_scores(model_name):
    """The best row of model_comparison.csv, or None if training was not run yet."""
    path = os.path.join(results_folder_for(model_name), "model_comparison.csv")
    if not os.path.exists(path):
        return None, None
    comparison = pd.read_csv(path)
    return comparison, comparison.sort_values("CV_F1_Mean", ascending=False).iloc[0]


# ===============================================================
# Drawing helpers
# ===============================================================
def page_header(title, text):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{text}</p></div>", unsafe_allow_html=True)


def stat_card(column, label, value):
    column.markdown(f"<div class='stat'><div class='label'>{label}</div>"
                    f"<div class='value'>{value}</div><div class='bar'></div></div>",
                    unsafe_allow_html=True)


def tag(text, style="leaf"):
    return f"<span class='tag tag-{style}'>{text}</span>"


def step_title(number, text):
    st.markdown(f"<div class='step-title'><span class='step-number'>{number}</span>{text}</div>",
                unsafe_allow_html=True)


def show_result_card(label, confidence):
    """A big coloured box with the prediction."""
    color = LABEL_TEXT_COLOR[label]
    st.markdown(
        f"<div class='result-card' style='background:{LABEL_BACKGROUND[label]}; color:{color}'>"
        f"<h1 style='color:{color}'>{LABEL_ICONS[label]} {label}</h1>"
        f"<p>Confidence: <b>{confidence * 100:.1f}%</b></p>"
        f"<p>{LABEL_MEANING[label]}</p></div>",
        unsafe_allow_html=True)


def show_probabilities(probabilities):
    """One bar per class showing how likely the model thinks it is."""
    for label in ["Unripe", "Semi-ripe", "Ripe"]:
        value = probabilities.get(label, 0.0)
        st.progress(value, text=f"{LABEL_ICONS[label]} {label}: {value * 100:.0f}%")


def show_leds(command):
    """Draw the two LEDs: lit when ON, dark when OFF (like the real green and red LEDs)."""
    green_on, red_on = arduino.COMMAND_TO_LEDS[command]
    columns = st.columns(2)
    for column, name, is_on, on_color in [(columns[0], "Green LED (D5)", green_on, "#3DDC84"),
                                          (columns[1], "Red LED (D6)", red_on, "#FF4D4D")]:
        color = on_color if is_on else "#2F3B35"
        glow = f"0 0 22px 6px {on_color}" if is_on else "none"
        column.markdown(
            f"<div class='led-box'><div class='led' style='background:{color}; box-shadow:{glow}'></div>"
            f"<b>{name}</b><br>{'ON' if is_on else 'OFF'}</div>",
            unsafe_allow_html=True)
