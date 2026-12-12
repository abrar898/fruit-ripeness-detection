"""
app.py
------
STEP 3 of the project: the Streamlit application.

  1. Get a fruit picture: webcam, upload, image link, or a test image
  2. Drag the box so it covers ONLY the fruit
  3. Click "Detect Ripeness" -> prediction, probability of every class, LEDs
  4. The prediction is sent to the Arduino Nano, which switches the LEDs

Run it with:   streamlit run app.py
It works without the Arduino too (the prediction is just not sent).
"""

import glob
import os
import re
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

from hardware import arduino_controller as arduino
from predict import CONFIDENCE_THRESHOLD, get_class_probabilities, load_model, predict_ripeness
from utils.camera import capture_one_frame
from utils.image_processing import get_roi_box, make_fruit_preview
from utils.web_image import load_image_from_url

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
TEST_IMAGE_FOLDER = os.path.join(BASE_FOLDER, "test_images")
MAX_IMAGE_SIDE = 1000     # big photos are made smaller so the app stays fast
# Size of the "select the fruit" picture on the screen, for each kind of device.
CROPPER_SIZE = {"phone": (300, 380), "tablet": (440, 440), "desktop": (440, 460)}

# Colour used for each result on the screen.
LABEL_COLORS = {"Unripe": "#2e7d32", "Semi-ripe": "#e07b00", "Ripe": "#f5c400", "Unknown": "#6b6b6b"}
LABEL_ICONS = {"Unripe": "🟢", "Semi-ripe": "🟠", "Ripe": "🟡", "Unknown": "❔"}
LABEL_MEANING = {
    "Unripe": "Mostly green - not ready to eat yet.",
    "Semi-ripe": "Green mixed with its ripe colour - ripening, ready in a few days.",
    "Ripe": "No green left - fully yellow, orange, red, purple or black.",
    "Unknown": f"The model was less than {CONFIDENCE_THRESHOLD * 100:.0f}% sure, so it does not guess.",
}

st.set_page_config(page_title="Fruit Ripeness Detector", page_icon="🍌", layout="wide",
                   initial_sidebar_state="expanded")

# CSS: the page header, the result card, the LEDs, an always-visible sidebar,
# and smaller sizes on phones (the @media parts).
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}

/* ---- Sidebar always visible: no hide/show buttons ---- */
section[data-testid="stSidebar"] {transform: none !important; visibility: visible !important;
    width: 290px !important; min-width: 290px !important; max-width: 290px !important;}
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarResizeHandle"],
section[data-testid="stSidebar"] div[style*="col-resize"] {display: none !important;}

/* ---- Tablets: a narrower sidebar ---- */
@media (max-width: 1024px) {
  section[data-testid="stSidebar"] {width: 240px !important; min-width: 240px !important;
      max-width: 240px !important;}
}

/* ---- Phones: the sidebar becomes a full-width panel ABOVE the app ---- */
@media (max-width: 700px) {
  [data-testid="stAppViewContainer"] {flex-direction: column !important;}
  section[data-testid="stSidebar"] {position: relative !important; width: 100% !important;
      min-width: 100% !important; max-width: 100% !important; height: auto !important;
      border-bottom: 1px solid rgba(128,128,128,0.3);}
  section[data-testid="stSidebar"] > div {height: auto !important;}
  [data-testid="stSidebarUserContent"] {padding-top: 1rem !important; padding-bottom: 1rem !important;}
  /* On phones Streamlit puts the main page on top of the sidebar; make the page
     one scrolling column instead: sidebar first, then the app. */
  [data-testid="stAppViewContainer"] {overflow-y: auto !important;}
  [data-testid="stMain"] {position: relative !important; height: auto !important; overflow: visible !important;}
  section[data-testid="stSidebar"] {z-index: auto !important;}
  /* Keep sidebar buttons side by side (Connect | Disconnect, R S U O) */
  [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: 0.5rem !important;}
  [data-testid="stSidebar"] [data-testid="stColumn"] {min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;}
  .block-container {padding: 1rem 0.8rem !important;}
}

.hero {background: linear-gradient(120deg, #1b5e20 0%, #7cb342 45%, #fbc02d 75%, #ef6c00 100%);
       border-radius: 18px; padding: clamp(16px, 3vw, 26px) clamp(16px, 3vw, 30px);
       color: white; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: clamp(1.5rem, 4vw, 2.3rem); line-height: 1.2;}
.hero p {margin: 6px 0 0 0; font-size: clamp(0.9rem, 2vw, 1.05rem); opacity: 0.95;}
.pipeline {display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px;}
.pipeline span {background: rgba(0,0,0,0.25); padding: 4px 12px; border-radius: 20px; font-size: 0.9rem;}
.step-title {font-size: 1.15rem; font-weight: 700; margin-bottom: 4px;}
.step-number {display: inline-block; width: 28px; height: 28px; border-radius: 50%;
              background: #2e7d32; color: white; text-align: center; line-height: 28px;
              margin-right: 8px; font-size: 0.95rem;}
.result-card {padding: 18px 22px; border-radius: 14px; margin-bottom: 12px;}
.result-card h1 {margin: 0; padding: 0; font-size: clamp(1.8rem, 5vw, 2.5rem);}
.result-card p {margin: 4px 0 0 0; font-size: 1.05rem;}
.led-box {text-align: center; padding: 6px;}
.led {width: clamp(44px, 8vw, 62px); height: clamp(44px, 8vw, 62px); border-radius: 50%;
      margin: 0 auto 8px auto; border: 3px solid #222;}
@media (max-width: 700px) {
  .pipeline span {font-size: 0.78rem; padding: 3px 9px;}
  .step-title {font-size: 1.05rem;}
}
</style>
""", unsafe_allow_html=True)


# ===============================================================
# Small helper functions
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


def step_title(number, text):
    st.markdown(f"<div class='step-title'><span class='step-number'>{number}</span>{text}</div>",
                unsafe_allow_html=True)


def show_result_card(label, confidence):
    """A big coloured box with the prediction."""
    text_color = "#222" if label == "Ripe" else "white"
    st.markdown(
        f"<div class='result-card' style='background:{LABEL_COLORS[label]}; color:{text_color}'>"
        f"<h1 style='color:{text_color}'>{LABEL_ICONS[label]} {label}</h1>"
        f"<p>Confidence: <b>{confidence * 100:.1f}%</b></p>"
        f"<p>{LABEL_MEANING[label]}</p></div>",
        unsafe_allow_html=True)


def show_probabilities(probabilities):
    """One bar per class showing how likely the model thinks it is."""
    for label in ["Unripe", "Semi-ripe", "Ripe"]:
        value = probabilities.get(label, 0.0)
        st.progress(value, text=f"{LABEL_ICONS[label]} {label}: {value * 100:.0f}%")


def show_leds(command):
    """Draw the two LEDs: bright when ON, dark when OFF."""
    green_on, red_on = arduino.COMMAND_TO_LEDS[command]
    columns = st.columns(2)
    for column, name, is_on, on_color in [(columns[0], "Green LED (D5)", green_on, "#00e05a"),
                                          (columns[1], "Red LED (D6)", red_on, "#ff2a2a")]:
        color = on_color if is_on else "#3a3a3a"
        glow = f"0 0 25px 8px {on_color}" if is_on else "none"
        column.markdown(
            f"<div class='led-box'><div class='led' style='background:{color}; box-shadow:{glow}'></div>"
            f"<b>{name}</b><br>{'ON' if is_on else 'OFF'}</div>",
            unsafe_allow_html=True)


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


# ===============================================================
# Remember values between clicks (Streamlit re-runs this file on every click)
# ===============================================================
for name, start_value in [("connection", None), ("image", None), ("image_source", ""),
                          ("image_number", 0), ("box", None), ("result", None),
                          ("arduino_message", ""), ("history", []),
                          ("last_camera", None), ("last_upload", None)]:
    if name not in st.session_state:
        st.session_state[name] = start_value

model_data = load_model()
if model_data is None:
    st.error("No trained model found. Run  `python train_model.py`  first.")
    st.stop()

# ===============================================================
# SIDEBAR: Arduino Nano connection + model information
# ===============================================================
with st.sidebar:
    st.header("🔌 Arduino Nano")
    use_arduino = st.toggle("Send predictions to Arduino", value=True,
                            help="Switch off to test the Machine Learning part only.")

    ports = arduino.find_ports()
    if len(ports) == 0:
        st.info("No COM ports found. Plug in the Arduino Nano and press R to refresh. "
                "(The Arduino only works when the app runs on your own laptop, "
                "not on the online version.)")
        selected_port = None
    else:
        port_names = [name for name, description in ports]
        selected_port = st.selectbox("COM port", port_names,
                                     format_func=lambda name: f"{name} - {dict(ports)[name]}")

    column_a, column_b = st.columns(2)
    if column_a.button("Connect", disabled=selected_port is None, width="stretch"):
        arduino.disconnect(st.session_state.connection)
        connection, message = arduino.connect(selected_port)
        st.session_state.connection = connection
        st.session_state.arduino_message = message
    if column_b.button("Disconnect", width="stretch"):
        st.session_state.connection = arduino.disconnect(st.session_state.connection)
        st.session_state.arduino_message = "Disconnected."

    if arduino.is_connected(st.session_state.connection):
        st.success(f"Status: CONNECTED ({st.session_state.connection.port})")
    else:
        st.warning("Status: NOT CONNECTED")
    if st.session_state.arduino_message:
        st.caption(st.session_state.arduino_message)

    st.subheader("Manual LED test")
    test_columns = st.columns(4)
    for column, command in zip(test_columns, ["R", "S", "U", "O"]):
        if column.button(command, help=arduino.describe_leds(command), width="stretch"):
            success, reply = arduino.send_command(st.session_state.connection, command)
            st.session_state.arduino_message = reply
            st.rerun()

    st.divider()
    st.subheader("🧠 Model")
    st.write(f"**{model_data['model_name'].split(' (')[0]}**")
    st.caption(describe_training_data(model_data["model_name"]))

# ===============================================================
# PAGE HEADER
# ===============================================================
st.markdown("""
<div class='hero'>
  <h1>🍌 Fruit Ripeness Detection</h1>
  <p>Machine Learning on colour features, with the result shown on Arduino Nano LEDs.</p>
  <div class='pipeline'>
    <span>📷 Picture</span><span>✂️ Select fruit</span><span>🎨 Colour features</span>
    <span>🧠 ML model</span><span>💡 Arduino LEDs</span>
  </div>
</div>
""", unsafe_allow_html=True)

detect_tab, evaluation_tab, how_tab = st.tabs(["🔍 Detect", "📊 Model evaluation", "ℹ️ How it works"])

# ---------------------------------------------------------------
# TAB 1: DETECT
# ---------------------------------------------------------------
with detect_tab:
    # ---------- STEP 1: get a picture ----------
    with st.container(border=True):
        step_title(1, "Choose a picture")
        source = st.segmented_control(
            "Picture source", ["📷 Webcam", "📁 Upload", "🔗 Image link", "🧪 Test images"],
            default="📷 Webcam", label_visibility="collapsed")

        if source == "📷 Webcam":
            photo = st.camera_input("Hold the fruit in front of the webcam, then click Take Photo")
            # Only use a photo once (when it is new).
            if photo is not None and photo.file_id != st.session_state.last_camera:
                st.session_state.last_camera = photo.file_id
                set_new_image(decode_image(photo.getvalue()), "Webcam")
            with st.expander("Webcam not showing? Capture with OpenCV instead (laptop only)"):
                camera_index = st.number_input("Camera number (0 = built-in webcam)",
                                               min_value=0, max_value=5, value=0)
                if st.button("Capture image with OpenCV"):
                    frame = capture_one_frame(int(camera_index))
                    if frame is None:
                        st.error("Could not open the webcam. Close other apps using it. "
                                 "(This option does not work on the online version.)")
                    else:
                        set_new_image(frame, "OpenCV webcam")

        elif source == "📁 Upload":
            uploaded = st.file_uploader("Upload a fruit photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
            if uploaded is not None and uploaded.file_id != st.session_state.last_upload:
                st.session_state.last_upload = uploaded.file_id
                set_new_image(decode_image(uploaded.getvalue()), f"Upload: {uploaded.name}")

        elif source == "🔗 Image link":
            with st.form("link_form", border=False):
                link_columns = st.columns([5, 1], vertical_alignment="bottom")
                url = link_columns[0].text_input(
                    "Paste an image link",
                    placeholder="https://example.com/banana.jpg",
                    help="On any website or Google Images: right-click the picture and choose "
                         "'Copy image address'.")
                load_clicked = link_columns[1].form_submit_button("Load image", width="stretch")
            if load_clicked:
                with st.spinner("Downloading the picture..."):
                    image, message = load_image_from_url(url)
                if image is None:
                    st.error(message)
                else:
                    set_new_image(image, "Image link")
                    st.success("Picture loaded.")

        elif source == "🧪 Test images":
            sample_paths = sorted(glob.glob(os.path.join(TEST_IMAGE_FOLDER, "*", "*.*")))
            if len(sample_paths) == 0:
                st.info("No test images found in the test_images folder.")
            else:
                # Show as "1_Unripe / tomato_F020.jpg" (folder name = correct answer)
                names = {os.path.relpath(path, TEST_IMAGE_FOLDER).replace(os.sep, " / "): path
                         for path in sample_paths}
                test_columns = st.columns([5, 1], vertical_alignment="bottom")
                chosen = test_columns[0].selectbox("Choose a test image (folder name = correct answer)",
                                                   list(names.keys()))
                if test_columns[1].button("Use image", width="stretch"):
                    set_new_image(cv2.imread(names[chosen]), f"Test image: {chosen}")

    if st.session_state.image is None:
        st.info("👆 Take, upload or link a fruit picture to start.")
    else:
        device = get_device_type()
        if device == "desktop":
            left, right = st.columns([1.15, 1], gap="large")     # side by side
        else:
            left, right = st.container(), st.container()        # one under the other
        cropper_max_width, cropper_max_height = CROPPER_SIZE[device]

        # ---------- STEP 2: select the fruit ----------
        with left, st.container(border=True):
            step_title(2, "Select the fruit")
            st.caption("Drag the box and its corners so it covers **only the fruit**. "
                       "Everything outside the box is ignored.")
            image = st.session_state.image
            height, width = image.shape[:2]
            # Show a smaller copy that fits in this column; the box is converted
            # back to the full-size picture afterwards (divide by "scale").
            scale = min(cropper_max_width / width, cropper_max_height / height, 1.0)
            small = cv2.resize(image, (int(width * scale), int(height * scale)))
            x1, y1, x2, y2 = get_roi_box(small)      # start with the centre box
            pil_image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            rect = st_cropper(pil_image, realtime_update=True, box_color="#00e05a",
                              default_coords=(x1, x2, y1, y2), return_type="box",
                              should_resize_image=False,
                              key=f"cropper_{st.session_state.image_number}")
            box = (int(rect["left"] / scale), int(rect["top"] / scale),
                   int((rect["left"] + rect["width"]) / scale),
                   int((rect["top"] + rect["height"]) / scale))
            if box != st.session_state.box:
                st.session_state.box = box
                st.session_state.result = None       # the box moved: old result is no longer valid
            st.caption(f"{st.session_state.image_source}  •  box {box[2] - box[0]} x {box[3] - box[1]} px "
                       f"of {width} x {height}")

        # ---------- STEP 3: detect ----------
        with right, st.container(border=True):
            step_title(3, "Detect ripeness")
            if st.button("🔍 Detect Ripeness", type="primary", width="stretch"):
                box = st.session_state.box
                label, confidence, features = predict_ripeness(image, model_data, box)
                probabilities = get_class_probabilities(features, model_data)
                command = arduino.LABEL_TO_COMMAND[label]

                # Send the result to the Arduino (only if wanted and connected).
                if not use_arduino:
                    arduino_status = "Arduino sending is switched off (ML test mode)."
                elif not arduino.is_connected(st.session_state.connection):
                    arduino_status = "Arduino not connected - prediction not sent."
                else:
                    success, reply = arduino.send_command(st.session_state.connection, command)
                    if success:
                        arduino_status = f"Sent '{command}'. Arduino replied: {reply}"
                    else:
                        arduino_status = f"Sending failed: {reply}"
                        # The cable was probably unplugged: forget the old connection.
                        st.session_state.connection = arduino.disconnect(st.session_state.connection)

                st.session_state.result = {
                    "label": label, "confidence": confidence, "features": features,
                    "probabilities": probabilities, "command": command,
                    "arduino_status": arduino_status, "preview": make_fruit_preview(image, box),
                }
                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Source": st.session_state.image_source,
                    "Prediction": label,
                    "Confidence": f"{confidence * 100:.0f}%",
                    "Command": command,
                })

            result = st.session_state.result
            if result is None:
                st.info("Adjust the box on the left, then click **Detect Ripeness**.")
            else:
                show_result_card(result["label"], result["confidence"])
                show_probabilities(result["probabilities"])
                st.markdown("**Arduino LEDs**")
                show_leds(result["command"])
                st.caption(f"Command: **{result['command']}**  -  {result['arduino_status']}")

        # ---------- What the model saw ----------
        result = st.session_state.result
        if result is not None:
            with st.container(border=True):
                st.markdown("**👁️ What the model saw**")
                see_columns = st.columns([1, 2], gap="large")
                see_columns[0].image(cv2.cvtColor(result["preview"], cv2.COLOR_BGR2RGB),
                                     caption="Inside your box: the fruit kept by GrabCut "
                                             "(green outline), background darkened.")
                with see_columns[1]:
                    important = ["Green_Percent", "Yellow_Percent", "Orange_Percent",
                                 "Red_Percent", "Purple_Percent", "Dark_Percent"]
                    metric_columns = st.columns(3)
                    for i, name in enumerate(important):
                        metric_columns[i % 3].metric(name.replace("_Percent", " %"),
                                                     f"{result['features'][name]:.0f}")
                    with st.expander("All colour features measured"):
                        st.dataframe(pd.DataFrame([result["features"]]).T.rename(columns={0: "Value"}),
                                     width="stretch")

    # ---------- Prediction history ----------
    if st.session_state.history:
        with st.container(border=True):
            st.markdown("**🕘 Prediction history (this session)**")
            history_table = pd.DataFrame(st.session_state.history)
            st.dataframe(history_table, width="stretch", hide_index=True)
            history_columns = st.columns([1, 1, 4])
            history_columns[0].download_button("Download CSV", history_table.to_csv(index=False),
                                               file_name="prediction_history.csv", mime="text/csv")
            if history_columns[1].button("Clear history"):
                st.session_state.history = []
                st.rerun()

# ---------------------------------------------------------------
# TAB 2: MODEL EVALUATION (the real results from train_model.py)
# ---------------------------------------------------------------
with evaluation_tab:
    folder = results_folder_for(model_data["model_name"])
    st.subheader("How well does the model work?")
    st.caption(f"These are the actual results saved by train_model.py in "
               f"`{os.path.relpath(folder, BASE_FOLDER)}`. Test scores come from fruits the "
               "model never saw during training.")

    comparison_path = os.path.join(folder, "model_comparison.csv")
    if not os.path.exists(comparison_path):
        st.info("No results yet. Run  `python train_model.py`  to create them.")
    else:
        comparison = pd.read_csv(comparison_path)
        best = comparison.sort_values("CV_F1_Mean", ascending=False).iloc[0]
        metric_columns = st.columns(4)
        metric_columns[0].metric("Best model", best["Model"])
        metric_columns[1].metric("Test accuracy", f"{best['Test_Accuracy'] * 100:.1f}%")
        metric_columns[2].metric("Test F1 (macro)", f"{best['Test_F1']:.2f}")
        metric_columns[3].metric("Cross-validation F1", f"{best['CV_F1_Mean']:.2f}")

        st.write("**All four algorithms compared**")
        st.dataframe(comparison, width="stretch", hide_index=True)

        graphs = [("6_model_comparison.png", "Model comparison"),
                  ("7_confusion_matrix.png", "Confusion matrix (best model, test set)"),
                  ("8_feature_importance.png", "Which features matter most"),
                  ("1_class_distribution.png", "Samples per class")]
        graph_columns = st.columns(2)
        for i, (file_name, title) in enumerate(graphs):
            path = os.path.join(folder, file_name)
            if os.path.exists(path):
                graph_columns[i % 2].image(path, caption=title, width="stretch")

        summary_path = os.path.join(folder, "results_summary.md")
        if os.path.exists(summary_path):
            with st.expander("Full results summary (classification report, warnings)"):
                st.markdown(open(summary_path, encoding="utf-8").read())

# ---------------------------------------------------------------
# TAB 3: HOW IT WORKS
# ---------------------------------------------------------------
with how_tab:
    st.subheader("How the system works")
    steps = [
        ("📷 1. Picture", "Webcam photo, uploaded file, image link or test image."),
        ("✂️ 2. Select fruit", "You drag a box around the fruit. GrabCut then removes the "
                               "background left inside the box."),
        ("🎨 3. Measure colour", "OpenCV measures RGB and HSV values and the % of green, yellow, "
                                "orange, red, purple and dark pixels."),
        ("🧠 4. Predict", "The trained model (chosen from KNN, Decision Tree, Random Forest and "
                         "SVM) gives a probability for each class."),
        ("💡 5. LEDs", "Python sends R / S / U / O over USB serial (9600 baud). The Arduino Nano "
                      "switches the LEDs and replies ACK."),
    ]
    step_columns = st.columns(5)
    for column, (title, text) in zip(step_columns, steps):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    st.write("**LED meaning**")
    st.table(pd.DataFrame({
        "Prediction": ["Ripe", "Semi-ripe", "Unripe", "Unknown / error"],
        "Command": ["R", "S", "U", "O"],
        "Green LED (D5)": ["ON", "ON", "OFF", "OFF"],
        "Red LED (D6)": ["OFF", "ON", "ON", "OFF"],
    }))
    st.write("**Labelling rule:** if there is green on the fruit it is not Ripe yet. "
             "No green left (fully yellow, orange, red, purple or black) = Ripe.")
    st.caption("Works for fruits that change colour as they ripen (banana, tomato, strawberry, "
               "mango, cherry, blackberry, plum...). Fruits that stay green when ripe (lime, kiwi, "
               "green apple) cannot be judged by colour.")
