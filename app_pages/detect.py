"""Detect page: picture -> select the fruit -> prediction -> Arduino LEDs."""

import glob
import os
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

from hardware import arduino_controller as arduino
from predict import get_class_probabilities, predict_ripeness
from utils.camera import capture_one_frame
from utils.image_processing import get_roi_box, make_fruit_preview
from utils.ui import (BASE_FOLDER, MANGO, arduino_connected, decode_image, get_device_type,
                      get_model, page_header, set_new_image, show_leds, show_probabilities,
                      show_result_card, step_title)
from utils.web_image import load_image_from_url

TEST_IMAGE_FOLDER = os.path.join(BASE_FOLDER, "test_images")
# Size of the "select the fruit" picture on the screen, for each kind of device.
CROPPER_SIZE = {"phone": (300, 380), "tablet": (440, 440), "desktop": (440, 460)}

model_data = get_model()
page_header("🔍 Detect ripeness", "Choose a picture, put the box around the fruit, then detect.")

# ---------- STEP 1: get a picture ----------
with st.container(border=True):
    step_title(1, "Choose a picture")
    source = st.segmented_control(
        "Picture source", ["📷 Webcam", "📁 Upload", "🔗 Image link", "🧪 Test images"],
        default="📷 Webcam", label_visibility="collapsed")

    if source == "📷 Webcam":
        if get_device_type() == "desktop":
            camera_column, tips_column = st.columns([3, 2], gap="large")
        else:
            camera_column, tips_column = st.container(), st.container()
        photo = camera_column.camera_input("Hold the fruit in front of the webcam, then click Take Photo",
                                           width=460 if get_device_type() == "desktop" else "stretch")
        with tips_column:
            st.markdown("**Camera not showing?**")
            st.markdown("1. Click the 🔒 lock icon on the left of the web address.\n"
                        "2. Set **Camera** to **Allow**.\n"
                        "3. Reload the page.")
            st.caption("Tip: use a plain background and good light, and fill the picture with the fruit.")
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
                "Paste an image link", placeholder="https://example.com/banana.jpg",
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
        sample_paths = [path for path in sample_paths if path.lower().endswith((".jpg", ".jpeg", ".png"))
                        and "results_sheet" not in path]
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
    st.stop()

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
    # Show a smaller copy that fits on the screen; the box is converted
    # back to the full-size picture afterwards (divide by "scale").
    scale = min(cropper_max_width / width, cropper_max_height / height, 1.0)
    small = cv2.resize(image, (int(width * scale), int(height * scale)))
    x1, y1, x2, y2 = get_roi_box(small)      # start with the centre box
    pil_image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    rect = st_cropper(pil_image, realtime_update=True, box_color=MANGO,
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
        if not st.session_state.use_arduino:
            arduino_status = "Arduino sending is switched off (ML test mode)."
        elif not arduino_connected():
            arduino_status = "Arduino not connected - prediction not sent (see the Arduino page)."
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
        st.rerun()     # redraw, so the sidebar count and the dashboard update too

    result = st.session_state.result
    if result is None:
        st.info("Adjust the box, then click **Detect Ripeness**.")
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
