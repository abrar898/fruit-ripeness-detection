"""
app.py
------
STEP 3 of the project: the Streamlit application.

This file sets up the app and the sidebar menu. Each page is its own file in
the app_pages folder:

  Dashboard      overview: model scores, last result, session counts
  Detect         picture -> select the fruit -> prediction -> Arduino LEDs
  History        every prediction made in this session (CSV download)
  Evaluation     model comparison, confusion matrix, feature importance
  Arduino        connect to the Arduino Nano and test the LEDs
  How it works   the steps, the LED table and the labelling rule

Run it with:   streamlit run app.py
It works without the Arduino too (the prediction is just not sent).
"""

import streamlit as st

from utils.ui import CSS, arduino_connected, describe_training_data, get_model, init_state, tag

st.set_page_config(page_title="Fruit Ripeness Detector", page_icon="🍌", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
init_state()

model_data = get_model()
if model_data is None:
    st.error("No trained model found. Run  `python train_model.py`  first.")
    st.stop()

# ---------------- Sidebar menu (one link per page) ----------------
pages = {
    "Main": [
        st.Page("app_pages/dashboard.py", title="Dashboard", icon="🏠", default=True),
        st.Page("app_pages/detect.py", title="Detect", icon="🔍"),
        st.Page("app_pages/history.py", title="History", icon="🕘"),
    ],
    "Model & hardware": [
        st.Page("app_pages/evaluation.py", title="Evaluation", icon="📊"),
        st.Page("app_pages/arduino_page.py", title="Arduino", icon="🔌", url_path="arduino"),
        st.Page("app_pages/how_it_works.py", title="How it works", icon="ℹ️"),
    ],
}
current_page = st.navigation(pages, position="sidebar", expanded=True)

# ---------------- Sidebar status tags ----------------
with st.sidebar:
    if arduino_connected():
        arduino_tag = tag(f"🔌 {st.session_state.connection.port} connected", "leaf")
    else:
        arduino_tag = tag("🔌 Arduino offline", "outline")
    predictions = len(st.session_state.history)
    st.markdown(
        f"<div class='side-box'>"
        f"<b>Model</b><br>{model_data['model_name'].split(' (')[0]}<br>"
        f"<span style='opacity:0.7'>{describe_training_data(model_data['model_name'])}</span>"
        f"<div style='margin-top:8px'>{arduino_tag}"
        f"{tag(f'{predictions} prediction' + ('' if predictions == 1 else 's'), 'mango')}</div>"
        f"</div>",
        unsafe_allow_html=True)

current_page.run()
