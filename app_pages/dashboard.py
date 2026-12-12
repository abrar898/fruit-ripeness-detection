"""Dashboard page: an overview of the model, the session and the last result."""

import pandas as pd
import streamlit as st

from utils.ui import (LEAF, arduino_connected, describe_training_data,
                      get_model, page_header, read_best_model_scores, show_result_card, stat_card,
                      tag)

model_data = get_model()
page_header("🍌 Fruit Ripeness Detection",
            "Machine Learning on colour features, with the result shown on Arduino Nano LEDs.")

# ---------- Top numbers ----------
comparison, best = read_best_model_scores(model_data["model_name"])
history = pd.DataFrame(st.session_state.history)
columns = st.columns(4)
stat_card(columns[0], "Model", model_data["model_name"].split(" (")[0])
stat_card(columns[1], "Test accuracy", f"{best['Test_Accuracy'] * 100:.1f}%" if best is not None else "–")
stat_card(columns[2], "Predictions today", len(history))
stat_card(columns[3], "Arduino", "Connected" if arduino_connected() else "Offline")
st.write("")

left, right = st.columns([1.2, 1], gap="large")

# ---------- Last result ----------
with left, st.container(border=True):
    st.markdown("**Last result**")
    result = st.session_state.result
    if result is None:
        st.caption("No fruit checked yet.")
        st.page_link("app_pages/detect.py", label="Check a fruit now", icon="🔍")
    else:
        show_result_card(result["label"], result["confidence"])
        st.caption(st.session_state.image_source)

# ---------- Results this session ----------
with right, st.container(border=True):
    st.markdown("**Results this session**")
    if len(history) == 0:
        st.caption("The chart appears after your first prediction.")
    else:
        counts = (history["Prediction"].value_counts()
                  .reindex(["Unripe", "Semi-ripe", "Ripe", "Unknown"], fill_value=0))
        chart = pd.DataFrame({"Class": counts.index, "Predictions": counts.values})
        st.bar_chart(chart, x="Class", y="Predictions", color=LEAF, height=220)

# ---------- Quick links ----------
st.markdown("**Go to**")
link_columns = st.columns(5)
for column, (path, label, icon) in zip(link_columns, [
        ("app_pages/detect.py", "Detect", "🔍"), ("app_pages/history.py", "History", "🕘"),
        ("app_pages/evaluation.py", "Evaluation", "📊"), ("app_pages/arduino_page.py", "Arduino", "🔌"),
        ("app_pages/how_it_works.py", "How it works", "ℹ️")]):
    with column.container(border=True):
        st.page_link(path, label=label, icon=icon, width="stretch")

st.markdown(
    f"<div style='margin-top:10px'>{tag('Unripe = green', 'leaf')}{tag('Semi-ripe = green + ripe colour', 'cream')}"
    f"{tag('Ripe = no green left', 'mango')}</div>", unsafe_allow_html=True)
st.caption(describe_training_data(model_data["model_name"]))
