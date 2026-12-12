"""History page: every prediction made in this session."""

import pandas as pd
import streamlit as st

from utils.ui import LABEL_ICONS, page_header, stat_card

page_header("🕘 Prediction history", "Every prediction made since the app was opened.")

history = st.session_state.history
if len(history) == 0:
    st.info("No predictions yet. Go to the Detect page and check a fruit.")
    st.page_link("app_pages/detect.py", label="Go to Detect", icon="🔍")
    st.stop()

table = pd.DataFrame(history)
columns = st.columns(4)
stat_card(columns[0], "Total", len(table))
for column, label in zip(columns[1:], ["Unripe", "Semi-ripe", "Ripe"]):
    stat_card(column, f"{LABEL_ICONS[label]} {label}", int((table["Prediction"] == label).sum()))

st.write("")
with st.container(border=True):
    filter_labels = st.multiselect("Show only", ["Unripe", "Semi-ripe", "Ripe", "Unknown"],
                                   placeholder="All results")
    shown = table[table["Prediction"].isin(filter_labels)] if filter_labels else table
    st.dataframe(shown, width="stretch", hide_index=True)

    button_columns = st.columns([1, 1, 3])
    button_columns[0].download_button("⬇️ Download CSV", table.to_csv(index=False),
                                      file_name="prediction_history.csv", mime="text/csv",
                                      width="stretch")
    if button_columns[1].button("🗑️ Clear history", width="stretch"):
        st.session_state.history = []
        st.rerun()
st.caption("History is kept only while this browser tab is open. Download the CSV to keep it.")
