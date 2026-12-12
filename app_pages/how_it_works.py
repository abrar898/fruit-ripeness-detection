"""How it works page: the steps, the LED table and the labelling rule."""

import pandas as pd
import streamlit as st

from utils.ui import LABEL_BACKGROUND, LABEL_ICONS, LABEL_MEANING, LABEL_TEXT_COLOR, page_header

page_header("ℹ️ How it works", "From a picture to an LED in five steps.")

steps = [
    ("📷", "Picture", "Webcam photo, uploaded file, image link or test image."),
    ("✂️", "Select fruit", "You drag a box around the fruit. GrabCut then removes the "
                          "background left inside the box."),
    ("🎨", "Measure colour", "OpenCV measures RGB and HSV values and the % of green, yellow, "
                            "orange, red, purple and dark pixels."),
    ("🧠", "Predict", "The trained model (chosen from KNN, Decision Tree, Random Forest and "
                     "SVM) gives a probability for each class."),
    ("💡", "LEDs", "Python sends R / S / U / O over USB serial (9600 baud). The Arduino Nano "
                  "switches the LEDs and replies ACK."),
]
step_columns = st.columns(5)
for number, (column, (icon, title, text)) in enumerate(zip(step_columns, steps), start=1):
    with column.container(border=True):
        st.markdown(f"<div class='step-title'><span class='step-number'>{number}</span>{icon}</div>"
                    f"<b>{title}</b>", unsafe_allow_html=True)
        st.caption(text)

st.subheader("The three classes")
class_columns = st.columns(3)
for column, label in zip(class_columns, ["Unripe", "Semi-ripe", "Ripe"]):
    color = LABEL_TEXT_COLOR[label]
    column.markdown(
        f"<div class='result-card' style='background:{LABEL_BACKGROUND[label]}; color:{color}'>"
        f"<h3 style='color:{color}; margin:0'>{LABEL_ICONS[label]} {label}</h3>"
        f"<p>{LABEL_MEANING[label]}</p></div>", unsafe_allow_html=True)
st.write("**Labelling rule:** if there is green on the fruit it is not Ripe yet. "
         "No green left (fully yellow, orange, red, purple or black) = Ripe.")
st.caption("Works for fruits that change colour as they ripen (banana, tomato, strawberry, "
           "mango, cherry, blackberry, plum...). Fruits that stay green when ripe (lime, kiwi, "
           "green apple) cannot be judged by colour.")

st.subheader("LED meaning")
st.table(pd.DataFrame({
    "Prediction": ["Ripe", "Semi-ripe", "Unripe", "Unknown / error"],
    "Command": ["R", "S", "U", "O"],
    "Green LED (D5)": ["ON", "ON", "OFF", "OFF"],
    "Red LED (D6)": ["OFF", "ON", "ON", "OFF"],
}))
