"""Arduino page: connect to the Arduino Nano and test the LEDs."""

import pandas as pd
import streamlit as st

from hardware import arduino_controller as arduino
from utils.ui import arduino_connected, page_header, show_leds

page_header("🔌 Arduino Nano",
            "Connect over USB (9600 baud). The Detect page then switches the LEDs automatically.")

left, right = st.columns([1, 1], gap="large")

with left, st.container(border=True):
    st.markdown("**Connection**")
    st.session_state.use_arduino = st.toggle(
        "Send predictions to the Arduino", value=st.session_state.use_arduino,
        help="Switch off to test the Machine Learning part only.")

    ports = arduino.find_ports()
    if len(ports) == 0:
        st.info("No COM ports found. Plug in the Arduino Nano and click Refresh. "
                "(The Arduino only works when the app runs on your own laptop, "
                "not on the online version.)")
        selected_port = None
    else:
        port_names = [name for name, description in ports]
        selected_port = st.selectbox("COM port", port_names,
                                     format_func=lambda name: f"{name} - {dict(ports)[name]}")

    button_columns = st.columns(3)
    if button_columns[0].button("Connect", type="primary", disabled=selected_port is None,
                                width="stretch"):
        arduino.disconnect(st.session_state.connection)
        connection, message = arduino.connect(selected_port)
        st.session_state.connection = connection
        st.session_state.arduino_message = message
        st.rerun()
    if button_columns[1].button("Disconnect", width="stretch"):
        st.session_state.connection = arduino.disconnect(st.session_state.connection)
        st.session_state.arduino_message = "Disconnected."
        st.rerun()
    if button_columns[2].button("Refresh", width="stretch"):
        st.rerun()

    if arduino_connected():
        st.success(f"Status: CONNECTED ({st.session_state.connection.port})")
    else:
        st.warning("Status: NOT CONNECTED")
    if st.session_state.arduino_message:
        st.caption(st.session_state.arduino_message)

with right, st.container(border=True):
    st.markdown("**Manual LED test**")
    st.caption("Send a command by hand to check the wiring.")
    command = st.segmented_control("Command", ["R", "S", "U", "O"], default="R",
                                   format_func=lambda c: {"R": "R  Ripe", "S": "S  Semi-ripe",
                                                          "U": "U  Unripe", "O": "O  Off"}[c],
                                   label_visibility="collapsed")
    command = command or "O"
    show_leds(command)
    if st.button(f"Send '{command}' to Arduino", width="stretch",
                 disabled=not arduino_connected()):
        success, reply = arduino.send_command(st.session_state.connection, command)
        st.session_state.arduino_message = reply
        st.rerun()

with st.container(border=True):
    st.markdown("**Wiring and commands**")
    wiring_left, wiring_right = st.columns(2, gap="large")
    wiring_left.table(pd.DataFrame({
        "Part": ["Green LED (+)", "Red LED (+)", "Both LEDs (-)", "Resistors"],
        "Arduino Nano": ["D5 through 220 Ω", "D6 through 220 Ω", "GND", "220 Ω, one per LED"],
    }))
    wiring_right.table(pd.DataFrame({
        "Command": ["R", "S", "U", "O"],
        "Meaning": ["Ripe", "Semi-ripe", "Unripe", "Unknown / off"],
        "Green": ["ON", "ON", "OFF", "OFF"],
        "Red": ["OFF", "ON", "ON", "OFF"],
    }))
    st.caption("The Arduino replies ACK after every command. Upload arduino/fruit_ripeness/fruit_ripeness.ino first.")
