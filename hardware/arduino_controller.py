"""
arduino_controller.py
---------------------
Talks to the Arduino Nano over the USB cable using PySerial.

Python sends ONE letter, the Arduino switches the LEDs and replies:
    "R" -> Ripe       -> Green ON,  Red OFF
    "S" -> Semi-ripe  -> Green ON,  Red ON
    "U" -> Unripe     -> Green OFF, Red ON
    "O" -> Off/Error  -> Green OFF, Red OFF

Every function catches errors and returns a message instead of crashing,
so the app keeps working even when the Arduino is not plugged in.
"""

import time

import serial
from serial.tools import list_ports

BAUD_RATE = 9600   # must be the same number as Serial.begin(9600) in the Arduino code

# Which letter to send for each prediction.
LABEL_TO_COMMAND = {"Ripe": "R", "Semi-ripe": "S", "Unripe": "U", "Unknown": "O"}

# What each letter does to the LEDs: (green_on, red_on)
COMMAND_TO_LEDS = {
    "R": (True, False),
    "S": (True, True),
    "U": (False, True),
    "O": (False, False),
}


def find_ports():
    """Return a list of (port_name, description), e.g. ("COM5", "USB-SERIAL CH340")."""
    ports = []
    for port in list_ports.comports():
        ports.append((port.device, port.description))
    return ports


def connect(port_name):
    """
    Open the serial port. Returns (connection, message).
    connection is None if it failed.
    """
    try:
        connection = serial.Serial(port_name, BAUD_RATE, timeout=2)
        # Opening the port RESETS the Arduino Nano. Wait for it to restart.
        time.sleep(2)
        connection.reset_input_buffer()   # throw away the "READY" startup text
        return connection, f"Connected to {port_name}"
    except (serial.SerialException, OSError) as error:
        return None, f"Could not connect to {port_name}: {error}"


def is_connected(connection):
    """True if we have an open connection."""
    return connection is not None and connection.is_open


def send_command(connection, command):
    """
    Send one letter (R, S, U or O) and read the Arduino's reply.
    Returns (success, message).
    """
    if not is_connected(connection):
        return False, "Arduino is not connected."
    if command not in COMMAND_TO_LEDS:
        return False, f"Unknown command: {command}"

    try:
        connection.reset_input_buffer()
        connection.write(command.encode())           # text -> bytes, then send
        reply = connection.readline().decode(errors="ignore").strip()
        if reply == "":
            return False, "No reply from Arduino (check the code is uploaded)."
        return True, reply
    except (serial.SerialException, OSError) as error:
        # This happens if the USB cable is pulled out.
        return False, f"Communication error (cable unplugged?): {error}"


def disconnect(connection):
    """Turn the LEDs off and close the port safely."""
    if is_connected(connection):
        try:
            connection.write(b"O")
            connection.close()
        except (serial.SerialException, OSError):
            pass   # the port is already gone, nothing more to do
    return None


def describe_leds(command):
    """A human-readable sentence describing the LEDs for a command."""
    green_on, red_on = COMMAND_TO_LEDS.get(command, (False, False))
    green_text = "ON" if green_on else "OFF"
    red_text = "ON" if red_on else "OFF"
    return f"Green LED {green_text}, Red LED {red_text}"
