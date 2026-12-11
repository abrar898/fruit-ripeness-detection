"""
test_arduino.py
---------------
Test the Arduino Nano and LEDs WITHOUT the Machine Learning part.

Run it with:   python test_arduino.py
Then type R, S, U or O and press Enter to switch the LEDs. Type Q to quit.
"""

from hardware import arduino_controller as arduino


def main():
    ports = arduino.find_ports()
    if len(ports) == 0:
        print("No serial ports found. Plug in the Arduino Nano and try again.")
        return

    print("Available ports:")
    for number, (name, description) in enumerate(ports, start=1):
        print(f"  {number}. {name}  ({description})")

    choice = input("Choose the Arduino port number: ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(ports):
        print("Invalid choice.")
        return
    port_name = ports[int(choice) - 1][0]

    connection, message = arduino.connect(port_name)
    print(message)
    if connection is None:
        return

    print("\nType R (Ripe), S (Semi-ripe), U (Unripe) or O (Off). Q to quit.")
    while True:
        command = input("Command: ").strip().upper()
        if command == "Q":
            break
        success, reply = arduino.send_command(connection, command)
        print(f"  Expected: {arduino.describe_leds(command)}")
        print(f"  Arduino replied: {reply}" if success else f"  Problem: {reply}")

    arduino.disconnect(connection)
    print("Disconnected.")


if __name__ == "__main__":
    main()
