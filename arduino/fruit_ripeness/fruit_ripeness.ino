/*
  fruit_ripeness.ino  -  Arduino Nano
  -----------------------------------
  Receives ONE letter from Python over USB serial (9600 baud)
  and switches two LEDs:

    'R' = Ripe       -> Green ON,  Red OFF
    'S' = Semi-ripe  -> Green ON,  Red ON
    'U' = Unripe     -> Green OFF, Red ON
    'O' = Off/Error  -> Green OFF, Red OFF

  After every command it sends back an acknowledgement (ACK) line.

  Wiring:
    D5  -> 220 ohm resistor -> Green LED long leg (+, anode)
    D6  -> 220 ohm resistor -> Red LED long leg (+, anode)
    Both LED short legs (-, cathode) -> GND
*/

const int GREEN_LED_PIN = 5;   // green LED on digital pin D5
const int RED_LED_PIN = 6;     // red LED on digital pin D6

void setup() {
  // Make both LED pins outputs.
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);

  // Start with both LEDs OFF.
  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(RED_LED_PIN, LOW);

  // Start serial communication at 9600 baud (same as in Python).
  Serial.begin(9600);
  Serial.println("READY");
}

void loop() {
  // Only do something when a character has arrived from Python.
  if (Serial.available() > 0) {
    char command = Serial.read();   // read one character

    // Ignore "Enter" characters sent by the Serial Monitor.
    if (command == '\n' || command == '\r' || command == ' ') {
      return;
    }

    if (command == 'R') {            // Ripe
      digitalWrite(GREEN_LED_PIN, HIGH);
      digitalWrite(RED_LED_PIN, LOW);
      Serial.println("ACK:R Ripe - Green ON, Red OFF");
    }
    else if (command == 'S') {       // Semi-ripe
      digitalWrite(GREEN_LED_PIN, HIGH);
      digitalWrite(RED_LED_PIN, HIGH);
      Serial.println("ACK:S Semi-ripe - Green ON, Red ON");
    }
    else if (command == 'U') {       // Unripe
      digitalWrite(GREEN_LED_PIN, LOW);
      digitalWrite(RED_LED_PIN, HIGH);
      Serial.println("ACK:U Unripe - Green OFF, Red ON");
    }
    else if (command == 'O') {       // Off / error / unknown
      digitalWrite(GREEN_LED_PIN, LOW);
      digitalWrite(RED_LED_PIN, LOW);
      Serial.println("ACK:O Off - Green OFF, Red OFF");
    }
    else {                           // any other letter is an error
      digitalWrite(GREEN_LED_PIN, LOW);
      digitalWrite(RED_LED_PIN, LOW);
      Serial.print("ERR: unknown command '");
      Serial.print(command);
      Serial.println("' - both LEDs OFF");
    }
  }
}
