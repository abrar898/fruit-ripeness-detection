/*
  led_test.ino
  ------------
  Simple hardware test: checks the breadboard wiring WITHOUT Python or the ML part.

  Wiring (same as the main project):
    D5  -> 220 ohm resistor -> Green LED long leg (+)
    D6  -> 220 ohm resistor -> Red LED long leg (+)
    Both LED short legs (-) -> GND

  What you should see (it repeats forever):
    1. Green ON  for 1 second
    2. Red   ON  for 1 second
    3. Both  ON  for 1 second
    4. Both  OFF for 1 second
    5. The Nano's own LED (pin 13, on the board) blinks 3 times = "loop finished"

  Open Tools > Serial Monitor (9600 baud) to read what the board is doing.
*/

const int GREEN_LED = 5;
const int RED_LED = 6;
const int BOARD_LED = 13;   // the small LED soldered on the Nano

void setup() {
  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(BOARD_LED, OUTPUT);
  Serial.begin(9600);
  Serial.println("LED test started");
}

void loop() {
  Serial.println("Green ON");
  digitalWrite(GREEN_LED, HIGH);
  digitalWrite(RED_LED, LOW);
  delay(1000);

  Serial.println("Red ON");
  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, HIGH);
  delay(1000);

  Serial.println("Both ON");
  digitalWrite(GREEN_LED, HIGH);
  digitalWrite(RED_LED, HIGH);
  delay(1000);

  Serial.println("Both OFF");
  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, LOW);
  delay(1000);

  // Blink the on-board LED 3 times: shows the code is running even if
  // the breadboard LEDs are wired wrong.
  for (int i = 0; i < 3; i++) {
    digitalWrite(BOARD_LED, HIGH);
    delay(150);
    digitalWrite(BOARD_LED, LOW);
    delay(150);
  }
}
