# Fruit Ripeness Detection – Start here

A webcam picture of a fruit → Machine Learning predicts **Unripe / Semi-ripe / Ripe** →
an **Arduino Nano** shows the result with a green and a red LED.

You can run the app **without** the Arduino. The LEDs are optional.

---

## 1. What you need

| Thing | Needed? | Where to get it |
|---|---|---|
| Windows laptop with internet (for the first setup) | Yes | – |
| **Python 3.12** | Yes | https://www.python.org/downloads/ |
| Arduino IDE | Only for the LEDs | https://www.arduino.cc/en/software |
| Arduino Nano, 1 green LED, 1 red LED, 2 × 220 Ω resistors, breadboard, wires | Only for the LEDs | Electronics shop |

**Installing Python:** on the first installer screen, tick ✅ **"Add python.exe to PATH"**,
then click **Install Now**. Without that tick, the app cannot start.

---

## 2. Run the app (2 steps)

1. **Unzip** the zip file (right-click → **Extract All…**). Do not run it from inside the zip.
2. Open the extracted folder and **double-click `run_app.bat`**.

The first time it installs the libraries (3–10 minutes, needs internet).
Then the app opens in your browser at **http://localhost:8501**.
Next time it starts in a few seconds.

Keep the black window open while you use the app. Close it to stop the app.

### Or run it by hand (PowerShell or Command Prompt, inside the project folder)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 3. Using the app

The menu on the left has 6 pages:

| Page | What it does |
|---|---|
| 🏠 Dashboard | Model scores, last result, results this session |
| 🔍 Detect | **The main page.** Choose a picture → drag the box over the fruit → **Detect Ripeness** |
| 🕘 History | All predictions this session, CSV download |
| 📊 Evaluation | Accuracy, confusion matrix, model comparison |
| 🔌 Arduino | Connect to the Arduino and test the LEDs |
| ℹ️ How it works | The steps and what each LED means |

**Quick test without a camera:** Detect → **🧪 Test images** → pick one → **Use image** →
**Detect Ripeness**. The folder name (1_Unripe, 2_Semi-ripe, 3_Ripe) is the correct answer.

Picture sources on the Detect page: 📷 Webcam, 📁 Upload, 🔗 Image link, 🧪 Test images.

---

## 4. Arduino LEDs (optional)

### Wiring

```
Nano D5 ──[220 Ω]──► GREEN LED long leg (+)    short leg (–) ──► GND
Nano D6 ──[220 Ω]──► RED LED   long leg (+)    short leg (–) ──► GND
```

D5 and D6 are on the Nano's row that starts with TX1, RX0, RST, GND, D2, D3, D4, **D5, D6**.

| Result | Command | Green LED | Red LED |
|---|---|---|---|
| Ripe | R | ON | OFF |
| Semi-ripe | S | ON | ON |
| Unripe | U | OFF | ON |
| Unknown | O | OFF | OFF |

### Upload the code

1. Plug the Nano into the laptop with its USB cable.
2. In the Arduino IDE: **File → Open…** →
   - first `arduino/led_test/led_test.ino` (checks the wiring: green → red → both → off, repeating)
   - then `arduino/fruit_ripeness/fruit_ripeness.ino` (the real program the app talks to)
3. **Tools → Board → Arduino AVR Boards → Arduino Nano**
4. **Tools → Processor → ATmega328P (Old Bootloader)**
5. **Tools → Port →** the COM port that appears when the Nano is plugged in
6. Click **→ Upload** and wait for **"Done uploading."**

### Connect from the app

Run the app → **🔌 Arduino** page → choose the COM port → **Connect** → try **R / S / U / O**.
After that, every **Detect Ripeness** switches the LEDs automatically.

> The Arduino only works when the app runs on the laptop the Nano is plugged into.
> Close the Arduino IDE's Serial Monitor first – only one program can use the port.

---

## 5. Problems?

| Problem | Fix |
|---|---|
| `python is not recognized` | Reinstall Python and tick **"Add python.exe to PATH"** |
| "needs Python 3.12 or newer" | Install Python 3.12 from python.org |
| Installing fails | Check the internet, then double-click `run_app.bat` again. If it keeps failing, delete the `venv` folder and try again |
| Webcam box is empty | Click the 🔒 icon left of the web address → Camera → **Allow** → reload. Or use **Upload / Test images** |
| Arduino upload: `not in sync` / `programmer is not responding` | Change **Processor** to the other ATmega328P option. Remove wires from pins D0/D1. Close the Serial Monitor. Try another USB cable |
| No COM port | Use a data USB cable (some only charge). Many Nano clones need the CH340 driver: https://www.wch-ic.com/downloads/CH341SER_EXE.html |
| Port busy / Access denied | Close the Serial Monitor or the other program using the Arduino |
| LEDs stay off but the Nano's own LED blinks | Wiring: check wires are on **D5/D6**, LED long leg towards the resistor, short leg to GND |

---

## 6. Want to train on your own fruit photos?

The included model is trained on 321 labelled fruit photos. To train it on your own:

```
python collect_dataset.py     # take your own labelled webcam photos
python train_model.py         # trains KNN, Decision Tree, Random Forest, SVM and saves the best
```

The full details (dataset rules, evaluation, report) are in **README.md** and the **docs** folder.

---

## 7. What is in this folder

| Path | What |
|---|---|
| `run_app.bat` | Double-click to start |
| `app.py`, `app_pages/` | The Streamlit app and its pages |
| `models/ripeness_model.joblib` | The trained model |
| `predict.py`, `train_model.py`, `collect_dataset.py` | Predict, train, collect data |
| `utils/`, `hardware/` | Image processing, camera, image links, Arduino serial code |
| `arduino/` | Arduino code: `led_test` (wiring test) and `fruit_ripeness` (main) |
| `test_images/` | Pictures to try, sorted by the correct answer |
| `practice_web/` | Training photos and their sources |
| `results/` | Graphs and scores from training |
| `docs/` | Lab report and viva guide |
| `README.md` | The full technical documentation |
