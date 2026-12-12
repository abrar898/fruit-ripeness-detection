# Fruit Ripeness Detection using Webcam, Machine Learning and Arduino Nano

Machine Learning Lab – Open-Ended Lab (OEL)

The laptop webcam takes a picture of a fruit. Python measures its colour (RGB and HSV
features), a trained Machine Learning model predicts **Unripe / Semi-ripe / Ripe**, and the
prediction is sent over USB to an **Arduino Nano**, which switches two LEDs.

| Prediction | Command sent | Green LED (D5) | Red LED (D6) |
|---|---|---|---|
| Ripe | `R` | ON | OFF |
| Semi-ripe | `S` | ON | ON |
| Unripe | `U` | OFF | ON |
| Unknown / error | `O` | OFF | OFF |

---

## 1. System architecture

```
 ┌──────────────┐   picture   ┌─────────────────────┐  colour data  ┌──────────────┐
 │ Laptop webcam│ ──────────► │ OpenCV: crop centre │ ───────────► │ Trained ML   │
 └──────────────┘             │ box, measure RGB/HSV│              │ model        │
                              └─────────────────────┘              └──────┬───────┘
                                                                          │ "Ripe"
                                                                          ▼
 ┌──────────────┐  'R' over USB serial (9600 baud)  ┌──────────────────────────────┐
 │ Arduino Nano │ ◄──────────────────────────────── │ PySerial (arduino_controller)│
 │  D5 → Green  │ ────────────────────────────────► │ shows reply in Streamlit app │
 │  D6 → Red    │   "ACK:R Ripe - Green ON ..."      └──────────────────────────────┘
 └──────────────┘
```

**Three phases:**
1. **Data collection** – `collect_dataset.py` builds `dataset/collected_data.csv` from your own webcam photos.
2. **Training & evaluation** – `train_model.py` analyses the CSV, trains 4 algorithms, evaluates them, saves the best.
3. **Deployment** – `app.py` (Streamlit) captures, predicts and drives the Arduino LEDs.

## 2. Hardware required

| Item | Qty | Notes |
|---|---|---|
| Laptop with built-in webcam | 1 | The image sensor. No extra camera needed. |
| Arduino Nano (ATmega328P) | 1 | With its USB cable (Mini-USB or USB-C, depending on the board) |
| Green LED (5 mm) | 1 | Ripe indicator |
| Red LED (5 mm) | 1 | Unripe indicator |
| 220 Ω resistors | 2 | One per LED, limits current to about 13 mA |
| Breadboard + jumper wires | – | |
| Fruits | 8 or more | One type of fruit (banana is easiest: green → yellow → yellow with brown spots). Tomato or mango also work. |
| Plain white sheet of paper | 1 | Background behind the fruit |

### Wiring

```
Arduino Nano D5 ──[220Ω]──►|── GND     (Green LED: long leg towards resistor, short leg to GND)
Arduino Nano D6 ──[220Ω]──►|── GND     (Red LED:   long leg towards resistor, short leg to GND)
```

- LED **long leg = anode (+)**, goes to the resistor. **Short leg = cathode (–)**, goes to a GND pin of the Nano.
- The Nano is powered from the laptop USB cable. No extra power supply is needed.

## 3. Project structure

```
fruit-ripeness-detection/
├── app.py                    Streamlit app: sets up the sidebar menu and pages
├── app_pages/                One file per page: dashboard, detect, history,
│                             evaluation, arduino_page, how_it_works
├── collect_dataset.py        Builds YOUR dataset from the webcam
├── train_model.py            Analysis, EDA, training, evaluation, saves the model
├── predict.py                Predict one picture (ML test without Arduino)
├── test_arduino.py           Test the LEDs without the ML part
├── requirements.txt          Python libraries
├── README.md                 This file
├── dataset/
│   ├── collected_data.csv    Created by collect_dataset.py
│   └── images/Unripe | Semi-ripe | Ripe/
├── models/                   ripeness_model.joblib (created by train_model.py)
├── results/                  Graphs, comparison table, results_summary.md
├── arduino/fruit_ripeness/fruit_ripeness.ino
├── hardware/arduino_controller.py   PySerial functions
├── utils/image_processing.py        Colour feature extraction (OpenCV)
├── utils/camera.py                  Webcam helper
├── utils/web_image.py               Download a picture from an image link
├── utils/ui.py                      App colours, CSS and shared page helpers
└── docs/
    ├── REPORT.md             Full lab report template (fill in your real results)
    └── VIVA_GUIDE.md         Concepts explained + viva questions
```

> The Arduino IDE needs a sketch to be inside a folder with the same name, that is why the
> code is in `arduino/fruit_ripeness/fruit_ripeness.ino`.

## 4. Installation (Windows)

1. Install **Python 3.10 – 3.12** from python.org (tick *Add Python to PATH*).
2. Open PowerShell in the project folder and create a virtual environment:

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\Activate.ps1
```

(If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)

3. Install the libraries:

```powershell
pip install -r requirements.txt
```

4. Install the **Arduino IDE 2** from arduino.cc.

## 5. Step-by-step: from the first photo to the LEDs

### Step 1 – Collect the dataset

```powershell
python collect_dataset.py
```

1. Type a **Fruit_ID** for the physical fruit in your hand, e.g. `B01` for banana 1. Every physical fruit gets its own ID. **Write the ID on a small sticker on the fruit.**
2. Choose the lighting (1 = Daylight, 2 = Room light, 3 = Dim light) and the label.
3. A webcam window opens. Put the fruit on white paper so it **fills the white box**.
4. Press **SPACE** to capture. Turn/move the fruit a little and press SPACE again (5–8 photos per fruit per session).
5. Press **1 / 2 / 3** if you need to change the label (Unripe / Semi-ripe / Ripe).
6. Press **Q** to finish that fruit; answer `y` to continue with the next fruit.

**Good data collection rules (explain these in your viva):**
- Aim for **at least 30–50 samples per class** and **at least 8–10 different fruits** in total.
- Use **different lighting conditions** (daylight near a window, room tube light, dim light).
- Decide labels honestly by looking at the fruit (e.g. banana: mostly green = Unripe, green+yellow = Semi-ripe, fully yellow/brown spots = Ripe). Write your labelling rule in the report.
- Best method: buy green fruit and photograph the **same fruits every day** as they ripen. Keep the same Fruit_ID; only the label changes. This gives all 3 classes from real fruit.
- All photos of one Fruit_ID are kept together in either training or testing (group split), so the test really uses *unseen fruits*.

### Step 2 – Train and evaluate the models

```powershell
python train_model.py
```

It prints the dataset analysis and the results, and saves:
- `results/1_class_distribution.png` … `results/8_feature_importance.png` – graphs for the report
- `results/model_comparison.csv` – accuracy / precision / recall / F1 of all 4 models
- `results/results_summary.md` – all real numbers, ready to copy into the report
- `models/ripeness_model.joblib` – the best model

Save the terminal output too (screenshot, or `python train_model.py > results/training_log.txt`).

### Step 3 – Test the ML prediction (no Arduino needed)

```powershell
python predict.py
```

or with a saved photo:

```powershell
python predict.py dataset/images/Ripe/B01_Ripe_0001.jpg
```

### Step 4 – Upload the Arduino code

1. Plug the Arduino Nano into the laptop with the USB cable.
2. Open Arduino IDE → **File → Open** → `arduino/fruit_ripeness/fruit_ripeness.ino`.
3. **Tools → Board → Arduino AVR Boards → Arduino Nano**.
4. **Tools → Processor → ATmega328P**. If upload fails, choose **ATmega328P (Old Bootloader)** (most cheap Nano clones need this).
5. **Tools → Port** → choose the COM port that appeared when you plugged the Nano in (e.g. `COM5`).
   - To find it: unplug the Nano, look at the list, plug it back in – the new port is the Nano.
   - If no port appears, your clone uses the **CH340** chip: install the CH340 driver and reconnect.
6. Click **Upload** (→ arrow). Wait for "Done uploading".
7. Optional check: **Tools → Serial Monitor**, set **9600 baud**, type `R` and press Enter. The green LED turns on and you see `ACK:R ...`.
8. **Close the Serial Monitor** before running Python – only one program can use the COM port at a time.

### Step 5 – Test the LEDs from Python (no ML needed)

```powershell
python test_arduino.py
```

Choose the port, then type `R`, `S`, `U`, `O` and check each LED combination.

### Step 6 – Run the complete application

```powershell
streamlit run app.py
```

The app opens in your browser. It has three tabs.

**🔍 Detect** works in three steps.
1. **Choose a picture**, in one of four ways:
   - **📷 Webcam**: allow camera access in the browser, hold the fruit up, click *Take Photo*.
     If the browser camera does not work, open *"Capture with OpenCV instead"*.
   - **📁 Upload**: any JPG/PNG photo.
   - **🔗 Image link**: paste a link to a picture and click *Load image*. On a website or Google
     Images, right-click the picture and choose **Copy image address** (a link to a web *page*
     does not work, and the app tells you so).
   - **🧪 Test images**: pick one of the pictures in `test_images/` (the folder name is the correct answer).
2. **Select the fruit**: drag the green box (and its corners) so it covers **only the fruit**.
   Everything outside the box is ignored, so leaves, stems, hands and the table do not change the
   colour numbers. The box starts as the centre box used for the dataset.
3. **Detect Ripeness**. You get:
   - a coloured result card with the confidence,
   - a bar for the probability of every class,
   - the two LEDs drawn as they should be on the board, and the Arduino's reply,
   - **What the model saw**: the fruit kept by GrabCut inside your box, plus its colour %.

Every prediction is added to the **Prediction history** table (download it as CSV for your report).

**📊 Model evaluation** shows the real results saved by `train_model.py`: the four models compared,
the confusion matrix and feature importance. **ℹ️ How it works** explains the pipeline and LED table
(useful during the viva).

Switch off **Send predictions to Arduino** to demonstrate the ML part alone. If the model is less than
50 % confident the result is **Unknown** and both LEDs turn off.

### Practice model (web photos, not the OEL dataset)

The model shipped in `models/` was trained on **practice** web photos (`practice_web/`), checked by
eye: bananas plus 11 other fruits whose colour changes as they ripen (tomato, strawberry, blackberry,
cherry, mango, papaya, pomegranate, grapes, plum, blueberry, apple). One rule labels every fruit:
**green = Unripe, green mixed with the ripe colour = Semi-ripe, fully yellow / orange / red / purple /
black = Ripe.** In-between colours that are not green (red blackberries, orange cherries) are left out,
because red or orange is the *ripe* colour of other fruits. Fruits that stay green when ripe (lime,
kiwi, green apple) cannot be judged by colour. Retrain on your own dataset for the OEL submission.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| Webcam does not open | Allow camera access in the browser (lock icon next to the address). Close Zoom/Teams/Camera app. Try camera number 1. Check Windows camera privacy settings. |
| "Access is denied" on COM port | The Arduino IDE Serial Monitor is open – close it. |
| Upload fails "not in sync" | Tools → Processor → ATmega328P (Old Bootloader). |
| No COM port at all | Install the CH340 driver; try another USB cable (some are charge-only). |
| LEDs never turn on | Check LED direction (long leg to resistor) and that cathodes go to GND. |
| Accuracy is very high on train, low on test | Overfitting / too few fruits – collect more different fruits. |

## 7. Documents

- [docs/REPORT.md](docs/REPORT.md) – complete report template
- [docs/VIVA_GUIDE.md](docs/VIVA_GUIDE.md) – concepts explained simply + viva questions
