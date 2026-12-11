# Fruit Ripeness Detection Using a Laptop Webcam, Machine Learning and Arduino Nano

**Course:** Machine Learning Lab – Open-Ended Lab (OEL)
**Student name:** ____________________  **Registration no.:** ____________________
**Instructor:** ____________________  **Date of submission:** ____________________

> **How to use this template:** every place marked `[FILL IN]` or `[INSERT ...]` must be completed with
> YOUR real data, screenshots and numbers. Copy the numbers from `results/results_summary.md` and the
> output of `python train_model.py`. Do not write any number you did not get from your own run.

---

## 1. Abstract

This project builds a low-cost system that classifies the ripeness of a fruit as Unripe, Semi-ripe or
Ripe. A laptop's built-in webcam is used as the image sensor in place of the TCS3200 colour sensor.
Colour features (mean RGB, mean and standard deviation of HSV, and the percentage of green, yellow,
orange and red pixels) are extracted with OpenCV from a fixed region of each image and stored in a
self-collected CSV dataset of `[FILL IN: N]` samples from `[FILL IN: number]` physical fruits.
Four supervised classifiers – K-Nearest Neighbors, Decision Tree, Random Forest and Support Vector
Machine – were trained with scikit-learn and evaluated using a group-based train/test split by
Fruit_ID to avoid data leakage. The best model, `[FILL IN: model]`, achieved a test accuracy of
`[FILL IN]` and macro F1-score of `[FILL IN]`. The prediction is sent over USB serial to an Arduino
Nano, which indicates the result with a green and a red LED.

## 2. Introduction

Fruit ripeness is usually judged by eye, mainly from the fruit's colour. Manual sorting is slow and
subjective. Machine Learning can learn the relationship between measurable colour values and
ripeness from labelled examples. This lab applies the standard Machine Learning workflow – data
collection, analysis, preprocessing, training, evaluation and deployment – to a real, self-collected
dataset, and connects the result to physical hardware (Arduino Nano with LEDs).

## 3. Problem statement

Design and implement a system that captures an image of a fruit with a laptop webcam, extracts
colour features, uses a trained Machine Learning model to classify its ripeness into three classes
(Unripe, Semi-ripe, Ripe), and displays the result using LEDs controlled by an Arduino Nano.

## 4. Objectives

1. Collect a labelled colour dataset of fruits myself using a webcam and store it in CSV format.
2. Analyse and visualise the dataset (EDA).
3. Preprocess the data and split it into training and testing sets without data leakage.
4. Train and compare KNN, Decision Tree, Random Forest and SVM classifiers.
5. Evaluate the models with accuracy, precision, recall, F1-score and confusion matrix.
6. Deploy the best model in a Streamlit application connected to an Arduino Nano.

## 5. Hardware and software requirements

**Hardware**

| Component | Purpose |
|---|---|
| Laptop with built-in webcam | Image sensor (replaces TCS3200) and processing |
| Arduino Nano (ATmega328P) | Receives prediction, controls LEDs |
| Green LED + 220 Ω resistor | ON for Ripe and Semi-ripe |
| Red LED + 220 Ω resistor | ON for Unripe and Semi-ripe |
| Breadboard, jumper wires, USB cable | Connections and power |
| White paper sheet | Uniform background |

**Software:** Windows `[FILL IN version]`, Python `[FILL IN version]`, Arduino IDE 2, VS Code /
any editor, web browser (for Streamlit).

**Why a webcam instead of TCS3200?** My teacher allowed another suitable sensor. A webcam measures
colour of thousands of pixels at once (instead of one spot), needs no extra hardware, and lets me
save the images as evidence of my data collection.

## 6. Libraries used and their purposes

| Library | Purpose in this project |
|---|---|
| OpenCV (`cv2`) | Open webcam, capture images, convert BGR→HSV, blur, save images |
| NumPy | Fast calculations on pixel arrays (mean, std, counting pixels) |
| pandas | Load and analyse the CSV dataset |
| matplotlib | Draw EDA and result graphs |
| scikit-learn | Split data, scaling, KNN / Decision Tree / Random Forest / SVM, metrics |
| joblib | Save and load the trained model |
| PySerial | USB serial communication with the Arduino Nano |
| Streamlit | Simple web-based user interface |

## 7. Dataset collection methodology

1. **Fruit used:** `[FILL IN: e.g. banana]`. **Number of physical fruits:** `[FILL IN]`.
   Each fruit was given a unique ID (`[FILL IN: e.g. B01–B10]`) written on a sticker.
2. **Setup:** the fruit was placed on a white sheet of paper about `[FILL IN]` cm from the webcam so
   that it filled the white box shown in the centre of the preview.
3. **Labelling rule:** `[FILL IN – e.g. Unripe = mostly green skin; Semi-ripe = green and yellow
   mixed; Ripe = fully yellow, may have brown spots]`.
4. **Program:** `collect_dataset.py`. For each fruit I entered the Fruit_ID, lighting condition and
   label, then pressed SPACE to capture images while slightly rotating the fruit.
5. For each capture the program:
   - saves the original image in `dataset/images/<label>/`,
   - crops the central 50% × 50% region (Region of Interest),
   - uses OpenCV **GrabCut** to separate the fruit from the background inside that box (the area
     outside the box teaches GrabCut what the background looks like),
   - applies a 5×5 Gaussian blur to remove noise,
   - computes 15 colour features from the **fruit pixels only** (Section 8),
   - appends one row to `dataset/collected_data.csv`.
6. **Lighting conditions used:** `[FILL IN: daylight / room light / dim light]`.
7. **Collection period:** `[FILL IN: dates]` (fruits were photographed again as they ripened).

`[INSERT PHOTO: data collection setup – laptop, fruit, white paper]`

`[INSERT SCREENSHOT: collect_dataset.py webcam window with the white box]`

`[INSERT SCREENSHOT: dataset/images folder with Unripe / Semi-ripe / Ripe sub-folders]`

## 8. Dataset description and CSV attributes

File: `dataset/collected_data.csv` – **total samples:** `[FILL IN]`

| Column | Meaning |
|---|---|
| Sample_ID | Running number of the sample (1, 2, 3 …) |
| Fruit_ID | Which physical fruit was photographed (e.g. B03). Used for the group split |
| Image_Name | File name of the saved image |
| Lighting | Lighting condition: Daylight, Room_Light or Dim_Light |
| Date_Time | When the sample was captured |
| Mean_R, Mean_G, Mean_B | Average Red, Green, Blue intensity (0–255) of the fruit pixels |
| Mean_H | Average Hue of the coloured fruit pixels – the colour itself (OpenCV scale 0–179: green ≈ 36–85, yellow ≈ 21–35). Stored, but not used by the model (Section 10) |
| Mean_S | Average Saturation – how strong/pure the colour is (0–255) |
| Mean_V | Average Value – brightness (0–255) |
| Std_H, Std_S, Std_V | Standard deviation – how much the hue/saturation/brightness varies (e.g. spots). Std_H is stored but not used by the model |
| Green_Percent | % of coloured pixels that are green (hue 36–85) |
| Yellow_Percent | % of coloured pixels that are yellow (hue 21–35) |
| Orange_Percent | % of coloured pixels that are orange (hue 11–20) |
| Red_Percent | % of coloured pixels that are red (hue 0–10 or 160–179) |
| Purple_Percent | % of coloured pixels that are blue/purple (hue 86–159): plums, grapes, blueberries |
| Dark_Percent | % of fruit pixels that are very dark (brightness < 70): brown/black over-ripe peel |
| Ripeness_Label | Target class: Unripe, Semi-ripe or Ripe |

"Fruit pixels" are the pixels GrabCut keeps as fruit. "Coloured pixels" are fruit pixels with
saturation > 40 and brightness > 40 (grey and very dark pixels have no reliable colour).
If GrabCut finds fruit in less than 15% of the box (e.g. the fruit fills the whole picture), the whole
box is used.

`[INSERT: output of  python show_features.py <one of your images>  – shows the box, the GrabCut fruit
mask and the colour masks]`

**Class distribution:**

| Class | Samples | Number of fruits |
|---|---|---|
| Unripe | `[FILL IN]` | `[FILL IN]` |
| Semi-ripe | `[FILL IN]` | `[FILL IN]` |
| Ripe | `[FILL IN]` | `[FILL IN]` |

`[INSERT SCREENSHOT: first rows of collected_data.csv opened in Excel]`

## 9. Exploratory Data Analysis (EDA)

`train_model.py` prints the dataset information, missing values, duplicates, class counts,
samples per fruit, statistical summary and average feature values per class.

- Missing values found: `[FILL IN]`  Duplicate rows found: `[FILL IN]`

`[INSERT: results/1_class_distribution.png]` – *Is the dataset balanced?* `[FILL IN your observation]`

`[INSERT: results/2_feature_boxplots.png]` – *Which features separate the classes?* `[FILL IN – e.g.
Green_Percent is high for Unripe and low for Ripe]`

`[INSERT: results/3_scatter_hue_vs_saturation.png]` – `[FILL IN observation]`

`[INSERT: results/4_scatter_red_vs_green.png]` – `[FILL IN observation]`

`[INSERT: results/5_correlation_heatmap.png]` – `[FILL IN – which features are strongly correlated]`

## 10. Data preprocessing

1. Removed rows with missing feature values or labels.
2. Kept only valid labels (Unripe, Semi-ripe, Ripe).
3. Removed duplicate measurements.
4. Selected 13 numeric colour features as **X** and `Ripeness_Label` as **y**. Identification
   columns (Sample_ID, Image_Name, Date_Time) are not used as features because they do not describe
   the fruit's colour.
   **Feature selection:** Mean_H and Std_H are kept in the CSV and the EDA graphs but are *not* used for
   training. Hue is unreliable for dark or grey pixels – black over-ripe peel with a slight colour cast
   gets a "blue" hue (~120) that the model confuses with "very green" – and red wraps around 0/179. The
   colour percentages (Green/Yellow/Orange/Red/Dark) carry the same information more reliably. In a test,
   removing them kept the cross-validation F1 the same and fixed the misclassification of black bananas.
5. **Group-based split:** 25% of the *fruits* (not rows) were put in the test set using
   `GroupShuffleSplit` with Fruit_ID as the group. All images of one fruit are on the same side, so
   the model is tested on fruits it has never seen.
6. **Feature scaling:** `StandardScaler` (mean 0, standard deviation 1) is applied for KNN and SVM
   inside a pipeline, so the scaler learns only from training data. Decision Tree and Random Forest
   do not need scaling.

Train samples: `[FILL IN]` from fruits `[FILL IN]`  Test samples: `[FILL IN]` from fruits `[FILL IN]`

## 11. Machine Learning algorithms

| Algorithm | Idea | Settings used |
|---|---|---|
| KNN | Finds the 5 most similar training samples and takes a majority vote | k = 5, with scaling |
| Decision Tree | Learns a flowchart of if/else questions on the features | max_depth = 5, class_weight = balanced |
| Random Forest | 100 decision trees on random parts of the data; majority vote | 100 trees, class_weight = balanced |
| SVM | Finds the boundary with the widest margin between classes (RBF kernel for curved boundaries) | RBF kernel, with scaling, class_weight = balanced |

`class_weight = "balanced"` makes mistakes on a smaller class count more, so the model does not ignore a
class that has fewer samples (KNN has no such option).

## 12. Model training methodology

1. Each model was evaluated with **repeated group cross-validation**: 20 different random splits of the
   *training* fruits into 75% learn / 25% check (`GroupShuffleSplit`, grouped by Fruit_ID), averaged.
   With a small dataset a single 5-fold check gave noisy scores (± 0.17) and picked an unstable model;
   averaging 20 splits is less affected by luck.
2. The model with the **highest mean cross-validation macro F1-score** was selected as the best model.
   The test set was not used for choosing, so it gives a fair final score.
3. Every model was then trained on the full training set and evaluated once on the test set.
4. The best model was saved as `models/ripeness_model.joblib`.

## 13. Model evaluation metrics

- **Accuracy** = correct predictions ÷ all predictions.
- **Precision** (for a class) = of the samples predicted as that class, how many really were.
- **Recall** (for a class) = of the samples that really are that class, how many were found.
- **F1-score** = harmonic mean of precision and recall; a single balanced score.
- **Macro average** = simple average of the three classes, so every class counts equally.
- **Confusion matrix** = table of actual vs. predicted classes; the diagonal shows correct predictions.

## 14. Results

**Model comparison** (copy from `results/model_comparison.csv`):

| Model | CV F1 (mean ± std) | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|
| KNN | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| Decision Tree | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| Random Forest | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| SVM | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

`[INSERT: results/6_model_comparison.png]`

**Best model:** `[FILL IN]`

**Classification report (best model, test set):**

```
[PASTE from results/results_summary.md]
```

`[INSERT: results/7_confusion_matrix.png]`

**Discussion:** `[FILL IN – Which classes were confused? (Usually Semi-ripe with its neighbours,
because it is in between.) Is train accuracy much higher than test accuracy (overfitting)?]`

`[INSERT: results/8_feature_importance.png]` – `[FILL IN – which features were most important and why
that makes sense]`

**Live testing with the app:** `[FILL IN – e.g. tested on X new fruits, Y were correct]`

| Fruit | Actual | Predicted | Confidence | LEDs correct? |
|---|---|---|---|---|
| `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

`[INSERT SCREENSHOT: Streamlit app showing a prediction]`

## 15. Arduino hardware implementation

- Green LED: D5 → 220 Ω → LED anode; cathode → GND.
- Red LED: D6 → 220 Ω → LED anode; cathode → GND.
- Resistor value: (5 V − ~2 V LED drop) ÷ 220 Ω ≈ 13.6 mA, safe for the LED and the Nano pin (max 40 mA).
- Code: `arduino/fruit_ripeness/fruit_ripeness.ino`. In `setup()` both pins are outputs and LEDs
  start OFF; serial starts at 9600 baud. In `loop()` the Nano reads one character and sets the LEDs:

| Command | Meaning | Green | Red | Reply |
|---|---|---|---|---|
| R | Ripe | ON | OFF | ACK:R … |
| S | Semi-ripe | ON | ON | ACK:S … |
| U | Unripe | OFF | ON | ACK:U … |
| O | Off / unknown | OFF | OFF | ACK:O … |
| other | Error | OFF | OFF | ERR … |

`[INSERT: wiring diagram / photograph of the breadboard]`

`[INSERT PHOTOS: LEDs for Ripe, Semi-ripe, Unripe]`

## 16. Python–Arduino serial communication

`hardware/arduino_controller.py` uses PySerial:
1. `find_ports()` lists available COM ports.
2. `connect(port)` opens the port at 9600 baud and waits 2 s (the Nano resets when the port opens).
3. `send_command(connection, letter)` sends one byte (`R/S/U/O`) and reads the reply line.
4. Errors (port busy, cable unplugged, no reply) are caught and returned as messages, so the app does
   not crash. `disconnect()` turns LEDs off and closes the port.

## 17. System workflow

```
Start → Webcam captures image → Crop centre box → GrabCut removes background → Blur
      → Compute 15 colour features (model uses 13)
      → Trained model predicts class + confidence
      → confidence < 50%? → "Unknown" → send 'O'
      → else send 'R' / 'S' / 'U' via USB serial → Arduino switches LEDs → sends ACK
      → Streamlit shows prediction, confidence, LED state, Arduino reply → End
```

## 18. Limitations

- Only colour is used; ripeness also depends on softness, smell and texture.
- Webcam auto-exposure and white balance change colours under different lighting.
- The centre box may include some background if the fruit is small or placed off-centre.
- The dataset is small (`[FILL IN]` samples, `[FILL IN]` fruits) and from one fruit type, so the model
  may not generalise to other varieties or fruit types.
- Labels were assigned by eye, which is subjective, especially for Semi-ripe.
- `[FILL IN any other problem you observed]`

## 19. Conclusion

`[FILL IN after getting results – e.g.: A self-collected dataset of N samples from M fruits was used
to train four classifiers. Using a group split by Fruit_ID, the best model (…) achieved … accuracy and
… macro F1 on unseen fruits. The system was successfully integrated with an Arduino Nano which displays
the result with LEDs. Future work: more fruits, controlled lighting box, more features such as
texture.]`

## 20. Appendix – Source code

Attach the full code of: `collect_dataset.py`, `utils/image_processing.py`, `utils/camera.py`,
`train_model.py`, `predict.py`, `app.py`, `hardware/arduino_controller.py`, `test_arduino.py`,
`arduino/fruit_ripeness/fruit_ripeness.ino`, and the terminal output of `train_model.py`.
