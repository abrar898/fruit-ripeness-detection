# Viva Preparation Guide – Fruit Ripeness Detection

Read this together with the code. Each answer points to where it happens in your project.

---

## Part A – Concepts explained simply

**What is Machine Learning?**
Teaching a computer to make decisions by showing it examples instead of writing every rule by hand.
I did not write "if hue < 35 then ripe"; I gave the computer many labelled fruit samples and it found
the rules itself.

**What is supervised learning?**
Learning from examples that already have the correct answer (the label). My dataset has the colour
features *and* the label (Unripe / Semi-ripe / Ripe) for each sample, so it is supervised learning.
Because the answer is a category, it is a **classification** problem (not regression).

**What is a dataset?**
A collection of examples. Mine is `dataset/collected_data.csv`: each row is one photo of one fruit,
each column is one piece of information about it.

**What are features and labels?**
- **Features (X):** the inputs – the colour numbers (Mean_R … Dark_Percent). 15 are saved in the CSV;
  the model uses 13 of them (Mean_H and Std_H are left out – see question 31).
- **Label (y):** the answer we want to predict – `Ripeness_Label`.

**Why RGB and HSV?**
- **RGB** is how the camera stores colour: amounts of red, green and blue light.
- **HSV** separates *what colour* (Hue) from *how strong* (Saturation) and *how bright* (Value). When
  the light becomes dimmer, mostly V changes and H stays similar, so HSV is more robust to lighting.
- Ripening changes the skin colour (green → yellow → brown/red), so colour features are meaningful.
- Colour percentages (Green_Percent, etc.) describe *how much* of the fruit is each colour.

**What is a CSV file?**
"Comma-Separated Values": a plain text table. Each line is a row and commas separate the columns. It
opens in Excel and pandas reads it with `pd.read_csv()`.

**What is data preprocessing?**
Preparing raw data before training: removing missing values and duplicates, removing invalid labels,
choosing feature columns, splitting train/test and scaling features. (`preprocess()` and
`split_by_fruit()` in `train_model.py`.)

**What is Exploratory Data Analysis (EDA)?**
Looking at the data with statistics and graphs *before* training, to understand it: class balance,
which features differ between classes, correlations. (`analyse_dataset()` and `make_eda_graphs()`.)

**What is training data and testing data?**
- **Training data:** used to teach the model.
- **Testing data:** kept hidden during training, used only at the end to measure how well the model
  works on new fruits. Like practice questions vs. the final exam.

**What is KNN (K-Nearest Neighbors)?**
To classify a new fruit, find the k = 5 most similar fruits in the training data (smallest distance
between feature values) and take a majority vote. It needs scaling, otherwise features with big
numbers (0–255) would dominate features with small numbers.

**What is a Decision Tree?**
A flowchart of yes/no questions, e.g. "Is Green_Percent > 40?" → yes → "Unripe". The tree picks the
questions that best separate the classes. `max_depth=5` limits it to 5 levels to reduce overfitting.

**What is Random Forest?**
Many (100) decision trees, each trained on a random part of the data and features. Every tree votes;
the majority wins. Averaging many trees reduces mistakes and overfitting compared with one tree.

**What is SVM (Support Vector Machine)?**
Finds the boundary between classes that keeps the **widest margin** (gap) from the nearest points of
each class. The **RBF kernel** allows a curved boundary. It also needs scaling.

**What is overfitting?**
When a model memorises the training data (including noise) instead of learning the general pattern.
Sign: very high training accuracy but much lower testing accuracy. Fixes: more data, simpler model
(e.g. `max_depth`), cross-validation.

**What is data leakage?**
When information from the test set "leaks" into training, so the test score looks better than reality.
Example in my project: 8 photos of the *same banana* are almost identical. If 6 go to training and 2 to
testing, the model has already "seen" that banana → unfairly high score. I prevent this with a
**group split by Fruit_ID**: all photos of one fruit go to the same side. The scaler is also inside the
pipeline so it only learns from training data.

**What is a confusion matrix?**
A table: rows = actual class, columns = predicted class. Numbers on the diagonal are correct
predictions; numbers off the diagonal show which classes were confused (e.g. Semi-ripe predicted as Ripe).

**Accuracy, precision, recall, F1-score**
- **Accuracy** = correct ÷ total. Simple, but misleading if classes are unbalanced.
- **Precision (Ripe)** = when the model *says* Ripe, how often is it right? (avoid false alarms)
- **Recall (Ripe)** = of all *really* Ripe fruits, how many did it find? (avoid missing them)
- **F1** = 2 × P × R ÷ (P + R): one number that is high only when both precision and recall are high.
- **Macro average** = the average over the 3 classes, each class counts equally.

**What is cross-validation?**
Check the model several times on different parts of the training data and average the scores. I split
the training fruits 20 times at random into 75% "learn" and 25% "check" (all photos of one fruit stay
together) and averaged the 20 F1-scores. This is more reliable than one check, because one lucky or
unlucky split can mislead. I used it to *choose* the best model, so the test set stays untouched for the
final result.

**What is GrabCut (background removal)?**
An OpenCV method that separates an object from its background. I tell it "everything outside the white
box is background"; it learns the background colours there and removes pixels with those colours from
inside the box. The colour features are then measured on the fruit only, so a grey table or a hand does
not change the result.

**What is OpenCV?** A computer-vision library. I use it to open the webcam (`cv2.VideoCapture`),
convert colours (`cv2.cvtColor`), blur (`cv2.GaussianBlur`), draw the box and save images (`cv2.imwrite`).

**What is pandas?** A library for tables (DataFrames). I use it to load the CSV, check missing values
(`isnull().sum()`), duplicates (`duplicated()`), statistics (`describe()`) and group by class.

**What is scikit-learn?** The Machine Learning library with ready-made algorithms (KNN, Decision Tree,
Random Forest, SVM), data splitting, scaling and evaluation metrics.

**What is PySerial?** A library that lets Python send and receive data through a serial (COM) port –
here the USB connection to the Arduino Nano.

**How does the webcam collect data?**
`collect_dataset.py` shows live frames. When I press SPACE it saves the frame as a JPG, crops the
central box, blurs it, converts to HSV, calculates the 13 features with NumPy and appends one row with
the Fruit_ID, lighting and my label to the CSV.

**How does Python communicate with the Arduino Nano?**
Over USB, which the Nano's USB chip presents to Windows as a **COM port**. Python opens the port at
**9600 baud** (bits per second – same as `Serial.begin(9600)`), sends one letter (`R`, `S`, `U`, `O`),
and reads one reply line (`ACK:...`). Opening the port resets the Nano, so we wait 2 seconds first.

**How do the LEDs respond?**
The Arduino reads the letter with `Serial.read()` and uses `if / else if` to call
`digitalWrite(pin, HIGH/LOW)`: R → green only, U → red only, S → both, O or anything else → both off.

---

## Part B – Likely viva questions with short answers

1. **Why did you use a webcam instead of the TCS3200?**
   The teacher allowed another sensor. A webcam measures many pixels at once, needs no extra hardware,
   and the saved images prove the dataset was collected by me.

2. **How many samples and fruits are in your dataset?**
   `[Answer with your real numbers from train_model.py output.]`

3. **How did you decide the labels?**
   By looking at the skin colour using my labelling rule (written in the report). This is human labelling,
   so it is a bit subjective – especially for Semi-ripe.

4. **Why do you only analyse the centre box?**
   To focus on the fruit and ignore the table/background. The fruit is placed to fill the box.

5. **Why do you blur the image?**
   A Gaussian blur removes small random camera noise so the averages are more stable.

6. **Why is Hue 0–179 and not 0–360?**
   OpenCV stores hue in one byte (max 255), so it divides degrees by 2: 0–179.

7. **Why do you have Red_Percent with two hue ranges?**
   Red is at both ends of the hue circle (near 0 and near 179). The average hue of a red fruit could be
   misleading, so counting red pixels in both ranges is more reliable.

8. **What does Dark_Percent tell you?**
   The % of the fruit that is very dark. An over-ripe banana turns brown/black, so this rises as the
   fruit goes past ripe. It only works because GrabCut first removes a dark background.

9. **What is the difference between Sample_ID and Fruit_ID?**
   Sample_ID numbers each photo. Fruit_ID identifies the physical fruit; many samples share one Fruit_ID.

10. **Why didn't you use `train_test_split`?**
    It splits rows randomly, so photos of the same fruit could be in both training and testing (data
    leakage). `GroupShuffleSplit` with Fruit_ID keeps each fruit on one side.

11. **What test size did you use?**
    25% of the fruits for testing, 75% for training.

12. **Why scale features for KNN and SVM but not for trees?**
    KNN and SVM use distances; a feature with range 0–255 would outweigh a feature with range 0–30.
    Trees compare one feature at a time with a threshold, so scale does not matter.

13. **Why is the scaler inside a pipeline?**
    So it is fitted only on training data. Fitting it on all data would leak test information.

14. **How did you choose the best model?**
    By the highest average cross-validation F1-score (20 random group splits of the training set), not
    by the test score, so the test result stays a fair final check.

15. **What is k in KNN and why 5?**
    The number of neighbours that vote. 5 is a common default: small enough to follow local patterns,
    large enough to ignore a single noisy sample. An odd number reduces ties.

16. **Why max_depth = 5 for the Decision Tree?**
    To stop the tree from growing until it memorises the training data (overfitting).

17. **Why does Random Forest usually beat a single tree?**
    Averaging many different trees cancels out individual mistakes and reduces overfitting.

18. **What does the confusion matrix of your best model show?**
    `[Answer from your results – e.g. most mistakes are between Semi-ripe and Ripe.]`

19. **Which class is hardest and why?**
    Usually Semi-ripe, because its colour lies between the other two and its label is the most subjective.

20. **What is the difference between precision and recall?**
    Precision: of what I predicted as X, how much was really X. Recall: of all real X, how much did I find.

21. **Why report F1 and not only accuracy?**
    If classes are unbalanced, a model can get high accuracy by always predicting the biggest class.
    Macro F1 treats every class equally.

22. **Is your model overfitting?**
    Compare train and test accuracy in `model_comparison.csv`. `[Answer with your numbers.]`
    A large gap means overfitting.

23. **What is confidence and how is it calculated?**
    `predict_proba` gives a probability for each class; confidence is the highest one. For Random Forest
    it is the fraction of trees that voted for the class; for KNN the fraction of the 5 neighbours. If it
    is below 50% the app says "Unknown" and turns both LEDs off.

24. **What is baud rate? Why 9600?**
    Communication speed in bits per second. Both sides must use the same value; 9600 is standard and
    more than fast enough for one letter.

25. **Why does Python wait 2 seconds after connecting?**
    Opening the serial port resets the Arduino Nano. It needs about 2 seconds to restart before it can
    receive commands.

26. **What happens if the Arduino is unplugged during the demo?**
    PySerial raises an error; `send_command()` catches it and returns a message. The app shows
    "not connected" and keeps working.

27. **Why 220 Ω resistors?**
    To limit the LED current: (5 V − 2 V) ÷ 220 Ω ≈ 13.6 mA – bright enough and safe for the LED and
    the Nano pin.

28. **Which pins and why D5/D6?**
    D5 (green) and D6 (red) are ordinary digital output pins; `digitalWrite` sets them HIGH (5 V) or LOW (0 V).

29. **What does the Arduino do with an unknown letter?**
    Turns both LEDs off and replies `ERR`.

30. **Why save the model with joblib?**
    So training is done once; the app loads the trained model instantly without retraining.

31. **Why does the model not use Mean_H and Std_H, if they are in the CSV?**
    Feature selection. Hue only means something for pixels that have colour. Black over-ripe peel with a
    slight blue tint got a hue of about 120, which the model read as "even greener than green" and called
    it Unripe. The colour percentages give the same information safely. Removing the two hue features kept
    the cross-validation score the same and fixed that mistake.

32. **What does class_weight="balanced" do?**
    If one class has fewer samples (e.g. Semi-ripe), its mistakes are counted as more important during
    training, so the model does not just ignore the small class.

33. **What is GrabCut and why did you add it?**
    It removes the background inside the box (it learns the background from outside the box), so the
    colour of the table, floor or hand is not mixed into the fruit's colour.

34. **Why did you add Purple_Percent?**
    Many fruits ripen to purple or blue-black (plums, grapes, blackberries, blueberries). Their hue
    (86–159) fell in none of the old colour groups, so the model could not "see" that colour at all.

35. **Can one model judge the ripeness of different fruits?**
    Only for fruits whose colour changes the same way: green when unripe, then a mix, then fully
    yellow / orange / red / purple / black when ripe. Fruits that stay green when ripe (lime, kiwi,
    green apple, green grapes) cannot be judged by colour, so they are not used.

36. **Why can the user draw a box around the fruit in the app?**
    The model only looks at colour inside the box. If the box also covers leaves, a stem or the
    table, their colours are mixed into the features and the prediction can be wrong. Drawing the
    box tightly around the fruit removes that. (Example: a green tomato was predicted Semi-ripe with
    the centre box on its stem, and correctly Unripe once the box was moved onto the tomato.)

37. **How could you improve the project?**
    More fruits and samples, a closed box with a fixed lamp for consistent lighting, automatic fruit
    segmentation, texture features, more fruit types.

38. **What are the limitations?**
    Colour only, lighting sensitivity, small dataset, subjective labels, and fruits that stay green
    when ripe cannot be judged.

---

## Part C – Explain the code in one sentence per file

| File | One-sentence explanation |
|---|---|
| `utils/image_processing.py` | Crops the centre box, removes the background with GrabCut, turns the fruit into 15 colour numbers. |
| `utils/web_image.py` | Downloads a picture from an image link typed in the app, and turns every problem into a message instead of a crash. |
| `utils/camera.py` | Opens the webcam, skips dark warm-up frames, returns one picture. |
| `collect_dataset.py` | Shows the webcam, saves a photo + one CSV row every time I press SPACE. |
| `train_model.py` | Loads the CSV, analyses it, splits by fruit, trains 4 models, evaluates them, saves the best. |
| `predict.py` | Loads the saved model and predicts one picture (ML test without Arduino). |
| `hardware/arduino_controller.py` | Lists COM ports, connects, sends R/S/U/O, reads the reply, handles errors. |
| `test_arduino.py` | Lets me type R/S/U/O to test the LEDs without ML. |
| `app.py` | Streamlit page: capture → preview → Detect Ripeness → show result → send to Arduino. |
| `fruit_ripeness.ino` | Reads one letter from USB and switches the green/red LEDs, then replies ACK. |

**Practice:** open each file and explain every function aloud in your own words before the viva.
