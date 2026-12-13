"""
doc_content.py
--------------
The text of the OEL documents. Every number comes from `f` (the facts read
from the real CSV and the real train_model.py results in make_deliverables.py).
Nothing here is a made-up result.
"""

import os

from utils.image_processing import (DARK_BRIGHTNESS, FEATURE_COLUMNS, MIN_BRIGHTNESS,
                                    MIN_FRUIT_FRACTION, MIN_SATURATION, MODEL_FEATURES,
                                    ROI_FRACTION)

BLANK = "________________"


# ---------- small helpers ----------
def detail(f, key, default=BLANK):
    value = str(f.details.get(key, "") or "").strip()
    return value if value else default


def fruit(f):
    return detail(f, "fruit_type", "fruit").lower()


def pct(value):
    return f"{float(value) * 100:.1f}%"


def num(value, digits=3):
    return f"{float(value):.{digits}f}"


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def preview_note(f):
    if not f.preview:
        return []
    return [("note", "**PREVIEW ONLY.** This file was built from the practice web-photo data to "
                     "check the layout. None of its numbers are OEL results. The real file is "
                     "built from your own webcam dataset after you run train_model.py.")]


def title_page(f, document_title):
    return ("title_page", {
        "top": detail(f, "course", "Machine Learning Lab - Open Ended Lab (OEL)"),
        "title": "Fruit Ripeness Detection Using Webcam and Arduino Nano",
        "subtitle": document_title,
        "rows": [("Student name", detail(f, "student_name")),
                 ("Registration no.", detail(f, "registration_no")),
                 ("Class / section", detail(f, "class_section")),
                 ("Instructor", detail(f, "instructor")),
                 ("Institution", detail(f, "institution")),
                 ("Date", detail(f, "submission_date", f.generated))],
    })


def optional_photo(f, key, caption, missing_text):
    path = detail(f, key, "")
    if path and os.path.exists(path):
        return [("image", path, 13, caption)]
    return [("note", missing_text)]


def best_numbers(f):
    row = f.best_row
    return {"name": f.best_name, "cv": num(row["CV_F1_Mean"]), "cv_std": num(row["CV_F1_Std"]),
            "train_acc": pct(row["Train_Accuracy"]), "test_acc": pct(row["Test_Accuracy"]),
            "test_f1": num(row["Test_F1"]), "precision": num(row["Test_Precision"]),
            "recall": num(row["Test_Recall"])}


def class_table(f):
    rows = []
    for label in f.labels:
        n = f.class_counts[label]
        rows.append([label, n, f"{100 * n / f.n_rows:.1f}%", f.class_fruits[label]])
    rows.append(["**Total**", f"**{f.n_rows}**", "100%", f"**{f.n_fruits}**"])
    return ("table", ["Class", "Samples", "Share", "Physical fruits"], rows, [3, 2, 2, 2])


def comparison_table(f):
    rows = []
    for _, r in f.comparison.iterrows():
        name = f"**{r['Model']}**" if r["Model"] == f.best_name else r["Model"]
        rows.append([name, f"{num(r['CV_F1_Mean'])} ± {num(r['CV_F1_Std'])}",
                     num(r["Train_Accuracy"]), num(r["Test_Accuracy"]),
                     num(r["Test_Precision"]), num(r["Test_Recall"]), num(r["Test_F1"])])
    return ("table", ["Model", "CV F1 (mean ± std)", "Train acc.", "Test acc.",
                      "Test precision", "Test recall", "Test F1"], rows,
            [2.6, 2.6, 1.6, 1.6, 1.8, 1.6, 1.5])


def confusion_table(f):
    labels = f.summary["conf_labels"]
    rows = [[f"**{actual}**"] + [str(v) for v in f.summary["conf_matrix"][i]]
            for i, actual in enumerate(labels)]
    return ("table", ["Actual \\ Predicted"] + labels, rows, [3] + [2] * len(labels))


def feature_extremes(f, feature):
    means = f.class_means[feature]
    return means.idxmax(), means.max(), means.idxmin(), means.min()


def discussion_points(f):
    """Observations calculated from the real results (no opinions about numbers we do not have)."""
    b = best_numbers(f)
    row = f.best_row
    points = []

    points.append(f"**Best model.** {b['name']} had the highest mean cross-validation macro F1 "
                  f"({b['cv']} ± {b['cv_std']}) on the training fruits, so it was selected. On the "
                  f"unseen test fruits it reached {b['test_acc']} accuracy and a macro F1 of "
                  f"{b['test_f1']}.")

    by_test = f.comparison.sort_values("Test_F1", ascending=False).iloc[0]
    if by_test["Model"] != f.best_name:
        points.append(f"**Selection vs. test score.** {by_test['Model']} scored a higher test F1 "
                      f"({num(by_test['Test_F1'])}) than {f.best_name}. The model was still chosen "
                      "by cross-validation, because choosing by the test score would make the test "
                      "result over-optimistic. With a small test set, differences of a few hundredths "
                      "between models can come from which fruits happened to be in the test set.")

    gap = float(row["Train_Accuracy"]) - float(row["Test_Accuracy"])
    if gap > 0.15:
        verdict = ("a large gap, which shows overfitting: the model fits the training photos much "
                   "better than new fruits")
    elif gap > 0.05:
        verdict = "a moderate gap, so there is some overfitting"
    else:
        verdict = "a small gap, so the model generalises well to new fruits"
    points.append(f"**Overfitting check.** {f.best_name}: training accuracy {pct(row['Train_Accuracy'])} "
                  f"vs. test accuracy {pct(row['Test_Accuracy'])}, a difference of "
                  f"{gap * 100:.1f} percentage points: {verdict}.")

    if f.top_error:
        actual, predicted, count = f.top_error
        points.append(f"**Most common mistake.** In the confusion matrix, {plural(count, 'test sample')} "
                      f"that were actually **{actual}** were predicted as **{predicted}**. "
                      f"{f.conf_correct} of {f.conf_total} test samples were classified correctly.")

    per_class = f.summary["per_class"]
    if per_class:
        worst = min(per_class, key=lambda label: per_class[label][1])
        best = max(per_class, key=lambda label: per_class[label][1])
        points.append(f"**Per-class recall.** {best} was recognised best (recall "
                      f"{num(per_class[best][1], 2)}) and {worst} was hardest (recall "
                      f"{num(per_class[worst][1], 2)}, {per_class[worst][3]} test samples).")

    if f.summary["importance"]:
        top = ", ".join(f"{name} ({num(value)})" for name, value in f.summary["importance"][:3])
        points.append(f"**Important features.** The Random Forest relied most on {top}. ")

    smallest = min(f.class_counts, key=f.class_counts.get)
    largest = max(f.class_counts, key=f.class_counts.get)
    ratio = f.class_counts[largest] / max(1, f.class_counts[smallest])
    points.append(f"**Class balance.** The largest class ({largest}, {f.class_counts[largest]} samples) "
                  f"is {ratio:.1f}× the smallest ({smallest}, {f.class_counts[smallest]}). "
                  "class_weight='balanced' and the macro-averaged F1 are used so the smaller class "
                  "still counts equally.")
    return points


# =====================================================================
# PROJECT REPORT
# =====================================================================
def report_blocks(f):
    b = best_numbers(f)
    fr = fruit(f)
    blocks = [title_page(f, "Project Report")]
    blocks += preview_note(f)

    blocks += [("h1", "Contents"), ("numbered", [
        "Abstract", "Introduction", "Problem Statement", "Objectives",
        "Dataset Collection Methodology", "Dataset Description",
        "Data Analysis and Visualization", "Data Preprocessing", "Feature Extraction",
        "Machine Learning Algorithms", "Model Training", "Model Testing",
        "Evaluation Metrics", "Results and Discussion", "Libraries and Tools",
        "Implementation", "Conclusion", "Limitations and Future Work", "References"]),
        ("pagebreak",)]

    # 1. Abstract
    blocks += [("h1", "1. Abstract"), ("p",
        f"This project builds a low-cost system that classifies the ripeness of a {fr} as "
        "**Unripe**, **Semi-ripe** or **Ripe** from a photo taken with a laptop webcam. OpenCV is "
        "used to separate the fruit from the background (GrabCut) and to measure 15 colour "
        "features in the RGB and HSV colour spaces. A dataset of "
        f"**{f.n_rows} samples from {f.n_fruits} physical fruits** was collected with the webcam "
        f"between {f.date_first} and {f.date_last}. Four supervised classifiers - K-Nearest "
        "Neighbours, Decision Tree, Random Forest and Support Vector Machine - were trained with "
        "scikit-learn. The data was split into training and testing sets **by Fruit_ID**, so "
        "every test fruit is a fruit the model has never seen. The best model by cross-validation, "
        f"**{b['name']}**, reached a test accuracy of **{b['test_acc']}** and a macro F1-score of "
        f"**{b['test_f1']}**. The prediction is shown in a Streamlit web app and sent over USB "
        "serial to an Arduino Nano, which shows the result with a green and a red LED.")]

    # 2. Introduction
    blocks += [("h1", "2. Introduction"),
        ("p", "Ripeness is normally judged by eye, mostly from the colour of the peel. Manual "
              "sorting is slow and different people judge the same fruit differently. Machine "
              "learning can learn the link between measurable colour values and ripeness from "
              "labelled examples, and then judge new fruits the same way every time."),
        ("p", "The lab brief suggested a TCS3200 colour sensor. This project uses the laptop's "
              "built-in webcam instead: it measures the colour of thousands of pixels at once "
              "instead of one spot, needs no extra sensor hardware, and every captured photo is "
              "kept as evidence of the data collection. The Arduino Nano is kept as the output "
              "device, so the project still combines software and hardware."),
        ("p", "The project follows the standard machine-learning workflow: data collection, "
              "data analysis, preprocessing, feature extraction, training, testing, evaluation "
              "and deployment.")]

    # 3. Problem statement
    blocks += [("h1", "3. Problem Statement"), ("p",
        "Design and implement a system that captures an image of a fruit with a webcam, extracts "
        "colour features from it, uses a machine-learning model trained on a self-collected "
        "dataset to classify its ripeness into three classes (Unripe, Semi-ripe, Ripe), and "
        "displays the result on a computer screen and with LEDs controlled by an Arduino Nano.")]

    # 4. Objectives
    blocks += [("h1", "4. Objectives"), ("numbered", [
        "Collect a labelled colour dataset of real fruits with a webcam and store it as a CSV file.",
        "Analyse and visualise the dataset (class balance, feature distributions, correlations).",
        "Clean the data and split it into training and testing sets by fruit, to avoid data leakage.",
        "Extract RGB and HSV colour features of the fruit pixels with OpenCV.",
        "Train and compare KNN, Decision Tree, Random Forest and SVM classifiers.",
        "Evaluate the models with accuracy, precision, recall, F1-score and a confusion matrix.",
        "Deploy the best model in a Streamlit app that drives an Arduino Nano with two LEDs."])]

    # 5. Dataset collection methodology
    lighting_rows = [[name.replace("_", " "), count] for name, count in f.lighting_counts.items()]
    distance = detail(f, "camera_distance_cm", "")
    blocks += [("h1", "5. Dataset Collection Methodology"),
        ("p", f"The dataset was collected by me with the laptop webcam and the program "
              "**collect_dataset.py** (or its hands-free version **auto_collect.py**). No "
              "downloaded dataset was used for the OEL results."),
        ("h2", "5.1 Fruits and set-up"),
        ("bullets", [
            f"Fruit type: **{detail(f, 'fruit_type', BLANK)}**. Number of physical fruits: "
            f"**{f.n_fruits}**, each with its own Fruit_ID ({', '.join(f.fruit_ids[:12])}"
            f"{' ...' if len(f.fruit_ids) > 12 else ''}).",
            "The fruit was placed on a plain white sheet in front of the webcam"
            + (f", about {distance} cm away," if distance else "")
            + " so that it filled the white box drawn in the centre of the live preview.",
            "Several photos were taken of each fruit while turning it slightly, so that every "
            "side of the peel is represented.",
            f"Collection period: {f.date_first} to {f.date_last} "
            f"({plural(f.n_days, 'collection day')})."]),
        ("h2", "5.2 Labelling rule"),
        ("p", "Each fruit was labelled by looking at its peel colour:"),
        ("table", ["Label", "Rule used"], [
            ["Unripe", "Peel mostly green."],
            ["Semi-ripe", "Green and ripe colour (yellow / orange / red) mixed."],
            ["Ripe", "Fully ripe colour, little or no green; may have small brown spots."]],
         [1, 4]),
        ("h2", "5.3 Procedure"),
        ("numbered", [
            "Run  python collect_dataset.py  and type the Fruit_ID, lighting condition and label.",
            "A live webcam window opens with a white box in the centre. Place the fruit inside it.",
            "Press 1 / 2 / 3 to choose Unripe / Semi-ripe / Ripe, and SPACE to capture a photo.",
            "For every capture the program saves the photo in dataset/images/<label>/, measures "
            "the colour features (Section 9) and adds one row to dataset/collected_data.csv.",
            "Press Q to finish the fruit, then start the next fruit."]),
        ("h2", "5.4 Lighting conditions"),
        ("table", ["Lighting", "Samples"], lighting_rows, [3, 2]),
        ("p", f"All {f.images_found} photos listed in the CSV are stored in dataset/images/ "
              "and are included in the source-code folder as evidence."
              if not f.images_missing else
              f"{f.images_found} of {f.n_rows_raw} photos listed in the CSV were found in "
              f"dataset/images/ ({len(f.images_missing)} missing).")]
    blocks += optional_photo(f, "setup_photo", "Figure 1: Data collection set-up",
                             "Figure 1 (set-up photo): add the path of a photo of your laptop, "
                             "fruit and white sheet as \"setup_photo\" in oel_details.json.")
    sample_figures = [(label, path) for label, path in f.sample_images.items()]
    for label, path in sample_figures:
        blocks.append(("image", path, 6.5, f"Example photo from the dataset - class {label}"))

    # 6. Dataset description
    columns = [
        ["Sample_ID", "Running number of the photo (1, 2, 3 ...)"],
        ["Fruit_ID", "Which physical fruit was photographed. Used for the group split"],
        ["Image_Name", "File name of the saved photo"],
        ["Lighting", "Daylight, Room_Light or Dim_Light"],
        ["Date_Time", "When the photo was taken"],
        ["Mean_R, Mean_G, Mean_B", "Average red, green and blue of the fruit pixels (0-255)"],
        ["Mean_H", "Average hue of the coloured fruit pixels (OpenCV 0-179). Not used by the model"],
        ["Mean_S, Mean_V", "Average saturation (colour strength) and value (brightness), 0-255"],
        ["Std_H, Std_S, Std_V", "Standard deviation of hue / saturation / value. Std_H not used by the model"],
        ["Green_ / Yellow_ / Orange_ / Red_ / Purple_Percent", "% of coloured fruit pixels in each hue range"],
        ["Dark_Percent", f"% of fruit pixels darker than V = {DARK_BRIGHTNESS} (brown / black peel)"],
        ["Ripeness_Label", "Target class: Unripe, Semi-ripe or Ripe"],
    ]
    head = f.raw.head(5)
    head_rows = [[r["Sample_ID"], r["Fruit_ID"], str(r["Lighting"]).replace("_", " "),
                  num(r["Mean_R"], 1), num(r["Mean_G"], 1), num(r["Mean_B"], 1),
                  num(r["Green_Percent"], 1), num(r["Yellow_Percent"], 1),
                  num(r["Dark_Percent"], 1), r["Ripeness_Label"]] for _, r in head.iterrows()]
    stats_rows = []
    for feature in MODEL_FEATURES:
        column = f.describe[feature]
        stats_rows.append([feature, num(column["mean"], 2), num(column["std"], 2),
                           num(column["min"], 2), num(column["max"], 2)])
    blocks += [("h1", "6. Dataset Description"),
        ("p", f"File: **fruit_ripeness_dataset.csv** (a copy of dataset/collected_data.csv). It has "
              f"**{f.n_rows_raw} rows** and **{len(f.raw.columns)} columns**: 5 identification "
              f"columns, {len(FEATURE_COLUMNS)} colour features and 1 label."),
        ("table", ["Column", "Meaning"], columns, [2, 4]),
        ("h2", "6.1 Class distribution"), class_table(f),
        ("h2", "6.2 First five rows (selected columns)"),
        ("table", ["ID", "Fruit", "Lighting", "R", "G", "B", "Green %", "Yellow %", "Dark %", "Label"],
         head_rows, [1, 1.3, 1.6, 1.1, 1.1, 1.1, 1.3, 1.3, 1.2, 1.6]),
        ("h2", "6.3 Statistical summary of the model features"),
        ("table", ["Feature", "Mean", "Std", "Min", "Max"], stats_rows, [3, 1.5, 1.5, 1.5, 1.5])]

    # 7. Data analysis and visualization
    means_features = ["Mean_R", "Mean_G", "Mean_S", "Mean_V", "Green_Percent", "Yellow_Percent",
                      "Orange_Percent", "Red_Percent", "Purple_Percent", "Dark_Percent"]
    means_rows = [[feat] + [num(f.class_means.loc[label, feat], 1) for label in f.labels]
                  for feat in means_features]
    observations = []
    for feat in ["Green_Percent", "Yellow_Percent", "Red_Percent", "Dark_Percent"]:
        high, high_v, low, low_v = feature_extremes(f, feat)
        observations.append(f"{feat} is highest for **{high}** ({high_v:.1f}) and lowest for "
                            f"**{low}** ({low_v:.1f}).")
    corr_text = [f"{a} and {b2}: r = {r:+.2f}" for a, b2, r in f.corr_pairs[:3]]
    blocks += [("h1", "7. Data Analysis and Visualization"),
        ("p", "train_model.py prints the column types, missing values, duplicates, the samples per "
              "class, per fruit and per lighting condition, a statistical summary and the average "
              "of every feature for each class. It then saves the graphs below."),
        ("bullets", [f"Missing values in the raw CSV: **{f.missing_values}**",
                     f"Duplicate measurements: **{f.duplicates}**",
                     f"Rows removed by cleaning: **{f.removed}** ({f.n_rows_raw} → {f.n_rows})"]),
        ("image", f.graphs[1], 11, "Figure 2: Number of samples per class"),
        ("h2", "7.1 Average feature values per class"),
        ("table", ["Feature"] + f.labels, means_rows, [3] + [2] * len(f.labels)),
        ("bullets", observations),
        ("image", f.graphs[2], 16, "Figure 3: Distribution of every feature for each class (box plots)"),
        ("image", f.graphs[3], 11, "Figure 4: Mean hue vs. mean saturation"),
        ("image", f.graphs[4], 11, "Figure 5: Mean red vs. mean green"),
        ("image", f.graphs[5], 14, "Figure 6: Correlation between the features"),
        ("p", "The most strongly correlated feature pairs in the dataset are: "
              + "; ".join(corr_text) + ". Strongly correlated features carry similar "
              "information; tree models are not harmed by this.")]

    # 8. Preprocessing
    blocks += [("h1", "8. Data Preprocessing"), ("numbered", [
        "Rows with a missing feature, label or Fruit_ID are removed.",
        "Only the three valid labels are kept (removes typing mistakes).",
        "Exact duplicate measurements are removed.",
        f"Feature selection: the model uses {len(MODEL_FEATURES)} of the {len(FEATURE_COLUMNS)} "
        "features. Mean_H and Std_H stay in the CSV and graphs but are not used for training: the hue "
        "of dark or grey pixels is unreliable and red wraps around 0/179, while the colour "
        "percentages carry the same information more reliably.",
        "Identification columns (Sample_ID, Image_Name, Date_Time, Lighting) are not features.",
        "Feature scaling: StandardScaler (mean 0, standard deviation 1) is applied for KNN and SVM "
        "inside a scikit-learn pipeline, so it learns only from the training data. Trees need no "
        "scaling."]),
        ("p", f"After cleaning, **{f.n_rows} samples** remain.")]

    # 9. Feature extraction
    blocks += [("h1", "9. Feature Extraction"),
        ("p", "The same function, extract_features() in utils/image_processing.py, is used for "
              "dataset collection, for prediction and in the app, so training and prediction "
              "measure colour in exactly the same way."),
        ("numbered", [
            f"**Region of interest:** a centre box of {int(ROI_FRACTION * 100)}% × "
            f"{int(ROI_FRACTION * 100)}% of the picture (in the app the user can draw the box).",
            "**Background removal (GrabCut):** everything outside the box is treated as background; "
            "GrabCut learns its colours and removes them inside the box, leaving the fruit pixels. "
            f"If less than {int(MIN_FRUIT_FRACTION * 100)}% of the box is found as fruit, the whole "
            "box is used.",
            "**Noise reduction:** a 5 × 5 Gaussian blur.",
            "**Colour spaces:** the fruit pixels are read in RGB and converted to HSV. HSV separates "
            "the colour itself (hue) from its strength (saturation) and brightness (value), so it is "
            "less affected by lighting.",
            f"**Coloured pixels:** saturation > {MIN_SATURATION} and value > {MIN_BRIGHTNESS} "
            "(grey, white and very dark pixels have no reliable hue).",
            "**Features:** means and standard deviations, plus the percentage of coloured pixels in "
            "each hue range below."]),
        ("table", ["Colour", "OpenCV hue range (0-179)", "Feature"], [
            ["Red", "0-10 and 160-179", "Red_Percent"], ["Orange", "11-20", "Orange_Percent"],
            ["Yellow", "21-35", "Yellow_Percent"], ["Green", "36-85", "Green_Percent"],
            ["Blue / purple", "86-159", "Purple_Percent"],
            ["Dark (any hue)", f"value < {DARK_BRIGHTNESS}", "Dark_Percent"]], [2, 3, 2]),
        ("code", "Mean_X = (1/N) × Σ x_i            (average over the N fruit pixels)\n"
                 "Std_X  = sqrt((1/N) × Σ (x_i − Mean_X)²)\n"
                 "Green_Percent = 100 × (green coloured pixels) / (all coloured pixels)\n"
                 "Dark_Percent  = 100 × (fruit pixels with V < 70) / (all fruit pixels)")]

    # 10. Algorithms
    blocks += [("h1", "10. Machine Learning Algorithms"),
        ("table", ["Algorithm", "How it works", "Settings used"], [
            ["K-Nearest Neighbours", "Finds the 5 training samples with the closest feature "
             "values and takes a majority vote.", "k = 5, StandardScaler"],
            ["Decision Tree", "Learns a flowchart of yes/no questions on the features "
             "(e.g. Green_Percent > 40?).", "max_depth = 5, class_weight = balanced"],
            ["Random Forest", "100 decision trees, each trained on a random part of the data; "
             "the trees vote.", "100 trees, class_weight = balanced"],
            ["Support Vector Machine", "Finds the boundary with the widest margin between "
             "classes; the RBF kernel allows curved boundaries.",
             "RBF kernel, StandardScaler, class_weight = balanced, probability = True"]],
         [2, 4, 3]),
        ("p", "class_weight = 'balanced' makes mistakes on a smaller class count more, so a model "
              "cannot score well by ignoring it. All models use random_state = 42 so the results "
              "can be repeated.")]

    # 11. Training
    s = f.summary
    blocks += [("h1", "11. Model Training"), ("numbered", [
        "**Group split by Fruit_ID:** 25% of the physical fruits go to the test set "
        "(GroupShuffleSplit). All photos of one fruit stay on the same side, so the test set "
        "contains only fruits the model has never seen. The script tries split seeds until both "
        "sides contain all three classes.",
        f"Result: **{s['train_n']} training samples** and **{s['test_n']} test samples**.",
        "**Repeated group cross-validation** on the training set only: 20 random splits of the "
        "training fruits into 75% learn / 25% check, scored with macro F1 and averaged.",
        "The model with the **highest mean cross-validation F1** is selected. The test set is not "
        "used for this choice, so it stays a fair final check.",
        "Every model is then trained on the full training set.",
        "The selected model is saved to models/ripeness_model.joblib together with its name and "
        "the list of feature columns."])]

    # 12. Testing
    blocks += [("h1", "12. Model Testing"),
        ("p", f"Each trained model predicted the {s['test_n']} test samples once, and the "
              "predictions were compared with the true labels to compute the metrics in Section 13 "
              "and the confusion matrix. The saved model was also tested in the application on new "
              "photos (webcam or uploaded image)."),
        ("p", "In the application, the model's probability for each class comes from "
              "predict_proba(); the highest one is the confidence. If the confidence is below 50% "
              "the app answers **Unknown** and turns both LEDs off instead of guessing.")]

    # 13. Metrics
    blocks += [("h1", "13. Evaluation Metrics"),
        ("code", "Accuracy  = correct predictions / all predictions\n"
                 "Precision = TP / (TP + FP)      (of the samples predicted as a class, how many are right)\n"
                 "Recall    = TP / (TP + FN)      (of the samples of a class, how many were found)\n"
                 "F1-score  = 2 × Precision × Recall / (Precision + Recall)\n"
                 "Macro average = plain average over the 3 classes (each class counts equally)"),
        ("p", "The **confusion matrix** has the actual class in the rows and the predicted class in "
              "the columns; the diagonal holds the correct predictions. Macro F1 is the main score "
              "because the classes do not have the same number of samples.")]

    # 14. Results and discussion
    per_class_rows = [[label] + [num(v, 2) for v in values[:3]] + [values[3]]
                      for label, values in s["per_class"].items()]
    blocks += [("h1", "14. Results and Discussion"),
        ("p", "All numbers below were produced by running train_model.py on the collected "
              "dataset (results/model_comparison.csv and results/results_summary.md)."),
        ("h2", "14.1 Model comparison"), comparison_table(f),
        ("image", f.graphs[6], 14, "Figure 7: Model comparison"),
        ("h2", f"14.2 Best model: {b['name']}"),
        ("p", f"Chosen by cross-validation F1 = {b['cv']} ± {b['cv_std']}. Test set: accuracy "
              f"**{b['test_acc']}**, macro precision {b['precision']}, macro recall {b['recall']}, "
              f"macro F1 **{b['test_f1']}**."),
        ("table", ["Class", "Precision", "Recall", "F1-score", "Test samples"], per_class_rows,
         [2, 1.5, 1.5, 1.5, 1.5]),
        ("code", s["report_text"]),
        ("h2", "14.3 Confusion matrix"), confusion_table(f),
        ("image", f.graphs[7], 11, f"Figure 8: Confusion matrix of {b['name']} on the test set"),
        ("h2", "14.4 Feature importance"),
        ("image", f.graphs[8], 12, "Figure 9: Feature importance (Random Forest)"),
        ("h2", "14.5 Discussion"), ("bullets", discussion_points(f))]
    if s["warnings"]:
        blocks += [("p", "Warnings printed by train_model.py about the dataset:"),
                   ("bullets", s["warnings"])]
    blocks += optional_photo(f, "app_screenshot", "Figure 10: The Streamlit app showing a prediction",
                             "Figure 10 (app screenshot): add the path of your own screenshot "
                             "of a prediction as \"app_screenshot\" in oel_details.json.")

    # 15. Libraries and tools
    v = f.versions
    blocks += [("h1", "15. Libraries and Tools"),
        ("table", ["Library / tool", "Version", "Used for"], [
            ["Python", f.python_version, "Programming language"],
            ["OpenCV (opencv-python)", v["opencv-python"], "Webcam, colour conversion, blur, GrabCut, saving photos"],
            ["NumPy", v["numpy"], "Pixel calculations (mean, standard deviation, counting)"],
            ["pandas", v["pandas"], "Loading, analysing and cleaning the CSV"],
            ["scikit-learn", v["scikit-learn"], "Group split, scaling, the four models, cross-validation, metrics"],
            ["Matplotlib", v["matplotlib"], "Graphs"],
            ["joblib", v["joblib"], "Saving and loading the trained model"],
            ["pySerial", v["pyserial"], "USB serial communication with the Arduino Nano"],
            ["Streamlit", v["streamlit"], "Web user interface"],
            ["streamlit-cropper", v["streamlit-cropper"], "Drawing the box around the fruit in the app"],
            ["Arduino IDE 2", "-", "Writing and uploading the Arduino sketch"],
            ["Operating system", f.os_name, "Development and testing"]], [3, 1.5, 5])]

    # 16. Implementation
    blocks += [("h1", "16. Implementation"),
        ("h2", "16.1 System workflow"),
        ("code", "Webcam photo -> centre box (or user's box) -> GrabCut removes background -> blur\n"
                 "  -> 15 colour features (model uses 13) -> trained model -> class + confidence\n"
                 "  -> confidence < 50% ? 'Unknown' (send O) : send R / S / U over USB serial\n"
                 "  -> Arduino Nano switches the LEDs and replies ACK\n"
                 "  -> Streamlit shows the result, confidence, LED state and the Arduino's reply"),
        ("h2", "16.2 Program files"),
        ("table", ["File", "Purpose"], [
            ["collect_dataset.py / auto_collect.py", "Collect the dataset with the webcam"],
            ["utils/image_processing.py", "Box, GrabCut, blur and the 15 colour features"],
            ["utils/camera.py", "Opens the webcam and skips the dark warm-up frames"],
            ["train_model.py", "Analysis, graphs, preprocessing, group split, training, evaluation"],
            ["predict.py", "Predicts one photo from the command line (no Arduino needed)"],
            ["app.py, app_pages/, utils/ui.py", "Streamlit app: Dashboard, Detect, History, "
             "Evaluation, Arduino and How it works pages"],
            ["hardware/arduino_controller.py", "Lists COM ports, connects, sends R/S/U/O, reads the reply"],
            ["test_arduino.py", "Tests the LEDs by typing letters, without machine learning"],
            ["arduino/fruit_ripeness/fruit_ripeness.ino", "Arduino sketch that drives the LEDs"]],
         [3, 5]),
        ("h2", "16.3 Streamlit application"),
        ("p", "The user chooses a photo source (webcam, uploaded photo, image link or test image), "
              "can draw a box tightly around the fruit, and clicks Detect. The app shows the "
              "predicted class, the confidence, the probability of each class, what the model saw "
              "(the fruit mask) and the LED state, and sends the command to the Arduino. Every "
              "result is added to the History page; the Evaluation page shows the real results "
              "from the results folder."),
        ("h2", "16.4 Arduino hardware"),
        ("table", ["Part", "Connection"], [
            ["Green LED", "D5 → 220 Ω resistor → LED long leg (anode); short leg → GND"],
            ["Red LED", "D6 → 220 Ω resistor → LED long leg (anode); short leg → GND"],
            ["Arduino Nano", "USB cable to the laptop (power + serial data)"]], [2, 6]),
        ("p", "Current through each LED: (5 V − about 2 V LED drop) / 220 Ω ≈ 13.6 mA, which is safe "
              "for the LED and well below the 40 mA limit of a Nano pin."),
        ("table", ["Command", "Meaning", "Green (D5)", "Red (D6)", "Arduino reply"], [
            ["R", "Ripe", "ON", "OFF", "ACK:R"], ["S", "Semi-ripe", "ON", "ON", "ACK:S"],
            ["U", "Unripe", "OFF", "ON", "ACK:U"], ["O", "Off / Unknown", "OFF", "OFF", "ACK:O"],
            ["other", "Error", "OFF", "OFF", "ERR"]], [1.3, 2, 1.5, 1.5, 2])]
    blocks += optional_photo(f, "breadboard_photo", "Figure 11: The breadboard circuit",
                             "Figure 11 (circuit photo): add the path of a photo of your "
                             "breadboard as \"breadboard_photo\" in oel_details.json.")
    blocks += [("h2", "16.5 Serial communication"), ("numbered", [
        "Python opens the Nano's COM port at 9600 baud (the same speed as Serial.begin(9600)).",
        "Opening the port resets the Nano, so Python waits 2 seconds and discards the READY line.",
        "Python sends one letter; the sketch reads it with Serial.read(), sets the pins with "
        "digitalWrite() and replies with one line (ACK... or ERR...).",
        "Errors (port busy, cable unplugged, no reply) are caught and shown as messages, so the "
        "app keeps working without the Arduino."])]

    # 17. Conclusion
    blocks += [("h1", "17. Conclusion"), ("p",
        f"A dataset of {f.n_rows} webcam samples from {f.n_fruits} physical fruits was collected "
        "and used to train four classifiers on OpenCV colour features. Splitting the data by fruit "
        "kept the test fair: the test fruits were never seen during training. "
        f"{b['name']} was selected by cross-validation and reached {b['test_acc']} accuracy and a "
        f"macro F1 of {b['test_f1']} on the unseen test fruits. The model is deployed in a "
        "Streamlit app that sends the result to an Arduino Nano, which shows it with a green and a "
        "red LED. The project shows that simple colour features can separate the ripeness stages, "
        "and that a fair, fruit-wise evaluation is needed to measure this honestly.")]

    # 18. Limitations and future work
    blocks += [("h1", "18. Limitations and Future Work"), ("h2", "Limitations"), ("bullets", [
        "Only colour is used; ripeness also depends on firmness, smell and texture.",
        "Webcam auto-exposure and white balance change the measured colours under different light.",
        f"The dataset is small ({f.n_rows} samples, {f.n_fruits} fruits), so the test set holds "
        "only a few fruits and the test scores can change with the split.",
        "Labels were given by eye, which is subjective, especially for Semi-ripe.",
        "Fruits that stay green when ripe (e.g. lime, kiwi, green apple) cannot be judged by colour."]),
        ("h2", "Future work"), ("bullets", [
        "Collect more fruits and more fruit types over several days of ripening.",
        "Use a closed box with a fixed lamp for constant lighting, and a colour reference card.",
        "Add texture features, or a small convolutional neural network if the dataset grows.",
        "Add a firmness or gas (ethylene) sensor to the Arduino for a non-colour measurement.",
        "Show the result on a small LCD or OLED display next to the LEDs."])]

    # 19. References
    blocks += [("h1", "19. References"), ("numbered", [
        "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine "
        "Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "G. Bradski, \"The OpenCV Library,\" Dr. Dobb's Journal of Software Tools, 2000.",
        "C. Rother, V. Kolmogorov and A. Blake, \"GrabCut: Interactive Foreground Extraction using "
        "Iterated Graph Cuts,\" ACM Transactions on Graphics, vol. 23, no. 3, pp. 309-314, 2004.",
        "L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
        "C. Cortes and V. Vapnik, \"Support-Vector Networks,\" Machine Learning, vol. 20, no. 3, "
        "pp. 273-297, 1995.",
        "T. Cover and P. Hart, \"Nearest Neighbor Pattern Classification,\" IEEE Transactions on "
        "Information Theory, vol. 13, no. 1, pp. 21-27, 1967.",
        "J. R. Quinlan, \"Induction of Decision Trees,\" Machine Learning, vol. 1, pp. 81-106, 1986.",
        "C. R. Harris et al., \"Array programming with NumPy,\" Nature, vol. 585, pp. 357-362, 2020.",
        "W. McKinney, \"Data Structures for Statistical Computing in Python,\" Proc. 9th Python in "
        "Science Conference, pp. 56-61, 2010.",
        "J. D. Hunter, \"Matplotlib: A 2D Graphics Environment,\" Computing in Science & "
        "Engineering, vol. 9, no. 3, pp. 90-95, 2007.",
        "Streamlit documentation, https://docs.streamlit.io",
        "pySerial documentation, https://pyserial.readthedocs.io",
        "Arduino Nano documentation, https://docs.arduino.cc/hardware/nano"])]
    return blocks


# =====================================================================
# LAB METHODOLOGY
# =====================================================================
def methodology_blocks(f):
    b = best_numbers(f)
    s = f.summary
    blocks = [title_page(f, "Lab Methodology")]
    blocks += preview_note(f)
    blocks += [
        ("h1", "1. Aim"),
        ("p", "To collect a fruit-colour dataset with a webcam, train and compare four machine-"
              "learning classifiers that predict ripeness (Unripe, Semi-ripe, Ripe), and show the "
              "prediction with LEDs on an Arduino Nano."),
        ("h1", "2. Apparatus"),
        ("table", ["Item", "Purpose"], [
            ["Laptop with built-in webcam", "Image sensor and processing"],
            ["Python " + f.python_version + " with the libraries in requirements.txt", "Software"],
            ["Arduino Nano + USB cable", "Output device"],
            ["Green LED, red LED, 2 × 220 Ω resistors, breadboard, jumper wires", "LED circuit"],
            ["White paper sheet", "Plain background for the photos"],
            [f"{f.n_fruits} {fruit(f)}s at different ripeness stages", "Samples"]], [4, 3]),
        ("h1", "3. Methodology (step by step)"),
        ("h2", "Step 1 - Data collection"),
        ("p", "Command: python collect_dataset.py. For each fruit: enter Fruit_ID, lighting and "
              "label, place the fruit in the white box, press SPACE for each photo while turning "
              "the fruit, press Q to finish."),
        ("p", f"Observation: {f.n_rows_raw} samples from {f.n_fruits} fruits were collected between "
              f"{f.date_first} and {f.date_last}."),
        class_table(f),
        ("h2", "Step 2 - Feature extraction (automatic, during collection)"),
        ("p", f"For each photo: centre box → GrabCut background removal → 5 × 5 Gaussian blur → "
              f"RGB and HSV of the fruit pixels → {len(FEATURE_COLUMNS)} features written to "
              "dataset/collected_data.csv."),
        ("h2", "Step 3 - Data analysis and visualisation"),
        ("p", "Command: python train_model.py (the first part prints the analysis and saves the "
              "graphs 1-5 in results/)."),
        ("bullets", [f"Missing values: {f.missing_values}", f"Duplicate rows: {f.duplicates}",
                     "Graphs: class distribution, feature box plots, two scatter plots, "
                     "correlation heatmap."]),
        ("h2", "Step 4 - Preprocessing"),
        ("p", f"Remove missing / invalid / duplicate rows ({f.n_rows_raw} → {f.n_rows}); choose "
              f"{len(MODEL_FEATURES)} features as X and Ripeness_Label as y; scale features for "
              "KNN and SVM inside a pipeline."),
        ("h2", "Step 5 - Train / test split by Fruit_ID"),
        ("p", f"GroupShuffleSplit with 25% of the fruits in the test set: {s['train_n']} training "
              f"samples and {s['test_n']} test samples. No fruit appears in both sets."),
        ("h2", "Step 6 - Training and model selection"),
        ("p", "KNN (k = 5), Decision Tree (max_depth = 5), Random Forest (100 trees) and SVM (RBF) "
              "are compared with 20 repeated group cross-validation splits of the training set "
              "(macro F1). The highest mean CV F1 selects the model."),
        ("h2", "Step 7 - Testing and evaluation"),
        ("p", "Each model predicts the test set once; accuracy, precision, recall, F1 and the "
              "confusion matrix are calculated. Graphs 6-8 and results_summary.md are saved."),
        comparison_table(f),
        ("h2", "Step 8 - Deployment"),
        ("p", "The best model is saved to models/ripeness_model.joblib and loaded by the Streamlit "
              "app (streamlit run app.py). Upload arduino/fruit_ripeness/fruit_ripeness.ino to the "
              "Nano, connect it on the Arduino page, then detect fruits."),
        ("h1", "4. Result"),
        ("p", f"{b['name']} was selected (CV F1 {b['cv']} ± {b['cv_std']}) and achieved a test "
              f"accuracy of {b['test_acc']} and a macro F1-score of {b['test_f1']} on fruits not "
              "used for training."),
        ("h1", "5. Precautions"),
        ("bullets", [
            "Use the same white background and keep the fruit inside the box for every photo.",
            "Give every physical fruit its own Fruit_ID and never reuse it for another fruit.",
            "Avoid strong shadows and coloured light; record the lighting condition.",
            "Keep the Arduino Serial Monitor closed while Python uses the COM port.",
            "Always use the 220 Ω resistors; never connect an LED directly to a pin.",
            "Re-run train_model.py after adding new samples, before reporting any result."]),
    ]
    return blocks


# =====================================================================
# VIVA QUESTIONS
# =====================================================================
def viva_blocks(f):
    b = best_numbers(f)
    s = f.summary
    fr = fruit(f)
    counts = ", ".join(f"{label}: {n}" for label, n in f.class_counts.items())
    top3 = ", ".join(name for name, _ in s["importance"][:3]) or "see Figure 9"
    error_text = (f"The most common mistake was {f.top_error[0]} predicted as {f.top_error[1]} "
                  f"({f.top_error[2]} samples)." if f.top_error else
                  "There were no mistakes on the test set.")
    gap = float(f.best_row["Train_Accuracy"]) - float(f.best_row["Test_Accuracy"])

    sections = [
        ("A. Project and dataset", [
            ("What does your project do?",
             f"It photographs a {fr} with the laptop webcam, measures its colour with OpenCV, and a "
             "trained model classifies it as Unripe, Semi-ripe or Ripe. The result is shown in a "
             "Streamlit app and on two LEDs driven by an Arduino Nano."),
            ("Why did you use a webcam instead of the TCS3200 colour sensor?",
             "A webcam measures thousands of pixels at once instead of one spot, needs no extra "
             "sensor, and the saved photos prove the dataset was collected by me."),
            ("How many samples and fruits are in your dataset?",
             f"{f.n_rows} samples (after cleaning) from {f.n_fruits} physical fruits. Per class: {counts}."),
            ("How did you collect the data?",
             "With collect_dataset.py: I typed the Fruit_ID, lighting and label, put the fruit in "
             "the white box and pressed SPACE for each photo while turning the fruit. Each photo is "
             "saved and one CSV row of features is added."),
            ("How did you decide the labels?",
             "By the peel colour: mostly green = Unripe, green mixed with ripe colour = Semi-ripe, "
             "fully ripe colour = Ripe. It is human labelling, so Semi-ripe is the most subjective."),
            ("What is the difference between Sample_ID and Fruit_ID?",
             "Sample_ID numbers every photo. Fruit_ID identifies the physical fruit; many photos "
             "share one Fruit_ID."),
            ("Is your dataset balanced?",
             f"Class counts are {counts}. Because they are not equal I use class_weight='balanced' "
             "and report macro F1, not only accuracy."),
            ("What lighting conditions did you use?",
             ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in f.lighting_counts.items()) + "."),
            ("Is this supervised or unsupervised learning? Classification or regression?",
             "Supervised, because every sample has a correct label. Classification, because the "
             "answer is a category (three classes)."),
            ("What is a CSV file?",
             "A plain-text table: one row per line, columns separated by commas. pandas reads it "
             "with read_csv()."),
        ]),
        ("B. Image processing and features", [
            ("What are features and labels in your project?",
             f"Features (X) are the colour numbers: {len(FEATURE_COLUMNS)} are saved, the model uses "
             f"{len(MODEL_FEATURES)}. The label (y) is Ripeness_Label."),
            ("Why do you use both RGB and HSV?",
             "RGB is how the camera stores colour. HSV separates the colour (hue) from its strength "
             "(saturation) and brightness (value), so it changes less when the light changes."),
            ("Why is OpenCV hue 0-179 and not 0-360?",
             "OpenCV stores hue in one byte, so it divides the degrees by 2."),
            ("What is GrabCut and why do you use it?",
             "An OpenCV method that separates an object from its background. Everything outside the "
             "box is treated as background; GrabCut removes those colours inside the box, so only "
             "fruit pixels are measured."),
            ("Why do you blur the image?",
             "A 5 × 5 Gaussian blur removes small random camera noise, so the averages are stable."),
            ("What is a 'coloured' pixel?",
             f"A fruit pixel with saturation > {MIN_SATURATION} and value > {MIN_BRIGHTNESS}. Grey, "
             "white and very dark pixels have no reliable hue, so they are not counted in the "
             "colour percentages."),
            ("Why does red use two hue ranges?",
             "Red sits at both ends of the hue circle (0-10 and 160-179), so both ranges are counted."),
            ("What does Dark_Percent measure?",
             f"The % of fruit pixels with value below {DARK_BRIGHTNESS}: brown or black peel of an "
             "over-ripe fruit."),
            ("Why does the model not use Mean_H and Std_H?",
             "Hue is unreliable for dark or grey pixels and red wraps around 0/179. The colour "
             "percentages carry the same information more safely, so the two hue features stay in "
             "the CSV but are not used for training."),
            ("Why is the same extract_features() used everywhere?",
             "So training and prediction measure colour in exactly the same way; otherwise the "
             "model would see different numbers in the app than in training."),
        ]),
        ("C. Machine learning and training", [
            ("Explain KNN.",
             "To classify a new sample, find the k = 5 training samples with the closest feature "
             "values and take a majority vote. It needs scaled features."),
            ("Explain the Decision Tree.",
             "A flowchart of yes/no questions on the features. max_depth = 5 stops it from "
             "memorising the training data."),
            ("Explain Random Forest.",
             "100 decision trees, each trained on a random part of the data and features. The "
             "trees vote, which reduces the mistakes of a single tree."),
            ("Explain SVM.",
             "It finds the boundary with the widest margin between classes. The RBF kernel lets "
             "the boundary curve. It needs scaled features."),
            ("Why scale features for KNN and SVM but not for trees?",
             "KNN and SVM use distances, so a 0-255 feature would outweigh a 0-30 feature. Trees "
             "compare one feature at a time with a threshold, so scale does not matter."),
            ("Why is the scaler inside a pipeline?",
             "So it learns the mean and standard deviation from the training data only. Fitting it "
             "on all data would leak test information."),
            ("What is data leakage and how did you prevent it?",
             "Test information reaching training. Photos of the same fruit are almost identical, so "
             "I split by Fruit_ID (GroupShuffleSplit): all photos of a fruit are on one side."),
            ("Why not train_test_split?",
             "It splits rows at random, so photos of one fruit could be in both sets and the test "
             "score would be too high."),
            ("What test size did you use?",
             f"25% of the fruits: {s['train_n']} training and {s['test_n']} test samples."),
            ("What is cross-validation and how did you use it?",
             "Checking the model several times on different parts of the training data. I used 20 "
             "random group splits (75% learn / 25% check) and averaged the macro F1."),
            ("How did you choose the best model?",
             f"Highest mean cross-validation F1: {b['name']} with {b['cv']} ± {b['cv_std']}. The "
             "test set was not used for choosing."),
            ("What does class_weight='balanced' do?",
             "It makes mistakes on a smaller class count more during training, so the model does "
             "not ignore that class."),
        ]),
        ("D. Evaluation and results", [
            ("What accuracy did your best model get?",
             f"{b['name']}: test accuracy {b['test_acc']}, macro F1 {b['test_f1']}, macro precision "
             f"{b['precision']}, macro recall {b['recall']}."),
            ("Define precision, recall and F1.",
             "Precision: of the samples predicted as a class, how many were right. Recall: of the "
             "samples of a class, how many were found. F1 = 2PR / (P + R)."),
            ("Why report macro F1 and not only accuracy?",
             "With unequal classes a model can get high accuracy by favouring the biggest class. "
             "Macro F1 treats each class equally."),
            ("What does your confusion matrix show?",
             f"{f.conf_correct} of {f.conf_total} test samples are on the diagonal (correct). {error_text}"),
            ("Is your model overfitting?",
             f"Train accuracy {b['train_acc']} vs. test accuracy {b['test_acc']}: a gap of "
             f"{gap * 100:.1f} percentage points. A large gap means overfitting."),
            ("Which features were most important?",
             f"According to the Random Forest: {top3}."),
            ("Which class is hardest and why?",
             "Semi-ripe is usually hardest because its colour lies between the other two and its "
             "label is the most subjective. My per-class recall is in the report, Section 14."),
            ("How is the confidence calculated?",
             "predict_proba() gives a probability per class; the highest is the confidence. For "
             "Random Forest it is the share of trees voting for that class."),
            ("What happens if the confidence is low?",
             "Below 50% the app says Unknown and sends O, so both LEDs turn off."),
        ]),
        ("E. Arduino, serial communication and the app", [
            ("How does Python talk to the Arduino?",
             "Over USB, which appears as a COM port. pySerial opens it at 9600 baud, sends one "
             "letter (R, S, U or O) and reads one reply line."),
            ("What is baud rate and why 9600?",
             "Bits per second. Both sides must match; 9600 is standard and fast enough for one letter."),
            ("Why does Python wait 2 seconds after connecting?",
             "Opening the port resets the Nano; it needs about 2 seconds to restart."),
            ("Which pins did you use?",
             "D5 for the green LED and D6 for the red LED, each through a 220 Ω resistor to GND."),
            ("Why 220 Ω resistors?",
             "(5 V − 2 V) / 220 Ω ≈ 13.6 mA: bright enough and safe for the LED and the Nano pin."),
            ("What do the LEDs show for each class?",
             "Ripe: green only. Semi-ripe: green and red. Unripe: red only. Unknown: both off."),
            ("What does the Arduino do with an unknown letter?",
             "Turns both LEDs off and replies ERR."),
            ("What happens if the Arduino is unplugged during the demo?",
             "The serial error is caught and shown as a message; the app keeps working without LEDs."),
            ("Why save the model with joblib?",
             "So training happens once and the app loads the trained model instantly."),
            ("What does the Streamlit app do?",
             "It takes a photo (webcam, upload, link or test image), lets the user draw a box "
             "around the fruit, predicts, shows the confidence and LED state, sends the command to "
             "the Arduino and keeps a history."),
            ("What are the limitations of your project?",
             "Colour only, sensitive to lighting, a small dataset, subjective labels, and fruits "
             "that stay green when ripe cannot be judged."),
            ("How could you improve it?",
             "More fruits and fruit types, a lighting box, texture features or a small CNN, and a "
             "firmness or gas sensor."),
        ]),
    ]

    blocks = [title_page(f, "Viva Questions and Answers")]
    blocks += preview_note(f)
    blocks.append(("p", "The answers use the real numbers from my dataset and training run. "
                        "Read them together with the code."))
    number = 1
    for heading, questions in sections:
        blocks.append(("h1", heading))
        for question, answer in questions:
            blocks.append(("qa", number, question, answer))
            number += 1
    return blocks


# =====================================================================
# DEMONSTRATION GUIDE
# =====================================================================
def demo_blocks(f):
    b = best_numbers(f)
    blocks = [title_page(f, "Demonstration Guide")]
    blocks += preview_note(f)
    blocks += [
        ("h1", "1. Before the demonstration (the day before)"),
        ("bullets", [
            "Charge the laptop and bring the USB cable, the Arduino Nano on its breadboard and "
            f"{fruit(f)}s of all three stages (Unripe, Semi-ripe, Ripe), plus the white sheet.",
            "Open the project folder and check that the app starts (run_app.bat, or the commands below).",
            "Upload arduino/fruit_ripeness/fruit_ripeness.ino to the Nano once with the Arduino IDE "
            "(Board: Arduino Nano; Processor: ATmega328P or ATmega328P (Old Bootloader)).",
            "Test the LEDs with  python test_arduino.py  (type R, S, U, O).",
            "Close the Arduino Serial Monitor - only one program can use the COM port.",
            "Open results/results_summary.md so the real numbers are ready to show."]),
        ("h1", "2. Starting the system"),
        ("code", "cd OEL_Source_Code\n"
                 "pip install -r requirements.txt        (first time only)\n"
                 "streamlit run app.py\n\n"
                 "or simply double-click  run_app.bat"),
        ("p", "The app opens in the browser at http://localhost:8501."),
        ("h1", "3. Demonstration script (about 8-10 minutes)"),
        ("table", ["Time", "Show", "Say"], [
            ["0:00", "Dashboard page", "Project aim, three classes, the model in use."],
            ["1:00", "Dataset folder + CSV", f"{f.n_rows} samples from {f.n_fruits} fruits that I "
             "collected with the webcam; one row = one photo, 15 colour features."],
            ["2:30", "How it works page", "Box → GrabCut → blur → RGB/HSV features → model → LEDs."],
            ["3:30", "Evaluation page", f"Four models compared; {b['name']} chosen by cross-validation; "
             f"test accuracy {b['test_acc']}, macro F1 {b['test_f1']}; confusion matrix; "
             "split by Fruit_ID to avoid leakage."],
            ["5:00", "Arduino page", "Choose the COM port, Connect, send R / S / U / O manually."],
            ["6:00", "Detect page (webcam)", "One fruit of each stage: take photo, draw the box, "
             "Detect; point at the LEDs."],
            ["8:30", "History page", "All predictions of the demo, downloadable as CSV."]],
         [1, 2.5, 6]),
        ("h1", "4. Live detection - step by step"),
        ("numbered", [
            "Arduino page: select the COM port of the Nano and click Connect (the tag turns green).",
            "Detect page: choose Webcam, hold the fruit in front of the camera on the white sheet, "
            "click Take Photo.",
            "Drag the box tightly around the fruit (no table, hand or leaves inside).",
            "Click Detect and read out the class and confidence; show the LEDs.",
            "Open 'What the model saw' to show the fruit mask from GrabCut."]),
        ("h1", "5. What the LEDs must show"),
        ("table", ["Prediction", "Command", "Green LED (D5)", "Red LED (D6)"], [
            ["Ripe", "R", "ON", "OFF"], ["Semi-ripe", "S", "ON", "ON"],
            ["Unripe", "U", "OFF", "ON"], ["Unknown (confidence < 50%)", "O", "OFF", "OFF"]],
         [3, 1.5, 2, 2]),
        ("h1", "6. Numbers to quote (from my own training run)"),
        comparison_table(f),
        ("p", f"Best model: **{b['name']}** - test accuracy **{b['test_acc']}**, macro F1 "
              f"**{b['test_f1']}** on {f.summary['test_n']} test samples from fruits never seen in "
              "training."),
        ("note", "Live predictions in the demo can differ from the test results: the lighting in "
                 "the room is different from the collection set-up. If a prediction is wrong, say "
                 "so honestly and explain why (lighting, box placement, in-between ripeness)."),
        ("h1", "7. Troubleshooting"),
        ("table", ["Problem", "Fix"], [
            ["Camera does not show in the browser", "Click the lock icon in the address bar → "
             "Camera → Allow, then reload the page. Close other apps using the camera."],
            ["No COM port listed", "Check the USB cable (must be a data cable); install the CH340 "
             "driver for clone Nanos; click Refresh."],
            ["'Could not connect' / port busy", "Close the Arduino IDE Serial Monitor and any other "
             "program using the port, then Connect again."],
            ["No reply from Arduino", "The sketch is not uploaded: upload fruit_ripeness.ino again."],
            ["Upload error 'not in sync'", "Tools → Processor → ATmega328P (Old Bootloader); remove "
             "wires from D0/D1 while uploading."],
            ["LED never lights", "LED is reversed (long leg to the resistor side) or wired to the "
             "wrong pin; test with test_arduino.py."],
            ["Prediction looks wrong", "Draw the box tightly around the fruit; use the white "
             "sheet; avoid coloured light and shadows."]], [3, 6]),
        ("h1", "8. After the demonstration"),
        ("bullets", ["Click Disconnect on the Arduino page (turns the LEDs off).",
                     "Download the History CSV if the examiner wants a record.",
                     "Close the terminal window to stop the app."]),
    ]
    return blocks


# =====================================================================
# README
# =====================================================================
def readme_text(f):
    b = best_numbers(f)
    lines = [
        "# Fruit Ripeness Detection Using Webcam and Arduino Nano - OEL Deliverables", "",
    ]
    if f.preview:
        lines += ["> **PREVIEW ONLY - built from practice web photos to check the layout. "
                  "NOT the OEL submission.**", ""]
    lines += [
        f"Student: {detail(f, 'student_name')}  ",
        f"Registration no.: {detail(f, 'registration_no')}  ",
        f"Generated: {f.generated}", "",
        "## Contents", "",
        "| File / folder | What it is |", "|---|---|",
        f"| `fruit_ripeness_dataset.csv` | The self-collected dataset: {f.n_rows_raw} rows, "
        f"{len(f.raw.columns)} columns ({len(FEATURE_COLUMNS)} colour features + label) |",
        "| `OEL_Project_Report.docx` / `.pdf` | Full project report (same content in both) |",
        "| `OEL_Lab_Methodology.docx` | Step-by-step lab methodology with observations |",
        "| `OEL_Viva_Questions.docx` | Viva questions with answers |",
        "| `OEL_Demonstration_Guide.docx` | How to run and present the live demo |",
        "| `OEL_Source_Code/` | Complete source code, Arduino sketch, trained model, results and "
        "the dataset photos |",
        "", "## Key results (from train_model.py on the collected dataset)", "",
        f"- Samples: {f.n_rows} (after cleaning) from {f.n_fruits} physical fruits",
        "- Samples per class: " + ", ".join(f"{k} {v}" for k, v in f.class_counts.items()),
        f"- Train / test split by Fruit_ID: {f.summary['train_n']} / {f.summary['test_n']} samples",
        f"- Best model (cross-validation F1): **{b['name']}**",
        f"- Test accuracy: **{b['test_acc']}**, macro F1: **{b['test_f1']}**", "",
        "| Model | CV F1 | Train acc. | Test acc. | Test F1 |", "|---|---|---|---|---|",
    ]
    for _, r in f.comparison.iterrows():
        lines.append(f"| {r['Model']} | {num(r['CV_F1_Mean'])} | {num(r['Train_Accuracy'])} | "
                     f"{num(r['Test_Accuracy'])} | {num(r['Test_F1'])} |")
    lines += [
        "", "## How to run the source code", "",
        "1. Install Python 3.12 or newer (tick *Add python.exe to PATH*).",
        "2. Open a terminal in `OEL_Source_Code/` and run:", "",
        "```", "pip install -r requirements.txt", "streamlit run app.py", "```", "",
        "   or double-click `run_app.bat`.",
        "3. Upload `arduino/fruit_ripeness/fruit_ripeness.ino` to the Arduino Nano "
        "(green LED on D5, red LED on D6, each with a 220 ohm resistor), then connect it on the "
        "app's Arduino page.", "",
        "To repeat the experiment: `python collect_dataset.py` (collect), `python train_model.py` "
        "(analyse, train and evaluate - writes `results/`).", "",
        "## Where the numbers come from", "",
        "Every number in these documents was read from `dataset/collected_data.csv`, "
        "`results/model_comparison.csv` and `results/results_summary.md`, which `train_model.py` "
        "produced from the collected dataset. The documents were generated with "
        "`oel_deliverables/make_deliverables.py`, which refuses to run if the results are older "
        "than the dataset or come from the practice model.", "",
    ]
    return "\n".join(lines)
