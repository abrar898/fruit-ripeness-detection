"""
train_model.py
--------------
STEP 2 of the project: analyse the dataset, train models, evaluate them.

It follows the standard Machine Learning lab methodology:
  1. Load the CSV (pandas)
  2. Data analysis: info, missing values, duplicates, class balance
  3. Exploratory Data Analysis (EDA): graphs saved in results/
  4. Preprocessing: clean data, choose features (X) and label (y)
  5. Split into training and testing sets BY FRUIT_ID (no data leakage)
  6. Train KNN, Decision Tree, Random Forest and SVM
  7. Compare them with cross-validation on the TRAINING set, pick the best
  8. Evaluate every model on the TESTING set
  9. Save the best model to models/ripeness_model.joblib

Run it with:   python train_model.py
All numbers it prints come from YOUR dataset. Nothing is made up.
"""

import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # save graphs to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.image_processing import FEATURE_COLUMNS, MODEL_FEATURES

# ---------- Settings ----------
BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_FOLDER, "dataset", "collected_data.csv")
RESULTS_FOLDER = os.path.join(BASE_FOLDER, "results")
MODEL_PATH = os.path.join(BASE_FOLDER, "models", "ripeness_model.joblib")
MODEL_TAG = ""

# Optional: python train_model.py practice_web/practice_data.csv
# trains on another CSV (e.g. the practice web photos). Its graphs go to
# results/practice/ so they never mix with the real results.
if len(sys.argv) > 1:
    CSV_PATH = os.path.abspath(sys.argv[1])
    RESULTS_FOLDER = os.path.join(BASE_FOLDER, "results", "practice")
    MODEL_TAG = " (PRACTICE - web photos, not the OEL dataset)"

LABELS = ["Unripe", "Semi-ripe", "Ripe"]   # fixed order for all tables/graphs
TEST_SIZE = 0.25                           # 25% of the FRUITS go to testing
RANDOM_STATE = 42                          # makes results repeatable
CV_REPEATS = 20                            # number of cross-validation splits


def save_figure(file_name):
    """Save the current matplotlib figure into the results folder."""
    path = os.path.join(RESULTS_FOLDER, file_name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Graph saved: {os.path.relpath(path, BASE_FOLDER)}")


# =====================================================================
# 1. LOAD THE DATASET
# =====================================================================
def load_dataset():
    print("\n========== 1. LOADING THE DATASET ==========")
    if not os.path.exists(CSV_PATH):
        raise SystemExit("No dataset found. Run  python collect_dataset.py  first.")

    data = pd.read_csv(CSV_PATH)
    if len(data) == 0:
        raise SystemExit("The CSV is empty. Collect some samples first.")

    print(f"Loaded {len(data)} rows and {len(data.columns)} columns from {CSV_PATH}")
    print("\nFirst 5 rows:")
    print(data.head())
    return data


# =====================================================================
# 2. DATA ANALYSIS
# =====================================================================
def analyse_dataset(data):
    print("\n========== 2. DATA ANALYSIS ==========")
    print("\nColumn information:")
    data.info()

    print("\nMissing values in each column:")
    print(data.isnull().sum())

    # Duplicate = two rows with exactly the same feature values and label.
    duplicate_count = data.duplicated(subset=FEATURE_COLUMNS + ["Ripeness_Label"]).sum()
    print(f"\nDuplicate rows: {duplicate_count}")

    print("\nSamples per class:")
    print(data["Ripeness_Label"].value_counts())

    print(f"\nNumber of different physical fruits (Fruit_ID): {data['Fruit_ID'].nunique()}")
    print("\nSamples per fruit and class:")
    print(pd.crosstab(data["Fruit_ID"], data["Ripeness_Label"]))

    print("\nSamples per lighting condition:")
    print(data["Lighting"].value_counts())

    print("\nStatistical summary of the features:")
    print(data[FEATURE_COLUMNS].describe().round(2))

    print("\nAverage feature values for each class:")
    print(data.groupby("Ripeness_Label")[FEATURE_COLUMNS].mean().round(2))


# =====================================================================
# 3. EXPLORATORY DATA ANALYSIS (GRAPHS)
# =====================================================================
def make_eda_graphs(data):
    print("\n========== 3. EXPLORATORY DATA ANALYSIS (graphs) ==========")
    colors = {"Unripe": "tab:green", "Semi-ripe": "tab:orange", "Ripe": "tab:red"}
    present_labels = [label for label in LABELS if label in data["Ripeness_Label"].values]

    # (a) Class distribution: is the dataset balanced?
    counts = data["Ripeness_Label"].value_counts().reindex(present_labels)
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values, color=[colors[l] for l in counts.index])
    plt.title("Number of samples per class")
    plt.ylabel("Samples")
    for i, value in enumerate(counts.values):
        plt.text(i, value, str(value), ha="center", va="bottom")
    save_figure("1_class_distribution.png")

    # (b) Box plot of every feature for each class.
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    axes = axes.flatten()
    for i, feature in enumerate(FEATURE_COLUMNS):
        values = [data[data["Ripeness_Label"] == label][feature] for label in present_labels]
        axes[i].boxplot(values, tick_labels=present_labels)
        axes[i].set_title(feature)
    for j in range(len(FEATURE_COLUMNS), len(axes)):
        axes[j].axis("off")   # hide empty boxes
    fig.suptitle("Feature values for each ripeness class")
    save_figure("2_feature_boxplots.png")

    # (c) Scatter plots: two features at a time, coloured by class.
    for x_feature, y_feature, file_name in [
        ("Mean_H", "Mean_S", "3_scatter_hue_vs_saturation.png"),
        ("Mean_R", "Mean_G", "4_scatter_red_vs_green.png"),
    ]:
        plt.figure(figsize=(6, 5))
        for label in present_labels:
            part = data[data["Ripeness_Label"] == label]
            plt.scatter(part[x_feature], part[y_feature], label=label,
                        color=colors[label], alpha=0.7)
        plt.xlabel(x_feature)
        plt.ylabel(y_feature)
        plt.title(f"{x_feature} vs {y_feature}")
        plt.legend()
        save_figure(file_name)

    # (d) Correlation heatmap: which features move together?
    correlation = data[FEATURE_COLUMNS].corr()
    plt.figure(figsize=(10, 8))
    plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS, rotation=90)
    plt.yticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS)
    for row in range(len(FEATURE_COLUMNS)):
        for col in range(len(FEATURE_COLUMNS)):
            plt.text(col, row, f"{correlation.iloc[row, col]:.1f}",
                     ha="center", va="center", fontsize=7)
    plt.title("Correlation between features")
    save_figure("5_correlation_heatmap.png")


# =====================================================================
# 4. PREPROCESSING
# =====================================================================
def preprocess(data):
    print("\n========== 4. PREPROCESSING ==========")
    rows_before = len(data)

    # Remove rows with missing feature values or missing labels.
    data = data.dropna(subset=FEATURE_COLUMNS + ["Ripeness_Label", "Fruit_ID"])

    # Keep only the three valid labels (removes typing mistakes).
    data = data[data["Ripeness_Label"].isin(LABELS)]

    # Remove exact duplicate measurements.
    data = data.drop_duplicates(subset=FEATURE_COLUMNS + ["Ripeness_Label"])

    print(f"Rows before cleaning: {rows_before},  after cleaning: {len(data)}")

    # Feature selection: Mean_H and Std_H stay in the CSV and the graphs, but the
    # model does not use them. Hue is unreliable for dark/grey pixels (black peel
    # gets a random "blue" hue) and red wraps around 0/179. The colour
    # percentages describe the same colour information more reliably.
    X = data[MODEL_FEATURES]           # features (inputs)
    y = data["Ripeness_Label"]         # label (the answer we want to predict)
    groups = data["Fruit_ID"]          # which physical fruit each row came from
    print(f"Features used by the model ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
    print("Not used by the model (kept in the CSV): Mean_H, Std_H - hue is unreliable "
          "for dark peel")
    print("Note: feature SCALING (StandardScaler) is done inside the KNN and SVM")
    print("pipelines, so it is learned from the training data only.")
    return data, X, y, groups


# =====================================================================
# 5. TRAIN / TEST SPLIT BY FRUIT_ID
# =====================================================================
def split_by_fruit(X, y, groups):
    print("\n========== 5. TRAIN / TEST SPLIT (grouped by Fruit_ID) ==========")
    if groups.nunique() < 4:
        raise SystemExit("You need at least 4 different fruits (Fruit_IDs) to make a "
                         "fair train/test split. Collect more fruits.")

    # All photos of one fruit go to the SAME side (train OR test).
    # We try different random splits until both sides contain every class.
    for seed in range(200):
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        train_index, test_index = next(splitter.split(X, y, groups))
        train_classes = set(y.iloc[train_index])
        test_classes = set(y.iloc[test_index])
        if train_classes == set(y) and test_classes == set(y):
            break
    else:
        print("WARNING: could not find a split where the test set has every class.")
        print("Collect more different fruits for the missing class.")

    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    groups_train, groups_test = groups.iloc[train_index], groups.iloc[test_index]

    print(f"Training samples: {len(X_train)}  from fruits {sorted(groups_train.unique())}")
    print(f"Testing samples:  {len(X_test)}  from fruits {sorted(groups_test.unique())}")
    shared = set(groups_train) & set(groups_test)
    print(f"Fruits in BOTH sets (should be none): {sorted(shared) if shared else 'none'}")
    print("\nClass counts  ->  train:", y_train.value_counts().to_dict(),
          "  test:", y_test.value_counts().to_dict())
    return X_train, X_test, y_train, y_test, groups_train


# =====================================================================
# 6. THE MODELS
# =====================================================================
def create_models():
    # KNN and SVM use distances, so features must be on the same scale
    # -> StandardScaler first. Trees do not need scaling.
    # class_weight="balanced": if one class has fewer samples, mistakes on that
    # class count more, so the model does not simply ignore the small class.
    # (KNN has no class_weight option; it is used as it is.)
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "SVM": make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", probability=True, class_weight="balanced",
                                 random_state=RANDOM_STATE)),
    }


def get_scores(y_true, y_pred):
    """Accuracy, precision, recall and F1 (macro = average over the 3 classes)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# =====================================================================
# 7 + 8. TRAIN, CROSS-VALIDATE AND TEST EVERY MODEL
# =====================================================================
def train_and_compare(models, X_train, X_test, y_train, y_test, groups_train):
    print("\n========== 6-8. TRAINING AND COMPARING MODELS ==========")
    # Cross-validation: 20 different random splits of the TRAINING fruits into
    # "learn" (75%) and "check" (25%) parts. All photos of one fruit stay together.
    # Averaging 20 checks is much less affected by luck than a single check.
    cv_splitter = GroupShuffleSplit(n_splits=CV_REPEATS, test_size=0.25,
                                    random_state=RANDOM_STATE)
    print(f"Cross-validation: {CV_REPEATS} random group splits of the TRAINING set only")

    table_rows = []
    for name, model in models.items():
        # Cross-validation: train/check several times on different groups of
        # training fruits. Used to CHOOSE the model (the test set stays unseen).
        cv_scores = cross_val_score(model, X_train, y_train, groups=groups_train,
                                    cv=cv_splitter, scoring="f1_macro")

        model.fit(X_train, y_train)                      # final training
        train_scores = get_scores(y_train, model.predict(X_train))
        test_scores = get_scores(y_test, model.predict(X_test))

        table_rows.append({
            "Model": name,
            "CV_F1_Mean": cv_scores.mean(),
            "CV_F1_Std": cv_scores.std(),
            "Train_Accuracy": train_scores["Accuracy"],
            "Test_Accuracy": test_scores["Accuracy"],
            "Test_Precision": test_scores["Precision"],
            "Test_Recall": test_scores["Recall"],
            "Test_F1": test_scores["F1"],
        })
        print(f"  {name:14s} CV F1 = {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})"
              f" | train acc = {train_scores['Accuracy']:.3f}"
              f" | test acc = {test_scores['Accuracy']:.3f}")

    comparison = pd.DataFrame(table_rows).round(3)
    comparison.to_csv(os.path.join(RESULTS_FOLDER, "model_comparison.csv"), index=False)
    print("\nModel comparison table (also saved as model_comparison.csv in the results folder):")
    print(comparison.to_string(index=False))

    # Bar chart comparing the models.
    x = np.arange(len(comparison))
    plt.figure(figsize=(9, 5))
    plt.bar(x - 0.3, comparison["CV_F1_Mean"], 0.2, label="Cross-val F1 (train)")
    plt.bar(x - 0.1, comparison["Train_Accuracy"], 0.2, label="Train accuracy")
    plt.bar(x + 0.1, comparison["Test_Accuracy"], 0.2, label="Test accuracy")
    plt.bar(x + 0.3, comparison["Test_F1"], 0.2, label="Test F1")
    plt.xticks(x, comparison["Model"])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model comparison")
    plt.legend(loc="lower right")
    save_figure("6_model_comparison.png")
    return comparison


# =====================================================================
# 9. DETAILED EVALUATION OF THE BEST MODEL
# =====================================================================
def evaluate_best_model(best_name, best_model, X_test, y_test, models):
    print(f"\n========== 9. DETAILED EVALUATION OF THE BEST MODEL: {best_name} ==========")
    y_pred = best_model.predict(X_test)
    labels_present = [l for l in LABELS if l in set(y_test) | set(y_pred)]

    report = classification_report(y_test, y_pred, labels=labels_present, zero_division=0)
    print("\nClassification report (testing set):")
    print(report)

    matrix = confusion_matrix(y_test, y_pred, labels=labels_present)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(matrix, index=labels_present, columns=labels_present))

    ConfusionMatrixDisplay(matrix, display_labels=labels_present).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {best_name} (test set)")
    save_figure("7_confusion_matrix.png")

    # Feature importance from the Random Forest: which colours matter most?
    forest = models["Random Forest"]
    importance = pd.Series(forest.feature_importances_, index=MODEL_FEATURES).sort_values()
    plt.figure(figsize=(7, 5))
    plt.barh(importance.index, importance.values)
    plt.xlabel("Importance")
    plt.title("Feature importance (Random Forest)")
    save_figure("8_feature_importance.png")

    return report, matrix, labels_present, importance


def write_summary(data, comparison, best_name, report, matrix, labels_present,
                  importance, y_train, y_test, warnings):
    """Write results/results_summary.md - copy these REAL numbers into the report."""
    lines = ["# Results summary (generated by train_model.py)", ""]
    lines.append(f"- Total samples after cleaning: {len(data)}")
    lines.append(f"- Physical fruits (Fruit_ID): {data['Fruit_ID'].nunique()}")
    lines.append(f"- Samples per class: {data['Ripeness_Label'].value_counts().to_dict()}")
    lines.append(f"- Training samples: {len(y_train)}, testing samples: {len(y_test)}")
    lines.append(f"- Best model (highest cross-validation F1): **{best_name}**")
    lines.append("")
    lines.append("## Model comparison")
    lines.append("")
    lines.append("| " + " | ".join(comparison.columns) + " |")
    lines.append("|" + "---|" * len(comparison.columns))
    for _, row in comparison.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    lines.append("")
    lines.append(f"## Classification report ({best_name}, test set)")
    lines.append("")
    lines.append("```")
    lines.append(report)
    lines.append("```")
    lines.append("## Confusion matrix (rows = actual, columns = predicted)")
    lines.append("")
    lines.append("```")
    lines.append(pd.DataFrame(matrix, index=labels_present, columns=labels_present).to_string())
    lines.append("```")
    lines.append("## Feature importance (Random Forest, highest first)")
    lines.append("")
    for name, value in importance.sort_values(ascending=False).items():
        lines.append(f"- {name}: {value:.3f}")
    if warnings:
        lines.append("")
        lines.append("## Warnings about the dataset")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")

    with open(os.path.join(RESULTS_FOLDER, "results_summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"\nSummary saved: {os.path.relpath(RESULTS_FOLDER, BASE_FOLDER)}/results_summary.md")


def check_dataset_size(data):
    """Return a list of honest warnings if the dataset is small or unbalanced."""
    warnings = []
    counts = data["Ripeness_Label"].value_counts()
    for label in LABELS:
        if counts.get(label, 0) < 30:
            warnings.append(f"Class '{label}' has only {counts.get(label, 0)} samples "
                            f"(aim for at least 30).")
    if len(counts) > 0 and counts.max() > 2 * counts.min():
        warnings.append("Classes are unbalanced (largest class is more than twice the "
                        "smallest). Look at F1-score, not only accuracy.")
    if data["Fruit_ID"].nunique() < 8:
        warnings.append(f"Only {data['Fruit_ID'].nunique()} different fruits. The test set "
                        "contains very few fruits, so test scores can change a lot.")
    return warnings


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    data = load_dataset()
    analyse_dataset(data)
    make_eda_graphs(data)
    data, X, y, groups = preprocess(data)

    warnings = check_dataset_size(data)
    if warnings:
        print("\n!!! DATASET WARNINGS !!!")
        for warning in warnings:
            print("  -", warning)

    X_train, X_test, y_train, y_test, groups_train = split_by_fruit(X, y, groups)
    models = create_models()
    comparison = train_and_compare(models, X_train, X_test, y_train, y_test, groups_train)

    # Choose the model with the best CROSS-VALIDATION F1 (not the test score),
    # so the test set remains a fair, unseen final check.
    best_name = comparison.sort_values("CV_F1_Mean", ascending=False).iloc[0]["Model"]
    best_model = models[best_name]
    print(f"\nBest model by cross-validation F1: {best_name}")

    report, matrix, labels_present, importance = evaluate_best_model(
        best_name, best_model, X_test, y_test, models)

    # Save the model together with the information needed to use it later.
    joblib.dump({"model": best_model, "model_name": best_name + MODEL_TAG,
                 "feature_columns": MODEL_FEATURES}, MODEL_PATH)
    print(f"\nBest model saved to: {MODEL_PATH}")

    write_summary(data, comparison, best_name, report, matrix, labels_present,
                  importance, y_train, y_test, warnings)
    print("\nDone. Next step: streamlit run app.py")


if __name__ == "__main__":
    main()
