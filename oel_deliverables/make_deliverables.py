"""
make_deliverables.py
--------------------
Builds the OEL submission folder + ZIP from YOUR real data and YOUR real
training results. It does not train anything and does not invent anything:
every number in the documents is read from

    dataset/collected_data.csv      (made by collect_dataset.py)
    results/model_comparison.csv    (made by train_model.py)
    results/results_summary.md      (made by train_model.py)
    results/1_...png - 8_...png     (made by train_model.py)

Steps for the real submission:
    1.  python collect_dataset.py          (collect your own photos)
    2.  python train_model.py              (train + evaluate on them)
    3.  fill in oel_deliverables/oel_details.json (your name, fruit, ...)
    4.  python oel_deliverables/make_deliverables.py

The script STOPS with a clear message if the dataset is missing, if the
results are older than the dataset, or if the saved model is the practice
(web photo) model - so practice numbers can never end up in the submission.

Layout check only (NOT for submission):
    python oel_deliverables/make_deliverables.py --preview <output folder>
uses the practice web-photo data and prints "PREVIEW - NOT FOR SUBMISSION"
on every page.
"""

import argparse
import json
import os
import platform
import re
import shutil
import sys
import zipfile
from datetime import datetime
from importlib import metadata
from types import SimpleNamespace

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

from utils.image_processing import FEATURE_COLUMNS, MODEL_FEATURES  # noqa: E402

import doc_builder  # noqa: E402
import doc_content  # noqa: E402

LABELS = ["Unripe", "Semi-ripe", "Ripe"]            # same order as train_model.py
CSV_COLUMNS = (["Sample_ID", "Fruit_ID", "Image_Name", "Lighting", "Date_Time"]
               + FEATURE_COLUMNS + ["Ripeness_Label"])   # same as collect_dataset.py
GRAPH_FILES = {
    1: "1_class_distribution.png", 2: "2_feature_boxplots.png",
    3: "3_scatter_hue_vs_saturation.png", 4: "4_scatter_red_vs_green.png",
    5: "5_correlation_heatmap.png", 6: "6_model_comparison.png",
    7: "7_confusion_matrix.png", 8: "8_feature_importance.png",
}
OUTPUT_NAME = "Fruit_Ripeness_OEL_Final_Deliverables"

# Files copied into OEL_Source_Code/ (paths relative to the project folder).
SOURCE_FILES = [
    "app.py", "collect_dataset.py", "auto_collect.py", "train_model.py", "predict.py",
    "show_features.py", "test_arduino.py", "requirements.txt", "packages.txt",
    "run_app.bat", "README.md", "START_HERE.md", ".streamlit/config.toml",
]
SOURCE_FOLDERS = ["app_pages", "utils", "hardware", "arduino"]


def stop(message):
    print("\n" + "=" * 70)
    print("STOPPED - nothing was created.")
    print(message)
    print("=" * 70)
    sys.exit(1)


# =====================================================================
# 1. CHECK THAT EVERYTHING IS REAL AND UP TO DATE
# =====================================================================
def check_inputs(csv_path, results_dir, preview):
    if not os.path.exists(csv_path):
        stop(f"Dataset not found: {csv_path}\n"
             "Collect your own dataset first:   python collect_dataset.py\n"
             "Then train on it:                 python train_model.py")

    data = pd.read_csv(csv_path)
    if len(data) == 0:
        stop("The dataset CSV has no rows. Collect samples with  python collect_dataset.py")

    if list(data.columns) != CSV_COLUMNS:
        stop("The CSV columns do not match the features the code extracts.\n"
             f"Expected: {CSV_COLUMNS}\nFound:    {list(data.columns)}")

    if not preview and (data["Lighting"] == "Web_Photo").any():
        stop("This CSV contains web photos (Lighting = Web_Photo). The OEL dataset must be "
             "collected by you with the webcam.")

    needed = ["model_comparison.csv", "results_summary.md"] + list(GRAPH_FILES.values())
    missing = [name for name in needed if not os.path.exists(os.path.join(results_dir, name))]
    if missing:
        stop(f"Training results missing in {results_dir}: {missing}\n"
             "Run:   python train_model.py")

    summary_path = os.path.join(results_dir, "results_summary.md")
    if os.path.getmtime(summary_path) < os.path.getmtime(csv_path):
        stop("The dataset CSV changed AFTER the last training run, so the results are out "
             "of date.\nRun again:   python train_model.py")

    if not preview:
        import joblib
        model_path = os.path.join(PROJECT, "models", "ripeness_model.joblib")
        if not os.path.exists(model_path):
            stop("No trained model found. Run:   python train_model.py")
        model_name = joblib.load(model_path).get("model_name", "")
        if "PRACTICE" in model_name.upper():
            stop("models/ripeness_model.joblib is still the PRACTICE (web photo) model.\n"
                 "Run:   python train_model.py   (with no extra argument)")
    return data


# =====================================================================
# 2. READ THE REAL RESULTS
# =====================================================================
def parse_summary(text):
    def number(pattern):
        match = re.search(pattern, text)
        return int(match.group(1)) if match else None

    summary = {
        "total": number(r"Total samples after cleaning: (\d+)"),
        "fruits": number(r"Physical fruits \(Fruit_ID\): (\d+)"),
        "train_n": number(r"Training samples: (\d+)"),
        "test_n": number(r"testing samples: (\d+)"),
    }
    match = re.search(r"Best model \(highest cross-validation F1\): \*\*(.+?)\*\*", text)
    summary["best"] = match.group(1) if match else None

    blocks = re.findall(r"```\n(.*?)```", text, flags=re.S)
    summary["report_text"] = blocks[0].rstrip() if len(blocks) > 0 else ""
    matrix_text = blocks[1].rstrip() if len(blocks) > 1 else ""

    # Per-class lines of the classification report.
    per_class = {}
    for line in summary["report_text"].splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] in LABELS:
            per_class[parts[0]] = tuple(float(v) for v in parts[1:4]) + (int(parts[4]),)
    summary["per_class"] = per_class

    # Confusion matrix (rows = actual, columns = predicted).
    lines = [l for l in matrix_text.splitlines() if l.strip()]
    if lines:
        columns = lines[0].split()
        summary["conf_labels"] = columns
        summary["conf_matrix"] = [[int(v) for v in l.split()[1:]] for l in lines[1:]]
    else:
        summary["conf_labels"], summary["conf_matrix"] = [], []

    importance = re.findall(r"^- (\w+): ([0-9.]+)$", text.split("## Feature importance")[-1]
                            .split("## Warnings")[0], flags=re.M)
    summary["importance"] = [(name, float(value)) for name, value in importance]

    warnings = []
    if "## Warnings about the dataset" in text:
        warnings = re.findall(r"^- (.+)$", text.split("## Warnings about the dataset")[1], re.M)
    summary["warnings"] = warnings
    return summary


def clean_like_training(data):
    """The same cleaning steps as preprocess() in train_model.py (for counting only)."""
    data = data.dropna(subset=FEATURE_COLUMNS + ["Ripeness_Label", "Fruit_ID"])
    data = data[data["Ripeness_Label"].isin(LABELS)]
    return data.drop_duplicates(subset=FEATURE_COLUMNS + ["Ripeness_Label"])


def library_versions():
    names = ["opencv-python", "numpy", "pandas", "scikit-learn", "matplotlib", "joblib",
             "pyserial", "streamlit", "streamlit-cropper"]
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def gather_facts(data, csv_path, results_dir, image_root, preview, details):
    summary_text = open(os.path.join(results_dir, "results_summary.md"), encoding="utf-8",
                        errors="ignore").read()
    summary = parse_summary(summary_text)
    clean = clean_like_training(data)

    if summary["total"] is not None and summary["total"] != len(clean):
        stop(f"results_summary.md says {summary['total']} samples, but the CSV has "
             f"{len(clean)} after cleaning. The results are out of date.\n"
             "Run again:   python train_model.py")

    comparison = pd.read_csv(os.path.join(results_dir, "model_comparison.csv"))
    best_name = summary["best"] or comparison.sort_values("CV_F1_Mean").iloc[-1]["Model"]

    # Do the saved images exist? (evidence of real collection)
    found, missing, sample_images = 0, [], {}
    for _, row in data.iterrows():
        path = os.path.join(image_root, str(row["Ripeness_Label"]), str(row["Image_Name"]))
        if os.path.exists(path):
            found += 1
            sample_images.setdefault(row["Ripeness_Label"], path)
        else:
            missing.append(row["Image_Name"])

    correlation = clean[FEATURE_COLUMNS].corr()
    pairs = []
    for i, a in enumerate(FEATURE_COLUMNS):
        for b in FEATURE_COLUMNS[i + 1:]:
            value = correlation.loc[a, b]
            if pd.notna(value):
                pairs.append((a, b, float(value)))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)

    dates = pd.to_datetime(data["Date_Time"], errors="coerce").dropna()
    present = [l for l in LABELS if l in set(clean["Ripeness_Label"])]

    # Most common mistake in the confusion matrix.
    top_error, correct = None, 0
    for i, actual in enumerate(summary["conf_labels"]):
        for j, predicted in enumerate(summary["conf_labels"]):
            value = summary["conf_matrix"][i][j]
            if i == j:
                correct += value
            elif value > 0 and (top_error is None or value > top_error[2]):
                top_error = (actual, predicted, value)

    return SimpleNamespace(
        preview=preview, details=details,
        csv_path=csv_path, results_dir=results_dir,
        raw=data, data=clean, labels=present,
        n_rows_raw=len(data), n_rows=len(clean),
        n_fruits=clean["Fruit_ID"].nunique(),
        fruit_ids=sorted(clean["Fruit_ID"].astype(str).unique()),
        class_counts={l: int((clean["Ripeness_Label"] == l).sum()) for l in present},
        class_fruits={l: int(clean.loc[clean["Ripeness_Label"] == l, "Fruit_ID"].nunique())
                      for l in present},
        lighting_counts=clean["Lighting"].value_counts().to_dict(),
        date_first=dates.min().strftime("%d %b %Y") if len(dates) else "-",
        date_last=dates.max().strftime("%d %b %Y") if len(dates) else "-",
        n_days=int(dates.dt.date.nunique()) if len(dates) else 0,
        missing_values=int(data.isnull().sum().sum()),
        duplicates=int(data.duplicated(subset=FEATURE_COLUMNS + ["Ripeness_Label"]).sum()),
        removed=len(data) - len(clean),
        images_found=found, images_missing=missing, sample_images=sample_images,
        class_means=clean.groupby("Ripeness_Label")[FEATURE_COLUMNS].mean().reindex(present),
        describe=clean[MODEL_FEATURES].describe(),
        corr_pairs=pairs[:5],
        comparison=comparison, best_name=best_name,
        best_row=comparison[comparison["Model"] == best_name].iloc[0],
        summary=summary, top_error=top_error, conf_correct=correct,
        conf_total=sum(sum(r) for r in summary["conf_matrix"]),
        graphs={n: os.path.join(results_dir, name) for n, name in GRAPH_FILES.items()},
        versions=library_versions(),
        python_version=platform.python_version(),
        os_name=f"{platform.system()} {platform.release()}",
        generated=datetime.now().strftime("%d %B %Y"),
    )


# =====================================================================
# 3. BUILD THE FOLDER, ZIP IT AND CHECK THE ZIP
# =====================================================================
def copy_source_code(target, csv_path, results_dir, image_root, preview):
    for name in SOURCE_FILES:
        source = os.path.join(PROJECT, name)
        if os.path.exists(source):
            os.makedirs(os.path.dirname(os.path.join(target, name)), exist_ok=True)
            shutil.copy2(source, os.path.join(target, name))
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for folder in SOURCE_FOLDERS:
        shutil.copytree(os.path.join(PROJECT, folder), os.path.join(target, folder),
                        ignore=ignore)
    if preview:
        return   # the practice model/data/results are never copied as "source"
    # The trained model, the real results and the real dataset (CSV + photos),
    # so the app in this folder runs exactly as it was evaluated.
    shutil.copytree(os.path.join(PROJECT, "models"), os.path.join(target, "models"),
                    ignore=ignore)
    os.makedirs(os.path.join(target, "results"), exist_ok=True)
    for name in ["model_comparison.csv", "results_summary.md"] + list(GRAPH_FILES.values()):
        shutil.copy2(os.path.join(results_dir, name), os.path.join(target, "results", name))
    os.makedirs(os.path.join(target, "dataset"), exist_ok=True)
    shutil.copy2(csv_path, os.path.join(target, "dataset", "collected_data.csv"))
    shutil.copytree(image_root, os.path.join(target, "dataset", "images"))


def make_zip(folder, zip_path):
    if os.path.exists(zip_path):
        os.remove(zip_path)
    parent = os.path.dirname(folder)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for root, _, files in os.walk(folder):
            for name in files:
                full = os.path.join(root, name)
                archive.write(full, os.path.relpath(full, parent).replace(os.sep, "/"))


def verify_zip(zip_path, folder):
    """Every file of the folder must be in the ZIP, readable, and the documents must open."""
    import fitz
    from docx import Document
    import io

    top = os.path.basename(folder)
    on_disk = set()
    for root, _, files in os.walk(folder):
        for name in files:
            on_disk.add(os.path.relpath(os.path.join(root, name),
                                        os.path.dirname(folder)).replace(os.sep, "/"))

    problems = []
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        bad = archive.testzip()
        if bad:
            problems.append(f"Corrupt entry in ZIP: {bad}")
        for name in sorted(on_disk - names):
            problems.append(f"Missing from ZIP: {name}")

        required = ["fruit_ripeness_dataset.csv", "OEL_Project_Report.docx",
                    "OEL_Project_Report.pdf", "OEL_Lab_Methodology.docx",
                    "OEL_Viva_Questions.docx", "OEL_Demonstration_Guide.docx", "README.md"]
        rows = []
        for name in required:
            entry = f"{top}/{name}"
            if entry not in names:
                problems.append(f"Required file missing: {name}")
                continue
            content = archive.read(entry)
            if name.endswith(".docx"):
                document = Document(io.BytesIO(content))
                detail = f"opens in python-docx, {len(document.paragraphs)} paragraphs"
            elif name.endswith(".pdf"):
                pdf = fitz.open(stream=content, filetype="pdf")
                detail = f"opens, {pdf.page_count} pages"
            elif name.endswith(".csv"):
                detail = f"{len(pd.read_csv(io.BytesIO(content)))} data rows"
            else:
                detail = f"{len(content)} bytes"
            rows.append((name, detail))
        code_files = [n for n in names if n.startswith(f"{top}/OEL_Source_Code/")]
        if not code_files:
            problems.append("OEL_Source_Code/ is empty or missing")
        rows.append(("OEL_Source_Code/", f"{len(code_files)} files"))
    return rows, len(names), problems


def main():
    parser = argparse.ArgumentParser(description="Build the OEL deliverables from real results.")
    parser.add_argument("--preview", metavar="FOLDER",
                        help="layout check with the practice web data (NOT for submission)")
    args = parser.parse_args()
    preview = args.preview is not None

    details_path = os.path.join(HERE, "oel_details.json")
    details = json.load(open(details_path, encoding="utf-8")) if os.path.exists(details_path) else {}

    if preview:
        csv_path = os.path.join(PROJECT, "practice_web", "practice_data.csv")
        results_dir = os.path.join(PROJECT, "results", "practice")
        image_root = os.path.join(PROJECT, "practice_web", "images")
        output_parent = os.path.abspath(args.preview)
        folder = os.path.join(output_parent, "PREVIEW_" + OUTPUT_NAME)
    else:
        csv_path = os.path.join(PROJECT, "dataset", "collected_data.csv")
        results_dir = os.path.join(PROJECT, "results")
        image_root = os.path.join(PROJECT, "dataset", "images")
        output_parent = PROJECT
        folder = os.path.join(output_parent, OUTPUT_NAME)

    print("Checking the dataset and results ...")
    data = check_inputs(csv_path, results_dir, preview)
    facts = gather_facts(data, csv_path, results_dir, image_root, preview, details)
    print(f"  {facts.n_rows} samples from {facts.n_fruits} fruits; best model: {facts.best_name}")
    if facts.images_missing:
        print(f"  WARNING: {len(facts.images_missing)} images listed in the CSV were not found "
              f"in {image_root}")

    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)

    watermark = "PREVIEW - practice web-photo data - NOT FOR SUBMISSION" if preview else ""
    header = "Fruit Ripeness Detection - Machine Learning Lab OEL"

    print("Writing the documents ...")
    shutil.copy2(csv_path, os.path.join(folder, "fruit_ripeness_dataset.csv"))
    report = doc_content.report_blocks(facts)
    doc_builder.build_docx(report, os.path.join(folder, "OEL_Project_Report.docx"), header, watermark)
    doc_builder.build_pdf(report, os.path.join(folder, "OEL_Project_Report.pdf"), header, watermark)
    doc_builder.build_docx(doc_content.methodology_blocks(facts),
                           os.path.join(folder, "OEL_Lab_Methodology.docx"), header, watermark)
    viva = doc_content.viva_blocks(facts)
    doc_builder.build_docx(viva, os.path.join(folder, "OEL_Viva_Questions.docx"), header, watermark)
    doc_builder.build_docx(doc_content.demo_blocks(facts),
                           os.path.join(folder, "OEL_Demonstration_Guide.docx"), header, watermark)
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as file:
        file.write(doc_content.readme_text(facts))

    print("Copying the source code ...")
    copy_source_code(os.path.join(folder, "OEL_Source_Code"), csv_path, results_dir,
                     image_root, preview)

    zip_path = folder + ".zip"
    print("Creating the ZIP and checking it ...")
    make_zip(folder, zip_path)
    rows, total, problems = verify_zip(zip_path, folder)

    print(f"\nZIP: {zip_path}  ({os.path.getsize(zip_path) / 1e6:.1f} MB, {total} files)")
    for name, detail in rows:
        print(f"  OK  {name:32s} {detail}")
    print(f"  Viva questions: {sum(1 for b in viva if b[0] == 'qa')}")
    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)
    print("\nAll files are inside the ZIP and open correctly.")


if __name__ == "__main__":
    main()
