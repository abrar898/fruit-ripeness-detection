"""
collect_dataset.py
------------------
STEP 1 of the project: collect YOUR OWN dataset with the laptop webcam.

How it works:
  1. You type a Fruit_ID (e.g. B01) and the lighting condition in the terminal.
  2. A live webcam window opens with a white box in the centre.
  3. Put the fruit inside the white box.
  4. Press 1 = Unripe, 2 = Semi-ripe, 3 = Ripe to choose the label.
  5. Press SPACE to capture. The picture is saved in dataset/images/<label>/
     and one row of colour features is added to dataset/collected_data.csv
  6. Press Q to finish this fruit. You can then start the next fruit.

Run it with:   python collect_dataset.py
"""

import csv
import os
from datetime import datetime

import cv2

from utils.camera import DEFAULT_CAMERA_INDEX, open_camera
from utils.image_processing import FEATURE_COLUMNS, draw_roi_box, extract_features

# ---------- Settings ----------
# Build paths from the location of this file, so the program works
# no matter which folder you run it from.
BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_FOLDER, "dataset", "collected_data.csv")
IMAGE_FOLDER = os.path.join(BASE_FOLDER, "dataset", "images")

# Which keyboard key selects which label.
KEY_TO_LABEL = {ord("1"): "Unripe", ord("2"): "Semi-ripe", ord("3"): "Ripe"}
LABELS = ["Unripe", "Semi-ripe", "Ripe"]

LIGHTING_CHOICES = {"1": "Daylight", "2": "Room_Light", "3": "Dim_Light"}

# All columns of the CSV file, in order.
CSV_COLUMNS = (
    ["Sample_ID", "Fruit_ID", "Image_Name", "Lighting", "Date_Time"]
    + FEATURE_COLUMNS
    + ["Ripeness_Label"]
)


def prepare_folders_and_csv():
    """Create the image folders and the CSV file (with its header row) if missing."""
    for label in LABELS:
        os.makedirs(os.path.join(IMAGE_FOLDER, label), exist_ok=True)

    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        with open(CSV_PATH, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)


def read_existing_rows():
    """Read all rows already in the CSV (as a list of dictionaries)."""
    with open(CSV_PATH, "r", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def count_per_label(rows):
    """Count how many samples we already have for each label."""
    counts = {label: 0 for label in LABELS}
    for row in rows:
        if row["Ripeness_Label"] in counts:
            counts[row["Ripeness_Label"]] += 1
    return counts


def next_sample_id(rows):
    """The next Sample_ID is one more than the largest ID used so far."""
    if len(rows) == 0:
        return 1
    return max(int(row["Sample_ID"]) for row in rows) + 1


def save_sample(frame, fruit_id, lighting, label):
    """Save the picture and add one row (features + label) to the CSV."""
    rows = read_existing_rows()
    sample_id = next_sample_id(rows)

    # 1. Save the original picture (without the box drawn on it).
    image_name = f"{fruit_id}_{label}_{sample_id:04d}.jpg"
    cv2.imwrite(os.path.join(IMAGE_FOLDER, label, image_name), frame)

    # 2. Extract colour features from the picture.
    features = extract_features(frame)

    # 3. Build the CSV row and append it to the file.
    row = {
        "Sample_ID": sample_id,
        "Fruit_ID": fruit_id,
        "Image_Name": image_name,
        "Lighting": lighting,
        "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Ripeness_Label": label,
    }
    row.update(features)

    with open(CSV_PATH, "a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writerow(row)

    print(f"  Saved sample {sample_id}: {image_name}  "
          f"(Mean_H={features['Mean_H']}, Mean_S={features['Mean_S']})")


def ask_fruit_details():
    """Ask the user (in the terminal) which fruit and lighting they are using."""
    print("\n----------------------------------------------")
    fruit_id = ""
    while fruit_id == "":
        fruit_id = input("Enter Fruit_ID (e.g. B01, B02 ...): ").strip().upper()

    print("Lighting condition:  1 = Daylight   2 = Room light   3 = Dim light")
    choice = input("Choose 1, 2 or 3 [default 2]: ").strip()
    lighting = LIGHTING_CHOICES.get(choice, "Room_Light")

    print("Label:  1 = Unripe   2 = Semi-ripe   3 = Ripe")
    choice = input("Choose 1, 2 or 3: ").strip()
    label = {"1": "Unripe", "2": "Semi-ripe", "3": "Ripe"}.get(choice, "Unripe")

    return fruit_id, lighting, label


def collect_one_fruit(fruit_id, lighting, label):
    """Show the live webcam window and save samples until Q is pressed."""
    camera = open_camera(DEFAULT_CAMERA_INDEX)
    if camera is None:
        print("ERROR: Could not open the webcam. Close other apps using it and try again.")
        return

    saved_for_this_fruit = 0
    counts = count_per_label(read_existing_rows())  # totals shown on screen
    print("\nWebcam window opened. Click on it, then use the keys:")
    print("  1/2/3 = change label   SPACE = capture   Q = finish this fruit")

    while True:
        success, frame = camera.read()
        if not success:
            print("ERROR: Could not read from the webcam.")
            break

        # Make a preview copy with the centre box and some information text.
        preview = draw_roi_box(frame, color=(255, 255, 255))
        lines = [
            f"Fruit: {fruit_id}   Lighting: {lighting}",
            f"Label: {label}   (1=Unripe 2=Semi-ripe 3=Ripe)",
            f"Saved for this fruit: {saved_for_this_fruit}",
            f"Totals  U:{counts['Unripe']}  S:{counts['Semi-ripe']}  R:{counts['Ripe']}",
            "SPACE = capture    Q = finish",
        ]
        for i, text in enumerate(lines):
            cv2.putText(preview, text, (10, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Dataset Collection - put the fruit inside the white box", preview)

        key = cv2.waitKey(1) & 0xFF   # read a key press (if any)

        if key in KEY_TO_LABEL:
            label = KEY_TO_LABEL[key]
            print(f"  Label changed to: {label}")
        elif key == ord(" "):
            save_sample(frame, fruit_id, lighting, label)
            saved_for_this_fruit += 1
            counts[label] += 1
        elif key == ord("q") or key == ord("Q") or key == 27:   # 27 = Esc key
            break

    camera.release()
    cv2.destroyAllWindows()
    print(f"Finished fruit {fruit_id}: {saved_for_this_fruit} samples saved.")


def main():
    prepare_folders_and_csv()
    print("=== Fruit Ripeness Dataset Collector ===")
    print(f"CSV file: {CSV_PATH}")

    while True:
        fruit_id, lighting, label = ask_fruit_details()
        collect_one_fruit(fruit_id, lighting, label)

        counts = count_per_label(read_existing_rows())
        print(f"Dataset now has -> Unripe: {counts['Unripe']}, "
              f"Semi-ripe: {counts['Semi-ripe']}, Ripe: {counts['Ripe']}")

        again = input("Collect another fruit? (y/n): ").strip().lower()
        if again != "y":
            break

    print("Done. Next step: python train_model.py")


if __name__ == "__main__":
    main()
