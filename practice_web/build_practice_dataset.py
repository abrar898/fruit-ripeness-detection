"""
build_practice_dataset.py  (PRACTICE ONLY - NOT the self-collected OEL dataset)
--------------------------------------------------------------------------------
Turns the checked web photos into practice_web/practice_data.csv using the SAME
extract_features() function as the real collector.

Each web photo shows a different banana, so each one gets its own Fruit_ID.
Labels below were decided by looking at every photo; unclear photos were left out.

Run it with:   python practice_web/build_practice_dataset.py
"""

import csv
import os
import shutil
import sys
from datetime import datetime

import cv2

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FOLDER))   # so "utils" can be imported
from utils.image_processing import FEATURE_COLUMNS, extract_features

CANDIDATE_FOLDER = os.path.join(FOLDER, "candidates")
IMAGE_FOLDER = os.path.join(FOLDER, "images")
CSV_PATH = os.path.join(FOLDER, "practice_data.csv")

# Photos chosen for each class after checking every one by eye.
# W### = first download round, X### = second round (more Semi-ripe and over-ripe),
# Y### = third round (mostly Semi-ripe).
# Brown/black OVER-RIPE bananas are labelled Ripe (they are past ripe, not unripe).
CHECKED_LABELS = {
    "Unripe": ["W001", "W002", "W003", "W008", "W011", "W012", "W019", "W020", "W024",
               "W030", "W032", "W035", "W037", "W040", "W041", "W043", "W062", "W067",
               "W069", "W071", "W072", "W073", "W074", "W078", "W080", "W094", "W102",
               "W179", "W181", "W182", "W203", "X002", "X084",
               "Y044", "Y102", "Y105", "Y119", "Y121", "Y177", "Y193", "Y208", "Y209",
               "Y212", "Y241", "Y255", "Y265", "Y268"],
    "Semi-ripe": ["W036", "W054", "W058", "W065", "W079", "W081", "W087", "W088", "W090",
                  "W117", "W211", "W215", "W222", "X046", "X090",
                  "Y003", "Y004", "Y007", "Y082", "Y084", "Y114", "Y118", "Y170", "Y249",
                  "Y253"],
    "Ripe": ["W038", "W055", "W077", "W083", "W084", "W089", "W091", "W093", "W095",
             "W101", "W104", "W151", "W152", "W153", "W155", "W159", "W160", "W161",
             "W163", "W164", "W165", "W169", "W172", "W177", "W185", "W188", "W190",
             "W191", "W194", "W199", "W200", "W201", "W206", "W209", "W210", "W214",
             "W217", "W219",
             "X038", "X097", "X099", "X101", "X103", "X108", "X109", "X110", "X115",
             "X151", "X174", "X176", "X181", "X185", "X188", "X189", "X190", "X192",
             "X193", "X195", "X198", "X199", "X201", "X204", "X205", "X206", "X208",
             "X209", "X210",
             "Y041", "Y083", "Y086", "Y088", "Y089", "Y090", "Y093", "Y106", "Y108",
             "Y109", "Y112", "Y117", "Y122", "Y123", "Y166", "Y167", "Y174", "Y175",
             "Y181", "Y194", "Y195", "Y197", "Y239", "Y250", "Y259"],
}


# F### = fourth round: OTHER fruits (tomato, strawberry, blackberry, cherry, mango,
# papaya, pomegranate, grapes, plum, blueberry, apple).  Same rule for every fruit:
#   Unripe    = green
#   Semi-ripe = green MIXED with the fruit's ripe colour
#   Ripe      = fully its ripe colour (yellow, orange, red, purple or black)
# Left out on purpose: in-between colours that are NOT green (red blackberries,
# orange cherries, pink blueberries). Red/orange is the RIPE colour of other fruits,
# and a colour-only model cannot know which fruit it is looking at.
CHECKED_LABELS["Unripe"] += [
    "F001", "F002", "F005", "F008", "F015", "F020", "F021", "F027", "F031",
            "F032", "F043", "F047", "F048", "F054", "F062", "F070", "F077", "F079", "F085",
            "F088", "F090", "F099", "F100", "F101", "F103", "F108", "F112", "F116", "F122",
            "F143", "F154", "F217", "F300", "F309", "F314", "F322", "F462",
            "F655"]
CHECKED_LABELS["Semi-ripe"] += [
    "F041", "F051", "F063", "F193", "F194", "F219", "F248", "F285", "F304",
            "F306", "F319", "F464", "F468", "F469", "F543", "F546",
            "F645"]
CHECKED_LABELS["Ripe"] += [
    "F052", "F053", "F183", "F184", "F185", "F186", "F189",
            "F196", "F197", "F200", "F208", "F226", "F229", "F231", "F232",
            "F237", "F251", "F261", "F289", "F303", "F308", "F331", "F334",
            "F335", "F336", "F337", "F341", "F343", "F344", "F350", "F351",
            "F352", "F354", "F356", "F357", "F358", "F359", "F361", "F362", "F367",
            "F368", "F369", "F370", "F371", "F374", "F377", "F381", "F382", "F396",
            "F399", "F401", "F408", "F411", "F412", "F414", "F415", "F417", "F418", "F422",
            "F425", "F434", "F437", "F448", "F450", "F451", "F459", "F460", "F474", "F478",
            "F479", "F480", "F487", "F494", "F496", "F497", "F498", "F499",
            "F500", "F503", "F506", "F529", "F541", "F544", "F548", "F549", "F552", "F560",
            "F561", "F563", "F564", "F567", "F568", "F569", "F570", "F571", "F572", "F576",
            "F581", "F583", "F586", "F590", "F592", "F596", "F598", "F605", "F606",
            "F608", "F609", "F612", "F613", "F614", "F621", "F622", "F623", "F637"]
# Removed after checking what the MODEL sees (only the centre box, background
# removed): there the box showed a stem, leaves, grass, a sign or cut flesh.

CSV_COLUMNS = (["Sample_ID", "Fruit_ID", "Image_Name", "Lighting", "Date_Time"]
               + FEATURE_COLUMNS + ["Ripeness_Label"])

# Two photos count as the same photo if their tiny grey versions differ by less than this.
DUPLICATE_DIFFERENCE = 6


def find_candidate(file_name):
    """The photo is in one of the candidates/<search guess> folders."""
    for guess_folder in os.listdir(CANDIDATE_FOLDER):
        path = os.path.join(CANDIDATE_FOLDER, guess_folder, file_name)
        if os.path.exists(path):
            return path
    return None


def tiny_grey(image):
    """A 32x32 grey copy of the picture, used to spot duplicate photos."""
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32)).astype(float)


def main():
    rows = []
    seen = []   # tiny copies of the photos already added
    if os.path.exists(IMAGE_FOLDER):
        shutil.rmtree(IMAGE_FOLDER)   # rebuild the image folders from scratch

    for label, photo_ids in CHECKED_LABELS.items():
        os.makedirs(os.path.join(IMAGE_FOLDER, label), exist_ok=True)
        for photo_id in photo_ids:
            file_name = f"{photo_id}.jpg"
            source = find_candidate(file_name)
            image = cv2.imread(source) if source else None
            if image is None:
                print("  skipped (missing or unreadable):", file_name)
                continue

            # The same Flickr photo can appear in two searches. Keeping both would
            # let a photo be in training AND testing (data leakage), so skip it.
            tiny = tiny_grey(image)
            if any(abs(tiny - other).mean() < DUPLICATE_DIFFERENCE for other in seen):
                print("  skipped (duplicate photo):", file_name)
                continue
            seen.append(tiny)

            shutil.copy(source, os.path.join(IMAGE_FOLDER, label, file_name))
            row = {"Sample_ID": len(rows) + 1, "Fruit_ID": photo_id,
                   "Image_Name": file_name, "Lighting": "Web_Photo",
                   "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "Ripeness_Label": label}
            row.update(extract_features(image))
            rows.append(row)

    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {label: sum(r["Ripeness_Label"] == label for r in rows) for label in CHECKED_LABELS}
    print(f"Practice dataset saved: {CSV_PATH}  ({len(rows)} rows: {counts})")


if __name__ == "__main__":
    main()
