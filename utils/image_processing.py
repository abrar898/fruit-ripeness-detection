"""
image_processing.py
-------------------
Turns a webcam picture into numbers (colour FEATURES) that the
Machine Learning model can understand.

The SAME function (extract_features) is used in three places:
  1. collect_dataset.py  -> to build the CSV dataset
  2. predict.py          -> to predict a new picture
  3. app.py              -> the Streamlit application
Using one shared function guarantees that training and prediction
measure colour in exactly the same way.
"""

import cv2
import numpy as np

# We only look at a box in the CENTRE of the picture.
# The fruit must be placed inside this box. 0.5 means the box is
# 50% of the picture's width and 50% of its height.
ROI_FRACTION = 0.5

# A pixel only counts as "coloured" if it is not grey/white (saturation)
# and not too dark (value). This ignores a white background and shadows.
MIN_SATURATION = 40
MIN_BRIGHTNESS = 40

# The order of the feature columns in the CSV and in the model.
FEATURE_COLUMNS = [
    "Mean_R", "Mean_G", "Mean_B",
    "Mean_H", "Mean_S", "Mean_V",
    "Std_H", "Std_S", "Std_V",
    "Green_Percent", "Yellow_Percent", "Orange_Percent", "Red_Percent",
    "Purple_Percent", "Dark_Percent",
]

# The features the MODEL uses. Mean_H and Std_H are saved in the CSV (and
# shown in the graphs) but not used for training: the hue of dark or grey
# pixels is unreliable, and the colour percentages carry the same information.
MODEL_FEATURES = [name for name in FEATURE_COLUMNS if name not in ("Mean_H", "Std_H")]

# A fruit pixel darker than this (Value below 70) counts as brown/black peel.
DARK_BRIGHTNESS = 70

# If GrabCut finds the fruit in less than 15% of the box, use the whole box.
MIN_FRUIT_FRACTION = 0.15


def get_roi_box(image, box=None):
    """
    Return (x1, y1, x2, y2): the corners of the box (Region Of Interest) to analyse.
    box = None  -> the centre box (used for the dataset and the webcam).
    box = (x1, y1, x2, y2) -> the box the user drew around the fruit in the app.
    """
    height, width = image.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        # Keep the box inside the picture and at least 10 pixels big.
        x1, x2 = max(0, min(x1, width - 10)), max(min(x2, width), 10)
        y1, y2 = max(0, min(y1, height - 10)), max(min(y2, height), 10)
        if x2 - x1 >= 10 and y2 - y1 >= 10:
            return x1, y1, x2, y2
    box_width = int(width * ROI_FRACTION)
    box_height = int(height * ROI_FRACTION)
    x1 = (width - box_width) // 2
    y1 = (height - box_height) // 2
    return x1, y1, x1 + box_width, y1 + box_height


def crop_roi(image, box=None):
    """Cut out only the box (centre box, or the user's box) from the picture."""
    x1, y1, x2, y2 = get_roi_box(image, box)
    return image[y1:y2, x1:x2]


def draw_roi_box(image, color=(255, 255, 255), box=None):
    """Return a copy of the picture with the box drawn on it (for the preview)."""
    picture = image.copy()
    x1, y1, x2, y2 = get_roi_box(picture, box)
    thickness = max(2, picture.shape[1] // 300)
    cv2.rectangle(picture, (x1, y1), (x2, y2), color, thickness)
    return picture


def coloured_pixel_percent(image_bgr):
    """
    What % of the centre box is 'coloured' (not white wall, grey or dark).
    A fruit filling the box gives a high number; an empty scene gives a low one.
    """
    hsv = cv2.cvtColor(crop_roi(image_bgr), cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    coloured = (saturation > MIN_SATURATION) & (value > MIN_BRIGHTNESS)
    return 100.0 * np.count_nonzero(coloured) / coloured.size


def get_fruit_mask(image_bgr, box=None):
    """
    Find which pixels inside the centre box belong to the FRUIT (True)
    and which belong to the background (False), using OpenCV's GrabCut.

    GrabCut is told: "everything OUTSIDE the box is background".
    It learns the background colours from there, then removes pixels with
    those colours from inside the box. What is left is the fruit.
    """
    # Work on a smaller copy so GrabCut is fast (under half a second).
    height, width = image_bgr.shape[:2]
    scale = 320.0 / max(height, width)
    small = cv2.resize(image_bgr, (int(width * scale), int(height * scale)))
    if box is None:
        x1, y1, x2, y2 = get_roi_box(small)
    else:
        x1, y1, x2, y2 = get_roi_box(small, [v * scale for v in get_roi_box(image_bgr, box)])

    # GrabCut starts from random guesses. Fixing the random seed makes it give
    # the SAME result every time for the same picture (repeatable features).
    cv2.setRNGSeed(0)

    mask = np.zeros(small.shape[:2], np.uint8)
    background_model = np.zeros((1, 65), np.float64)   # working memory for GrabCut
    foreground_model = np.zeros((1, 65), np.float64)
    rectangle = (x1, y1, x2 - x1, y2 - y1)
    roi_height, roi_width = crop_roi(image_bgr, box).shape[:2]
    try:
        cv2.grabCut(small, mask, rectangle, background_model, foreground_model,
                    3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # Happens when the box covers the whole picture: no background to learn.
        return np.ones((roi_height, roi_width), bool)

    # GrabCut marks pixels as sure/probable foreground (fruit) or background.
    fruit = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    fruit = fruit[y1:y2, x1:x2].astype(np.uint8)

    # Back to the full size of the box.
    fruit = cv2.resize(fruit, (roi_width, roi_height),
                       interpolation=cv2.INTER_NEAREST).astype(bool)

    # If almost nothing was found (e.g. the fruit fills the WHOLE picture,
    # so there is no background to learn from), just use the whole box.
    if fruit.mean() < MIN_FRUIT_FRACTION:
        fruit = np.ones((roi_height, roi_width), bool)
    return fruit


def extract_features(image_bgr, box=None):
    """
    Take a BGR picture (OpenCV's normal format) and return a dictionary
    of colour features, for example {"Mean_R": 182.4, "Mean_G": 170.1, ...}.
    box: optional (x1, y1, x2, y2) drawn by the user; None = centre box.
    """
    # 1. Keep only the box where the fruit is.
    roi = crop_roi(image_bgr, box)

    # 2. Find the fruit pixels (remove the background inside the box).
    fruit = get_fruit_mask(image_bgr, box)

    # 3. Blur slightly to remove camera noise (tiny random speckles).
    roi = cv2.GaussianBlur(roi, (5, 5), 0)

    # 4. RGB values of the FRUIT pixels only. OpenCV stores colours as B, G, R.
    blue, green, red = cv2.split(roi)
    red, green, blue = red[fruit], green[fruit], blue[fruit]

    # 5. HSV values of the FRUIT pixels only. HSV separates colour (Hue) from
    #    brightness (Value), so it is less affected by lighting than RGB.
    #    In OpenCV: Hue is 0-179, Saturation is 0-255, Value is 0-255.
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    hue, saturation, value = hue[fruit], saturation[fruit], value[fruit]

    # 6. Colour percentages. "Coloured" = strong enough colour and not too dark.
    coloured = (saturation > MIN_SATURATION) & (value > MIN_BRIGHTNESS)
    coloured_count = np.count_nonzero(coloured)

    # Hue ranges in OpenCV (0-179):
    #   red     0-10 and 160-179  (red sits at BOTH ends of the hue circle)
    #   orange  11-20
    #   yellow  21-35
    #   green   36-85
    #   purple  86-159  (blue/purple/violet: plums, grapes, blueberries)
    green_pixels = coloured & (hue >= 36) & (hue <= 85)
    yellow_pixels = coloured & (hue >= 21) & (hue <= 35)
    orange_pixels = coloured & (hue >= 11) & (hue <= 20)
    red_pixels = coloured & ((hue <= 10) | (hue >= 160))
    purple_pixels = coloured & (hue >= 86) & (hue <= 159)

    # Hue only means something for pixels that HAVE colour. A black or grey
    # pixel gets a random hue, so average the hue over coloured pixels only
    # (if there are none, fall back to all fruit pixels).
    if coloured_count > 0:
        meaningful_hue = hue[coloured]
    else:
        meaningful_hue = hue

    def percent(mask):
        # Percentage of coloured fruit pixels that fall in this colour range.
        if coloured_count == 0:
            return 0.0
        return 100.0 * np.count_nonzero(mask) / coloured_count

    features = {
        "Mean_R": np.mean(red),
        "Mean_G": np.mean(green),
        "Mean_B": np.mean(blue),
        "Mean_H": np.mean(meaningful_hue),
        "Mean_S": np.mean(saturation),
        "Mean_V": np.mean(value),
        "Std_H": np.std(meaningful_hue),
        "Std_S": np.std(saturation),
        "Std_V": np.std(value),
        "Green_Percent": percent(green_pixels),
        "Yellow_Percent": percent(yellow_pixels),
        "Orange_Percent": percent(orange_pixels),
        "Red_Percent": percent(red_pixels),
        "Purple_Percent": percent(purple_pixels),
        # % of the fruit that is dark (brown/black peel of an over-ripe fruit).
        "Dark_Percent": 100.0 * np.count_nonzero(value < DARK_BRIGHTNESS) / value.size,
    }

    # Round every value to 2 decimal places to keep the CSV tidy.
    for name in features:
        features[name] = round(float(features[name]), 2)

    return features


def make_fruit_preview(image_bgr, box=None):
    """
    A picture of what the model 'sees': the centre box, with the background
    (removed by GrabCut) made dark and the fruit outlined in green.
    Only used for display in the app.
    """
    roi = crop_roi(image_bgr, box)
    fruit = get_fruit_mask(image_bgr, box)
    preview = (roi * 0.25).astype(np.uint8)       # dark version of the box
    preview[fruit] = roi[fruit]                    # fruit pixels in full colour
    outline, _ = cv2.findContours(fruit.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, outline, -1, (0, 255, 0), 2)
    return preview
