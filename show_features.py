"""
show_features.py
----------------
DEMO: shows step by step what the program "sees" in one picture.
Useful for checking your photos and for the report / viva.

Run it with:
    python show_features.py dataset/images/Unripe/B01_Unripe_0001.jpg

It saves results/feature_demo_<image name>.png showing:
  the original picture with the centre box, the cropped box, and which
  pixels were counted as green / yellow / orange / red, plus the features.
"""

import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.image_processing import (MIN_BRIGHTNESS, MIN_SATURATION, crop_roi,
                                    draw_roi_box, extract_features, get_fruit_mask)

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 2:
        print("Usage: python show_features.py path/to/image.jpg")
        return

    image_path = sys.argv[1]
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not open the picture: {image_path}")
        return

    features = extract_features(image)

    # Repeat the same steps as extract_features, but keep the masks to draw them.
    roi = cv2.GaussianBlur(crop_roi(image), (5, 5), 0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    fruit = get_fruit_mask(image)   # True = fruit pixel, False = background
    coloured = fruit & (saturation > MIN_SATURATION) & (value > MIN_BRIGHTNESS)
    masks = {
        "Green (hue 36-85)": coloured & (hue >= 36) & (hue <= 85),
        "Yellow (hue 21-35)": coloured & (hue >= 21) & (hue <= 35),
        "Orange (hue 11-20)": coloured & (hue >= 11) & (hue <= 20),
        "Red (hue 0-10, 160-179)": coloured & ((hue <= 10) | (hue >= 160)),
    }

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    axes[0].imshow(cv2.cvtColor(draw_roi_box(image), cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Original + centre box")
    axes[1].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    axes[1].set_title("2. Only this box is analysed")
    axes[2].imshow(fruit, cmap="gray")
    axes[2].set_title("3. Fruit found by GrabCut (white)\nbackground removed")

    for i, (name, mask) in enumerate(masks.items()):
        axes[3 + i].imshow(mask, cmap="gray")
        axes[3 + i].set_title(f"{4 + i}. {name}")

    # Last panel: the feature values written as text.
    axes[7].axis("off")
    text = "\n".join(f"{name:15s} {value:7.2f}" for name, value in features.items())
    axes[7].text(0, 1, "Features saved in the CSV:\n\n" + text,
                 family="monospace", fontsize=10, va="top")

    for ax in axes[:7]:
        ax.axis("off")

    os.makedirs(os.path.join(BASE_FOLDER, "results"), exist_ok=True)
    name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(BASE_FOLDER, "results", f"feature_demo_{name}.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f"Demo picture saved: {output_path}")
    print(features)


if __name__ == "__main__":
    main()
