"""
predict.py
----------
Uses the trained model to predict the ripeness of ONE picture.
This lets you test the Machine Learning part WITHOUT the Arduino.

Run it with:
    python predict.py                      -> takes a picture with the webcam
    python predict.py path/to/photo.jpg    -> uses a saved picture
"""

import os
import sys

import cv2
import joblib
import pandas as pd

from utils.camera import capture_one_frame
from utils.image_processing import extract_features

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_FOLDER, "models", "ripeness_model.joblib")

# If the model is less sure than this, we answer "Unknown" (both LEDs OFF).
CONFIDENCE_THRESHOLD = 0.5


def load_model():
    """Load the saved model. Returns None if train_model.py has not been run yet."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def get_class_probabilities(features, model_data):
    """
    Ask the model how likely each class is for these colour features.
    Returns a dictionary such as {"Unripe": 0.05, "Semi-ripe": 0.25, "Ripe": 0.70}.
    """
    model = model_data["model"]
    # Put the features in a one-row table with the same columns used in training.
    X = pd.DataFrame([features])[model_data["feature_columns"]]
    probabilities = model.predict_proba(X)[0]
    return {label: float(p) for label, p in zip(model.classes_, probabilities)}


def predict_ripeness(image_bgr, model_data, box=None):
    """
    Predict the ripeness of a picture.
    Returns (label, confidence, features):
      label      -> "Unripe", "Semi-ripe", "Ripe" or "Unknown"
      confidence -> number between 0 and 1 (how sure the model is)
      features   -> the colour features that were measured
    box: optional (x1, y1, x2, y2) around the fruit; None = the centre box.
    """
    # 1. Measure the colour features (same function as dataset collection).
    features = extract_features(image_bgr, box)

    # 2. Probability of each class; the most likely one is the prediction.
    probabilities = get_class_probabilities(features, model_data)
    label = max(probabilities, key=probabilities.get)
    confidence = probabilities[label]

    # 3. If the model is not confident enough, do not guess.
    if confidence < CONFIDENCE_THRESHOLD:
        label = "Unknown"

    return label, confidence, features


def main():
    model_data = load_model()
    if model_data is None:
        print("No trained model found. Run  python train_model.py  first.")
        return

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not open the picture: {image_path}")
            return
        print(f"Using picture: {image_path}")
    else:
        print("Taking a picture with the webcam... hold the fruit in the centre.")
        image = capture_one_frame()
        if image is None:
            print("Could not take a picture from the webcam.")
            return

    label, confidence, features = predict_ripeness(image, model_data)
    print(f"\nModel used:  {model_data['model_name']}")
    print(f"Features:    {features}")
    print(f"Prediction:  {label}")
    print(f"Confidence:  {confidence * 100:.1f}%")


if __name__ == "__main__":
    main()
