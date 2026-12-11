"""
camera.py
---------
Small helper functions for the laptop webcam (using OpenCV).
Both the dataset collector and the app use these, so pictures are
always taken in the same way.
"""

import platform

import cv2

# 0 = the laptop's built-in webcam. If you have another camera, try 1.
DEFAULT_CAMERA_INDEX = 0

# When a webcam starts, its first frames are dark while it adjusts
# brightness (auto-exposure). We throw away this many frames first.
WARMUP_FRAMES = 15


def open_camera(camera_index=DEFAULT_CAMERA_INDEX):
    """Open the webcam. Returns the camera object, or None if it failed."""
    if platform.system() == "Windows":
        # On Windows the DirectShow (DSHOW) driver opens the webcam much
        # faster than the default one, which can hang for a long time.
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        return None
    # Ask for a normal 640x480 picture size.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


def capture_one_frame(camera_index=DEFAULT_CAMERA_INDEX):
    """
    Open the webcam, take ONE picture, close the webcam.
    Returns the picture (BGR image) or None if something went wrong.
    """
    camera = open_camera(camera_index)
    if camera is None:
        return None

    frame = None
    for _ in range(WARMUP_FRAMES):
        success, new_frame = camera.read()
        if success:
            frame = new_frame

    camera.release()  # always free the webcam for other programs
    return frame
