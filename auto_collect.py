"""
auto_collect.py
---------------
HANDS-FREE version of collect_dataset.py.

The program tells you on screen which fruit to show, counts down,
then takes the photos by itself. You only hold the fruit in the box
and turn it slowly. No keys to press. (Press Q to stop early.)

It uses the same save_sample() function as collect_dataset.py, so the
CSV and images are exactly the same format.

Run it with:   python auto_collect.py
"""

import time

import cv2

from collect_dataset import count_per_label, prepare_folders_and_csv, read_existing_rows, save_sample
from utils.camera import DEFAULT_CAMERA_INDEX, open_camera
from utils.image_processing import coloured_pixel_percent, draw_roi_box

# Which fruits to collect, in order: (Fruit_ID, label)
FRUIT_PLAN = [
    ("U01", "Unripe"), ("U02", "Unripe"), ("U03", "Unripe"),
    ("S01", "Semi-ripe"), ("S02", "Semi-ripe"), ("S03", "Semi-ripe"),
    ("R01", "Ripe"), ("R02", "Ripe"), ("R03", "Ripe"),
]
PHOTOS_PER_FRUIT = 10
SECONDS_TO_GET_READY = 10     # time to swap to the next fruit
SECONDS_BETWEEN_PHOTOS = 0.8  # turn the fruit slowly during this time
LIGHTING = "Room_Light"
# At least this % of the white box must be coloured (fruit), otherwise
# no photo is taken. This stops it saving pictures of an empty scene.
MIN_FRUIT_PERCENT = 30

WINDOW_NAME = "AUTO collection - hold the fruit inside the white box (Q = stop)"


def show(camera, lines, color=(0, 255, 255)):
    """Read one frame, draw the box and text on a copy, display it. Returns the clean frame."""
    success, frame = camera.read()
    if not success:
        return None, False
    preview = draw_roi_box(frame)
    for i, text in enumerate(lines):
        cv2.putText(preview, text, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.imshow(WINDOW_NAME, preview)
    key = cv2.waitKey(1) & 0xFF
    stop = key == ord("q") or key == ord("Q") or key == 27
    return frame, stop


def main():
    prepare_folders_and_csv()
    camera = open_camera(DEFAULT_CAMERA_INDEX)
    if camera is None:
        print("ERROR: could not open the webcam.")
        return

    print("=== Automatic dataset collection ===")
    for number, (fruit_id, label) in enumerate(FRUIT_PLAN, start=1):
        print(f"\nFruit {number}/{len(FRUIT_PLAN)}: {fruit_id} ({label})")

        # 1. Countdown: time to put the next fruit in front of the camera.
        end_time = time.time() + SECONDS_TO_GET_READY
        while time.time() < end_time:
            seconds_left = int(end_time - time.time()) + 1
            frame, stop = show(camera, [
                f"Fruit {number}/{len(FRUIT_PLAN)}:  {label.upper()}  ({fruit_id})",
                f"Put the {label} fruit in the box",
                f"Photos start in {seconds_left} s",
            ])
            if stop or frame is None:
                camera.release(); cv2.destroyAllWindows()
                print("Stopped."); return

        # 2. Take the photos automatically.
        photo = 0
        next_photo_time = time.time()
        while photo < PHOTOS_PER_FRUIT:
            frame, stop = show(camera, [
                f"{label.upper()} ({fruit_id})  photo {photo + 1}/{PHOTOS_PER_FRUIT}",
                "Turn the fruit slowly...",
            ], color=(0, 0, 255))
            if stop or frame is None:
                camera.release(); cv2.destroyAllWindows()
                print("Stopped."); return
            # Safety check: only save if a fruit is really inside the box.
            fruit_visible = coloured_pixel_percent(frame) >= MIN_FRUIT_PERCENT
            if not fruit_visible:
                show(camera, ["NO FRUIT IN THE BOX - waiting...",
                              f"Hold the {label} fruit inside the white box"],
                     color=(0, 0, 255))
            elif time.time() >= next_photo_time:
                save_sample(frame, fruit_id, LIGHTING, label)
                photo += 1
                next_photo_time = time.time() + SECONDS_BETWEEN_PHOTOS

    camera.release()
    cv2.destroyAllWindows()
    counts = count_per_label(read_existing_rows())
    print(f"\nFinished. Unripe: {counts['Unripe']}, Semi-ripe: {counts['Semi-ripe']}, "
          f"Ripe: {counts['Ripe']}")


if __name__ == "__main__":
    main()
