"""
web_image.py
------------
Download a picture from an image link (URL) typed by the user in the app.

Tip for the user: on Google Images or any website, right-click the picture and
choose "Copy image address". That gives a link that points to the picture itself.
"""

import urllib.request

import cv2
import numpy as np

MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024     # do not download files bigger than 15 MB
TIMEOUT_SECONDS = 10
USER_AGENT = "Mozilla/5.0 (FruitRipenessLab educational app)"


def load_image_from_url(url):
    """
    Returns (image, message).
      image   -> the picture as an OpenCV BGR array, or None if it failed
      message -> what went wrong (empty text when it worked)
    It never crashes the app: every problem is turned into a message.
    """
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        return None, "The link must start with http:// or https://"

    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            data = response.read(MAX_DOWNLOAD_BYTES + 1)
    except Exception as error:
        return None, f"Could not download the link ({error})."

    if len(data) > MAX_DOWNLOAD_BYTES:
        return None, "The file is too big (more than 15 MB)."

    # Turn the downloaded bytes into a picture. If the link was a web PAGE and
    # not a picture, this gives None.
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, ("That link is a web page, not a picture. Right-click the picture "
                      "and choose 'Copy image address', then paste that link.")
    return image, ""
