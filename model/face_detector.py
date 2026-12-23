from functools import lru_cache
from urllib.request import urlretrieve

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .config import FACE_PATH, FACE_URL


@lru_cache(maxsize=1)  # create the detector only once
def load_detector():
    if not FACE_PATH.exists():
        urlretrieve(FACE_URL, FACE_PATH)
    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(FACE_PATH)))
    return vision.FaceDetector.create_from_options(options)


def find_faces(rgb):
    """Return an (x, y, width, height) box for every face in an RGB image."""
    found = load_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    height, width = rgb.shape[:2]
    boxes = []
    for detection in found.detections:
        b = detection.bounding_box
        # keep the box inside the image
        x1, y1 = max(b.origin_x, 0), max(b.origin_y, 0)
        x2 = min(b.origin_x + b.width, width)
        y2 = min(b.origin_y + b.height, height)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes
