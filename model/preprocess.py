import cv2
import numpy as np


def preprocess(rgb, box):
    """Crop one face and turn it into the input the model was trained on."""
    x, y, w, h = box
    face = rgb[y:y + h, x:x + w]
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (48, 48))
    # Shape (1, 48, 48, 1). Scaling is done inside the model.
    return gray.astype(np.float32)[None, :, :, None]
