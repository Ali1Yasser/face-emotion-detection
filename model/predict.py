from functools import lru_cache

import numpy as np
import tensorflow as tf

from .config import LABELS, MODEL_PATH
from .face_detector import find_faces
from .preprocess import preprocess


@lru_cache(maxsize=1)  # load the emotion model only once
def load_classifier():
    return tf.keras.models.load_model(MODEL_PATH)


def inference(rgb):
    """Take one RGB image and return a result for every face found."""
    rgb = np.ascontiguousarray(rgb)
    results = []
    for box in find_faces(rgb):
        scores = load_classifier().predict(preprocess(rgb, box), verbose=0)[0]
        best = int(np.argmax(scores))
        results.append({
            "box": box,
            "emotion": LABELS[best],
            "confidence": float(scores[best]),
            "scores": {name: float(s) for name, s in zip(LABELS, scores)},
        })
    return results
