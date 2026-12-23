from pathlib import Path

FOLDER = Path(__file__).parent
MODEL_PATH = FOLDER / "emotion_model.keras"
FACE_PATH = FOLDER / "blaze_face_short_range.tflite"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")

# Same order as the training folders (alphabetical)
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
