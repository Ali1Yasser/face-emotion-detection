import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from model.config import MODEL_PATH
from model.predict import inference
from ui.draw import draw_faces
from ui.live import live_feed

st.title("Face emotion detection")
st.write("Upload a photo, take a snapshot or use the live camera.")

if not MODEL_PATH.exists():
    st.error("Put emotion_model.keras inside the model folder, then reload.")
    st.stop()

source = st.radio("Image source", ["Upload a photo", "Take a snapshot", "Live camera"],
                  horizontal=True)

if source == "Live camera":
    live_feed()
    st.stop()

if source == "Upload a photo":
    file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Snapshot")

if file:
    # exif_transpose fixes sideways phone photos
    rgb = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    results = inference(rgb)
    st.image(draw_faces(rgb, results))

    if not results:
        st.warning("No face found. Try a closer, well-lit photo facing the camera.")
    for i, face in enumerate(results, start=1):
        st.subheader(f"Face {i}: {face['emotion']} ({face['confidence']:.0%})")
        st.bar_chart(face["scores"])
