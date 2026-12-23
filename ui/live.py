import cv2
import streamlit as st

from model.predict import inference
from .draw import draw_faces


def live_feed():
    """Read the computer's camera frame by frame (works when run locally)."""
    if not st.toggle("Start camera"):
        return
    camera = cv2.VideoCapture(0)
    screen = st.empty()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                st.error("Could not read the camera. Close other apps that use it.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            screen.image(draw_faces(rgb, inference(rgb)))
    finally:
        camera.release()  # runs when the toggle is switched off
