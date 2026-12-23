# Face Emotion Detection

Detects faces in an image or live camera feed and classifies each one into 7 emotions:
angry, disgust, fear, happy, neutral, sad and surprise.

## Features
- Upload a photo
- Take a snapshot with the camera
- Live camera (works only when run locally)
- Confidence score for each face

## How it works
1. **MediaPipe** finds the faces.
2. Each face is cropped, turned grayscale and resized to 48x48.
3. A fine-tuned **MobileNetV2** model predicts the emotion.
4. **Streamlit** shows the result.

## Results (FER2013 test set)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 53.6% | 0.48 |
| MobileNetV2 (used) | 64.0% | 0.63 |

## Run locally
Python 3.12 is recommended.

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    streamlit run app.py

On macOS or Linux, activate with `source .venv/bin/activate`.
The first run needs internet to download the face detector file.

## Project structure
    app.py                    Streamlit page
    model/config.py           Labels and file paths
    model/face_detector.py    Face detection
    model/preprocess.py       Face preprocessing
    model/predict.py          Emotion prediction
    model/emotion_model.keras Trained model
    ui/draw.py                Boxes and labels
    ui/live.py                Live camera
    notebook/                 Training notebook

## Dataset
[FER2013](https://www.kaggle.com/datasets/msambare/fer2013)

## Limitations
- Small or distant faces can be missed.
- Fear and sad are the hardest emotions for the model.
- The model overfits: training accuracy is much higher than validation accuracy.

## Team
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
