# Fruit Recognition System

Real-time fruit recognition using an ANN and a CNN, with an OpenCV live demo and a Streamlit web app.

## Project Structure

```
Fruit-Recognition-System/
├── src/                 # Shared code for the demo and web app
│   ├── config.py        # Settings (image size, paths, threshold)
│   ├── preprocess.py    # Resize, BGR to RGB, normalize
│   ├── predict.py       # Load model, predict label + confidence
│   └── utils.py         # Helpers (drawing labels on frames)
├── app/                 # Streamlit web app
├── notebooks/           # Colab training notebooks
├── models/              # Trained model and labels.json
├── tests/               # Basic tests
├── live_demo.py         # OpenCV live webcam demo
└── .python-version      # Python 3.11
```

## Setup

1. Install **Python 3.11** (not 3.12 or newer, TensorFlow needs 3.11)
2. Create the environment:
   ```
   py -3.11 -m venv .venv
   ```
3. Activate it (Windows):
   ```
   .venv\Scripts\activate
   ```
4. Install dependencies (added once versions are finalized):
   ```
   pip install -r requirements.txt
   ```