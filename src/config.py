import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LABELS_PATH = MODELS_DIR / "labels.json"

# Used only if models/labels.json is missing (dummy mode)
DEFAULT_CLASS_NAMES = ["apple", "banana", "grape", "orange", "strawberry"]

IMG_SIZE = (100, 100)       # (width, height) used in training
RESCALE = False              # True: divide pixels by 255 here. False if the model has a Rescaling layer

# File names without extension. Both .keras and .h5 are searched in models/
MODEL_NAMES = {
    "ANN": "ann_set3_long",
    "CNN": "cnn_set3_128",
    "CNN_BN": "cnn_bn",
}
BEST_MODEL = "CNN"

CONF_THRESHOLD = 0.60       # below this the label is "Unknown"
PREDICT_EVERY_N_FRAMES = 5


def load_class_names():
    """Reads models/labels.json. Accepts a list, {"0": "apple"} or {"apple": 0}."""
    if not LABELS_PATH.exists():
        return list(DEFAULT_CLASS_NAMES)
    data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        keys_are_idx = all(str(k).isdigit() for k in data)
        if keys_are_idx:
            return [data[k] for k in sorted(data, key=int)]
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return list(DEFAULT_CLASS_NAMES)


CLASS_NAMES = load_class_names()


def model_path(name):
    """Returns the model file path if it exists, else None."""
    base = MODEL_NAMES[name]
    for ext in (".keras", ".h5"):
        p = MODELS_DIR / (base + ext)
        if p.exists():
            return p
    return None


def available_models():
    return [n for n in MODEL_NAMES if model_path(n) is not None]
