import numpy as np

from src import config
from src.preprocess import preprocess


def load_model(name=None):
    """Returns a Keras model, or None if the file is missing (dummy mode)."""
    name = name or config.BEST_MODEL
    path = config.model_path(name)
    if path is None:
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(str(path))


def _model_img_size(model):
    """Returns (width, height) from model.input_shape if available, else None."""
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, (tuple, list)) and len(shape) == 4 and shape[1] and shape[2]:
        return (int(shape[2]), int(shape[1]))
    return None


def predict(model, rgb_image, threshold=None):
    """Returns (label, confidence, probs). Fake probabilities when model is None."""
    threshold = config.CONF_THRESHOLD if threshold is None else threshold
    names = config.CLASS_NAMES
    if model is None:
        probs = np.random.dirichlet(np.ones(len(names)))
    else:
        batch = preprocess(rgb_image, img_size=_model_img_size(model))
        probs = model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = names[idx] if conf >= threshold else "Unknown"
    return label, conf, probs
