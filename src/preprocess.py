import numpy as np
from PIL import Image

from src import config


def preprocess(rgb_image, img_size=None):
    """rgb_image: numpy array (H, W, 3) in RGB. Returns (1, H, W, 3) float32."""
    size = img_size or config.IMG_SIZE
    img = Image.fromarray(np.asarray(rgb_image).astype("uint8")).convert("RGB")
    img = img.resize(size)
    arr = np.asarray(img, dtype="float32")
    if config.RESCALE:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def bgr_to_rgb(frame):
    """For OpenCV frames."""
    return frame[:, :, ::-1]
