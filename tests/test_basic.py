import numpy as np

from src import config
from src.predict import predict
from src.preprocess import preprocess


def test_preprocess_shape():
    img = np.random.randint(0, 255, (240, 320, 3), dtype="uint8")
    out = preprocess(img)
    assert out.shape == (1, config.IMG_SIZE[1], config.IMG_SIZE[0], 3)
    assert out.max() <= 1.0 if config.RESCALE else True


def test_predict_dummy():
    img = np.random.randint(0, 255, (100, 100, 3), dtype="uint8")
    label, conf, probs = predict(None, img)
    assert 0.0 <= conf <= 1.0
    assert len(probs) == len(config.CLASS_NAMES)
