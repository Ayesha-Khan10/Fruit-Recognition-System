import cv2

from src import config
from src.predict import load_model, predict
from src.preprocess import bgr_to_rgb
from src.utils import draw_label

model = load_model(config.BEST_MODEL)
if model is None:
    print("Model file not found in models/. Running with dummy predictions.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam")

frame_count = 0
label, conf = "...", 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    if frame_count % config.PREDICT_EVERY_N_FRAMES == 0:
        label, conf, _ = predict(model, bgr_to_rgb(frame))
    frame_count += 1

    draw_label(frame, label, conf)
    cv2.imshow("Fruit Recognition (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
