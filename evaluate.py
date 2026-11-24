"""
Usage (from the project root):
  python evaluate.py --dummy                 test the code without models
  python evaluate.py --data_dir test_data    real evaluation

test_data/ needs one subfolder per class (same folders as training).
Optional: save each model's history as results/<NAME>_history.json
  json.dump(history.history, open("results/CNN_history.json", "w"))
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from src import config

RESULTS = str(config.ROOT / "results")
os.makedirs(RESULTS, exist_ok=True)


def load_test_data(data_dir):
    import tensorflow as tf
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, image_size=(config.IMG_SIZE[1], config.IMG_SIZE[0]),
        batch_size=32, shuffle=False, label_mode="int")
    xs, ys = [], []
    for x, y in ds:
        xs.append(x.numpy())
        ys.append(y.numpy())
    x = np.concatenate(xs).astype("float32")
    if config.RESCALE:
        x = x / 255.0
    return x, np.concatenate(ys), ds.class_names


def dummy_pred(y_true, acc):
    k = len(config.CLASS_NAMES)
    y_pred = y_true.copy()
    flip = np.random.rand(len(y_true)) > acc
    y_pred[flip] = np.random.randint(0, k, flip.sum())
    return y_pred


def plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(name):
    p = os.path.join(RESULTS, f"{name}_history.json")
    if not os.path.exists(p):
        return
    h = json.load(open(p))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axs, ("loss", "accuracy")):
        ax.plot(h[key], label="train")
        ax.plot(h["val_" + key], label="validation")
        ax.set_title(f"{name} {key}")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"{name}_curves.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="test_data")
    ap.add_argument("--dummy", action="store_true")
    args = ap.parse_args()

    names = list(config.CLASS_NAMES)
    if args.dummy:
        y_true = np.random.randint(0, len(names), 300)
        x = None
    else:
        x, y_true, folder_names = load_test_data(args.data_dir)
        if list(folder_names) != names:
            print("WARNING: folder order differs from labels.json")
            print(folder_names, names)
        names = list(folder_names)

    rows = []
    fake_acc = {"ANN": 0.4, "CNN": 0.7, "CNN_BN": 0.67}

    for name in config.MODEL_NAMES:
        path = config.model_path(name)
        if args.dummy:
            y_pred = dummy_pred(y_true, fake_acc.get(name, 0.6))
        else:
            if path is None:
                print(f"Skipping {name}: file not found in models/")
                continue
            import tensorflow as tf
            model = tf.keras.models.load_model(str(path))
            y_pred = np.argmax(model.predict(x, verbose=0), axis=1)

        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0)
        rows.append((name, acc, p, r, f1))

        report = classification_report(y_true, y_pred, target_names=names, zero_division=0)
        open(os.path.join(RESULTS, f"{name}_report.txt"), "w").write(report)
        print(f"\n=== {name} ===\n{report}")

        cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
        plot_confusion(cm, names, f"{name} confusion matrix",
                       os.path.join(RESULTS, f"{name}_confusion_matrix.png"))
        plot_history(name)

        wrong = np.where(y_true != y_pred)[0][:10]
        with open(os.path.join(RESULTS, f"{name}_wrong_predictions.txt"), "w") as f:
            for i in wrong:
                f.write(f"index {i}: actual={names[y_true[i]]}, predicted={names[y_pred[i]]}\n")

    with open(os.path.join(RESULTS, "comparison.csv"), "w") as f:
        f.write("model,accuracy,precision,recall,f1\n")
        for n, a, p, r, f1 in rows:
            f.write(f"{n},{a:.4f},{p:.4f},{r:.4f},{f1:.4f}\n")

    if rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([r[0] for r in rows], [r[1] * 100 for r in rows])
        ax.axhline(90, color="red", linestyle="--", label="90% target")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title("Model comparison")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "model_comparison.png"), dpi=150)
        plt.close(fig)
    print("\nSaved everything in results/")


if __name__ == "__main__":
    main()
