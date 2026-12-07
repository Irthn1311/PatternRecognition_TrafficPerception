"""Supplemental grayscale HOG + linear SVM baseline on the frozen development split."""
import time
from pathlib import Path

import numpy as np

from project3_ml.gtsrb import LABELS, sha256
from project3_ml.m1.data import MANIFEST_HASH, development_arrays, write_json
from project3_ml.m1.metrics import matrix, report
from project3_ml.m1.train import RUNS, provenance

CS = (0.1, 1.0)
HOG = {"size": 64, "cell": 8, "bins": 9, "block": "2x2 stride one cell, L2-Hys",
       "gradient": "centered differences with padded edge, unsigned, orientation interpolation",
       "grayscale": "ITU-R BT.601 luma", "class_weight": "balanced", "seed": 42}


def hog_block(rgb):
    gray = np.einsum("nhwc,c->nhw", rgb, np.array([.299, .587, .114], dtype=np.float32)) / 255
    pad = np.pad(gray, ((0, 0), (1, 1), (1, 1)), mode="edge")
    gx = pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]
    gy = pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]
    mag = np.hypot(gx, gy)
    orientation = np.arctan2(gy, gx) % np.pi * (9 / np.pi)
    first = np.floor(orientation).astype(np.int64)
    fraction = orientation - first
    hist = []
    for bin_id in range(9):
        votes = mag * ((first % 9 == bin_id) * (1 - fraction) + ((first + 1) % 9 == bin_id) * fraction)
        hist.append(votes.reshape(-1, 8, 8, 8, 8).sum(axis=(2, 4), dtype=np.float32))
    cells = np.stack(hist, axis=-1)
    blocks = np.concatenate((cells[:, :-1, :-1], cells[:, 1:, :-1],
                             cells[:, :-1, 1:], cells[:, 1:, 1:]), axis=-1)
    blocks /= np.sqrt(np.square(blocks).sum(axis=-1, keepdims=True) + 1e-8)
    np.minimum(blocks, .2, out=blocks)
    blocks /= np.sqrt(np.square(blocks).sum(axis=-1, keepdims=True) + 1e-8)
    return blocks.reshape(len(rgb), -1)


def features(images):
    output = np.empty((len(images), 1764), dtype=np.float32)
    for i in range(0, len(images), 128):
        output[i:i + 128] = hog_block(images[i:i + 128])
    return output


def run():
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits
    import sklearn

    directory = RUNS / "E0"
    receipt_path = directory / "validation.json"
    if receipt_path.exists():
        raise ValueError("Supplemental baseline was already run")
    provenance()
    started = time.perf_counter()
    train, train_targets = development_arrays("train")
    val, val_targets = development_arrays("val")
    train_x, val_x = features(train), features(val)
    rows = []
    best = None
    for c in CS:
        start = time.perf_counter()
        with threadpool_limits(limits=2):
            svm = LinearSVC(C=c, class_weight="balanced", dual=False, random_state=42, max_iter=300)
            svm.fit(train_x, train_targets)
            metrics = report(matrix(val_targets, svm.predict(val_x)))
        rows.append({"C": c, "fit_validation_seconds": time.perf_counter() - start,
                     "iterations": int(svm.n_iter_), "validation_macro_f1": metrics["macro_f1"]})
        if best is None or metrics["macro_f1"] > best[0]["macro_f1"]:
            best = (metrics, c, svm.coef_, svm.intercept_)
    metrics, c, coefficients, intercept = best
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "linear_svm.npz"
    np.savez(checkpoint, coefficients=coefficients, intercept=intercept)
    receipt = {"status": "PASS", "method": "HOG LinearSVC", "manifest_sha256": MANIFEST_HASH,
               "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": sha256(checkpoint),
               "hog": HOG, "C_trials": rows, "selected_C": c, "validation": metrics,
               "total_seconds": time.perf_counter() - started, "sklearn": sklearn.__version__}
    write_json(receipt_path, receipt)
    print(f"E0 selected C={c} with validation macro-F1={metrics['macro_f1']:.5f}")
    return receipt


def frozen_test(receipt, images, labels):
    path = Path(receipt["checkpoint"])
    if sha256(path) != receipt["checkpoint_sha256"]:
        raise ValueError("Frozen E0 checkpoint differs")
    with np.load(path, allow_pickle=False) as model:
        predictions = (features(images) @ model["coefficients"].T + model["intercept"]).argmax(axis=1)
    if predictions.max() >= len(LABELS):
        raise ValueError("Unsupported classical class mapping")
    return {"checkpoint_sha256": receipt["checkpoint_sha256"], "test": report(matrix(labels, predictions))}


if __name__ == "__main__":
    run()
