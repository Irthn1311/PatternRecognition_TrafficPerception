"""Shared all-class validation and test metrics."""
import numpy as np

from project3_ml.gtsrb import LABELS


def report(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    correct = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(len(LABELS)), where=denominator != 0)

    precision = ratio(correct, predicted)
    recall = ratio(correct, support)
    f1 = ratio(2 * correct, predicted + support)
    total = int(support.sum())
    return {"n": total, "accuracy": float(correct.sum() / total) if total else 0.0,
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "confusion": confusion.tolist(),
            "per_class": [{"class_id": i, "label": label, "support": int(support[i]),
                           "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                          for i, label in enumerate(LABELS)]}


def matrix(targets, predictions):
    classes = len(LABELS)
    return np.bincount(np.asarray(targets) * classes + np.asarray(predictions),
                       minlength=classes ** 2).reshape(classes, classes)
