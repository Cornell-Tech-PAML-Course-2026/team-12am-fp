"""Classification metrics implemented with NumPy only."""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.astype(np.int64).ravel(), y_pred.astype(np.int64).ravel()):
        cm[t, p] += 1
    return cm


def precision_recall_f1_per_class(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = np.zeros(num_classes, dtype=np.float64)
    rec = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        pre[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if pre[c] + rec[c] > 0:
            f1[c] = 2 * pre[c] * rec[c] / (pre[c] + rec[c])
    return pre, rec, f1


def macro_avg(values: np.ndarray) -> float:
    return float(np.mean(values))
