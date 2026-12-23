"""Module 07: Classification metrics & inner-OOF decision threshold calibration (t*)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc")


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5

    return {
        "accuracy": 100.0 * float(accuracy_score(y_true, y_pred)),
        "precision": 100.0 * float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": 100.0 * float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": 100.0 * float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": 100.0 * specificity,
        "roc_auc": auc,
    }


def calibrate_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, metric: str = "f1", grid_size: int = 81
) -> float:
    thresholds = np.linspace(0.10, 0.90, grid_size)
    best_t, best_score = 0.50, -1.0
    for t in thresholds:
        m = compute_classification_metrics(y_true, y_prob, threshold=float(t))
        score = (m["recall"] + m["specificity"]) / 100.0 - 1.0 if metric == "youden" else m["f1"]
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t
