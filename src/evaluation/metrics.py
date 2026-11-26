"""Classification metrics (no external deps beyond sklearn)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    probs: np.ndarray | None = None,
                    class_names: list[str] | None = None) -> dict:
    """Return accuracy, macro/weighted F1, precision, recall, confusion matrix."""
    labels = list(range(int(max(y_true.max(), y_pred.max())) + 1)) if len(y_true) else []
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if class_names:
        out["per_class_f1"] = {
            name: float(f1_score(y_true, y_pred, labels=[i], average="macro",
                                 zero_division=0))
            for i, name in enumerate(class_names)
        }
    if probs is not None:
        # mean confidence of the predicted class
        out["mean_predicted_confidence"] = float(
            np.mean(probs[np.arange(len(y_pred)), y_pred])
        )
    return out
