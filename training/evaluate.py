"""Model evaluation utilities for SENTINEL AI."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, confusion matrix, and ROC-AUC."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else ([0.0, 1.0], [0.0, 1.0], [])

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1_score": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }
