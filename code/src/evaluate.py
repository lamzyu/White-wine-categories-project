"""Fixed three-class metrics; no data loading or fitting occurs here."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = [0, 1, 2]


def validate_labels(values, name="labels") -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name}: 必须为非空一维标签")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name}: 标签必须为有限数字 0/1/2")
    if not np.isin(array, LABELS).all():
        raise ValueError(f"{name}: 标签必须为 0/1/2")
    return array.astype(int)


def compute_metrics(y_true, y_pred) -> dict:
    """Return JSON-native metrics, always including all three classes."""
    truth = validate_labels(y_true, "y_true")
    pred = validate_labels(y_pred, "y_pred")
    if len(truth) != len(pred):
        raise ValueError("y_true/y_pred: 长度不一致")
    p, r, f, support = precision_recall_fscore_support(
        truth, pred, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            str(c): {"precision": float(p[c]), "recall": float(r[c]),
                     "f1": float(f[c]), "support": int(support[c])}
            for c in LABELS
        },
        "confusion_matrix": confusion_matrix(truth, pred, labels=LABELS).tolist(),
    }
