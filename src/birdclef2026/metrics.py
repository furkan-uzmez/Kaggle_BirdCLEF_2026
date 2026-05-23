from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_roc_auc_skip_empty(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")

    aucs: list[float] = []
    for class_idx in range(y_true.shape[1]):
        class_true = y_true[:, class_idx]
        positive_count = class_true.sum()
        if positive_count == 0 or positive_count == len(class_true):
            continue
        aucs.append(float(roc_auc_score(class_true, y_score[:, class_idx])))

    if not aucs:
        return float("nan")
    return float(np.mean(aucs))
