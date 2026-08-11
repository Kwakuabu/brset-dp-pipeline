"""Threshold selection (Problem F.5-6). Three prespecified analyses:
default threshold (0.5), a clinically motivated sensitivity target, and
a threshold selected on training/validation data only. THE TEST FOLD
IS NEVER USED FOR THRESHOLD SELECTION -- every function here takes
"selection data" (train/validation) as input and is applied to a
DIFFERENT set of (held-out) predictions by the caller; nothing in this
module has access to test-fold labels.
"""

import numpy as np
from sklearn.metrics import roc_curve

DEFAULT_THRESHOLD = 0.5


def select_threshold_youden(y_val_true, y_val_proba) -> float:
    """Youden's J statistic (TPR - FPR) maximized over the ROC curve,
    computed ONLY on the provided validation labels/scores."""
    y_val_true = np.asarray(y_val_true)
    if len(np.unique(y_val_true)) < 2:
        raise ValueError(
            "select_threshold_youden requires both classes in validation data"
        )
    fpr, tpr, thresholds = roc_curve(y_val_true, y_val_proba)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def select_threshold_for_target_sensitivity(
    y_val_true, y_val_proba, target_sensitivity: float
) -> float:
    """Lowest threshold achieving at least target_sensitivity (TPR) on
    the validation data -- a clinically motivated operating point for a
    screening task (Problem F.5)."""
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    y_val_true = np.asarray(y_val_true)
    if len(np.unique(y_val_true)) < 2:
        raise ValueError(
            "select_threshold_for_target_sensitivity requires both classes"
        )
    fpr, tpr, thresholds = roc_curve(y_val_true, y_val_proba)
    eligible = np.where(tpr >= target_sensitivity)[0]
    if len(eligible) == 0:
        raise ValueError(
            f"No threshold on the validation ROC curve achieves "
            f"sensitivity >= {target_sensitivity}"
        )
    # among eligible points, the one with the lowest FPR (tightest
    # threshold still meeting target)
    best_idx = eligible[np.argmin(fpr[eligible])]
    return float(thresholds[best_idx])


def apply_threshold(y_proba, threshold: float) -> np.ndarray:
    return (np.asarray(y_proba) >= threshold).astype(int)
