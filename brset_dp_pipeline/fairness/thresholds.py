"""Threshold selection (Problem F.5-6). Prespecified analyses: the
default threshold (0.5), a data-driven discrimination criterion
(Youden's J), and a configurable sensitivity-target operating point.
THE TEST FOLD IS NEVER USED FOR THRESHOLD SELECTION -- every function
here takes "selection data" (train/validation) as input and is applied
to a DIFFERENT set of (held-out) predictions by the caller; nothing in
this module has access to test-fold labels.

Neither Youden's J nor the sensitivity-target policy is asserted here
to be a clinically validated screening threshold. Youden's J is a
data-driven discrimination-maximizing criterion (it maximizes
TPR - FPR on validation data, with no reference to any clinical
decision cost); presenting it as "the" clinically motivated threshold
without a cited clinical decision analysis would overstate what this
module does. The sensitivity-target policy's target value is
configurable and, unless a human author has supplied and approved a
clinically defensible target with citation, must be treated as
PROVISIONAL -- a research choice illustrating the mechanism, not a
recommended operating point.
"""

import numpy as np
from sklearn.metrics import roc_curve

DEFAULT_THRESHOLD = 0.5

# Provisional research default -- NOT a clinical recommendation. Any
# manuscript or report using this value must label it explicitly as
# provisional and unapproved until a human author supplies a cited,
# clinically defensible target (see this module's docstring and
# select_threshold_for_target_sensitivity_with_fallback's docstring).
PROVISIONAL_DEFAULT_TARGET_SENSITIVITY = 0.90


def select_threshold_youden(y_val_true, y_val_proba) -> float:
    """Youden's J statistic (TPR - FPR) maximized over the ROC curve,
    computed ONLY on the provided validation labels/scores. This is a
    data-driven discrimination-maximizing criterion, not inherently a
    clinically motivated screening threshold -- it does not weigh
    false negatives against false positives by any clinical cost."""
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
    """Lowest-FPR threshold achieving at least target_sensitivity (TPR)
    on the validation data. Raises ValueError if the target cannot be
    achieved on this validation split -- see
    select_threshold_for_target_sensitivity_with_fallback for a
    non-raising variant that instead reports the highest achievable
    sensitivity and flags the target as not achieved (needed for
    per-fold loops where one fold's target-infeasibility should not
    abort the whole run). target_sensitivity is caller-supplied and
    configurable; this function does not itself assert any target
    value is clinically appropriate."""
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
    # threshold still meeting target) -- equivalently, the highest
    # specificity among thresholds meeting the sensitivity target.
    best_idx = eligible[np.argmin(fpr[eligible])]
    return float(thresholds[best_idx])


def select_threshold_for_target_sensitivity_with_fallback(
    y_val_true, y_val_proba, target_sensitivity: float
) -> dict:
    """Same selection rule as select_threshold_for_target_sensitivity
    (highest-specificity threshold among those meeting the sensitivity
    target, selected on validation data only), but never raises when
    the target is infeasible on a given validation split: falls back
    to the threshold giving the highest achievable sensitivity on that
    split and reports target_achieved=False rather than aborting the
    caller's per-fold loop. Always returns a dict with:

    - threshold: float, the selected threshold.
    - target_achieved: bool, whether target_sensitivity was reached.
    - achieved_sensitivity: float, the TPR actually achieved at the
      returned threshold (== target_sensitivity or higher when
      target_achieved is True; the best available TPR otherwise).
    - target_sensitivity: float, echoed back for downstream logging.

    target_sensitivity is a caller-supplied, configurable value -- see
    this module's docstring on why it must be treated as provisional
    absent a cited clinical justification."""
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    y_val_true = np.asarray(y_val_true)
    if len(np.unique(y_val_true)) < 2:
        raise ValueError(
            "select_threshold_for_target_sensitivity_with_fallback requires "
            "both classes in validation data"
        )
    fpr, tpr, thresholds = roc_curve(y_val_true, y_val_proba)
    eligible = np.where(tpr >= target_sensitivity)[0]
    if len(eligible) > 0:
        best_idx = eligible[np.argmin(fpr[eligible])]
        return {
            "threshold": float(thresholds[best_idx]),
            "target_achieved": True,
            "achieved_sensitivity": float(tpr[best_idx]),
            "target_sensitivity": float(target_sensitivity),
        }
    # Target infeasible on this validation split: fall back to the
    # highest achievable sensitivity; among ties, the highest
    # specificity (lowest FPR).
    max_tpr = tpr.max()
    best_of_max = np.where(tpr == max_tpr)[0]
    best_idx = best_of_max[np.argmin(fpr[best_of_max])]
    return {
        "threshold": float(thresholds[best_idx]),
        "target_achieved": False,
        "achieved_sensitivity": float(tpr[best_idx]),
        "target_sensitivity": float(target_sensitivity),
    }


def apply_threshold(y_proba, threshold: float) -> np.ndarray:
    return (np.asarray(y_proba) >= threshold).astype(int)
