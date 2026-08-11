"""Full clinical metric set for fairness/performance evaluation
(Problem F). Macro-F1 alone (the legacy Track E metric) is
insufficient -- computes sensitivity/specificity/FPR/FNR/PPV/NPV,
balanced accuracy, macro-F1, ROC-AUC, PR-AUC, Brier score, calibration
intercept/slope, and expected calibration error, all from a single set
of (y_true, y_pred, y_proba), and degrades gracefully (documented NaN,
not a crash) when a metric is not estimable for a given group (e.g.
single-class subgroups).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

DEFAULT_ECE_BINS = 10


def _safe_div(numerator, denominator):
    return float(numerator) / denominator if denominator > 0 else np.nan


def expected_calibration_error(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = DEFAULT_ECE_BINS
) -> float:
    """ECE with declared, fixed-width bins over [0,1] (Problem F)."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (
            (y_proba > lo) & (y_proba <= hi)
            if lo > 0
            else (y_proba >= lo) & (y_proba <= hi)
        )
        n_bin = int(in_bin.sum())
        if n_bin == 0:
            continue
        acc_bin = y_true[in_bin].mean()
        conf_bin = y_proba[in_bin].mean()
        ece += (n_bin / n) * abs(acc_bin - conf_bin)
    return float(ece)


def calibration_intercept_slope(y_true: np.ndarray, y_proba: np.ndarray) -> tuple:
    """Calibration-in-the-large (intercept) and calibration slope via
    logistic regression of y_true on logit(y_proba) (standard approach,
    e.g. Steyerberg 2009). Returns (intercept, slope), both NaN if not
    estimable (single-class y_true, or degenerate y_proba)."""
    y_true = np.asarray(y_true)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    logit = np.log(y_proba / (1 - y_proba))
    try:
        model = LogisticRegression()
        model.fit(logit.reshape(-1, 1), y_true)
        return float(model.intercept_[0]), float(model.coef_[0][0])
    except ValueError:
        return np.nan, np.nan


def compute_clinical_metrics(
    y_true, y_pred, y_proba=None, ece_bins: int = DEFAULT_ECE_BINS
) -> dict:
    """Computes the full Problem F metric set for one group's
    predictions. y_proba may be None (metrics requiring it are NaN)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    n_classes = len(np.unique(y_true))

    tn, fp, fn, tp = 0, 0, 0, 0
    if n_classes >= 1 and len(np.unique(y_pred)) >= 1:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

    sensitivity = _safe_div(tp, tp + fn)  # TPR / recall
    specificity = _safe_div(tn, tn + fp)  # TNR
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    ppv = _safe_div(tp, tp + fp)  # precision
    npv = _safe_div(tn, tn + fn)

    metrics = {
        "n": n,
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "ppv": ppv,
        "npv": npv,
        "balanced_accuracy": (
            balanced_accuracy_score(y_true, y_pred) if n_classes >= 2 else np.nan
        ),
        "macro_f1": (
            f1_score(y_true, y_pred, average="macro", zero_division=0)
            if n_classes >= 1
            else np.nan
        ),
        "prediction_positive_rate": _safe_div(int((y_pred == 1).sum()), n),
        "outcome_prevalence": _safe_div(int((y_true == 1).sum()), n),
    }

    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=float)
        metrics["roc_auc"] = (
            roc_auc_score(y_true, y_proba) if n_classes >= 2 else np.nan
        )
        metrics["pr_auc"] = (
            average_precision_score(y_true, y_proba) if n_classes >= 2 else np.nan
        )
        metrics["brier_score"] = brier_score_loss(y_true, y_proba) if n >= 1 else np.nan
        intercept, slope = calibration_intercept_slope(y_true, y_proba)
        metrics["calibration_intercept"] = intercept
        metrics["calibration_slope"] = slope
        metrics["expected_calibration_error"] = (
            expected_calibration_error(y_true, y_proba, ece_bins) if n >= 1 else np.nan
        )
    else:
        for key in (
            "roc_auc",
            "pr_auc",
            "brier_score",
            "calibration_intercept",
            "calibration_slope",
            "expected_calibration_error",
        ):
            metrics[key] = np.nan

    return metrics
