"""Tests for brset_dp_pipeline.fairness.metrics -- full clinical metric
set, graceful single-class handling (Problem F)."""

import numpy as np

from brset_dp_pipeline.fairness.metrics import (
    calibration_intercept_slope,
    compute_clinical_metrics,
    expected_calibration_error,
)


def test_all_required_metrics_present():
    y_true = [0, 0, 1, 1, 0, 1, 0, 1]
    y_pred = [0, 1, 1, 1, 0, 0, 0, 1]
    y_proba = [0.1, 0.6, 0.9, 0.8, 0.2, 0.4, 0.3, 0.7]
    m = compute_clinical_metrics(y_true, y_pred, y_proba)
    required = {
        "sensitivity",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "ppv",
        "npv",
        "balanced_accuracy",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "calibration_intercept",
        "calibration_slope",
        "expected_calibration_error",
        "prediction_positive_rate",
        "outcome_prevalence",
        "n",
        "n_positive",
        "n_negative",
    }
    assert required <= set(m.keys())


def test_perfect_classifier_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    m = compute_clinical_metrics(y_true, y_pred, None)
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0
    assert m["false_positive_rate"] == 0.0
    assert m["false_negative_rate"] == 0.0


def test_single_class_subgroup_degrades_gracefully_not_a_crash():
    y_true = [1, 1, 1, 1]  # single class
    y_pred = [1, 0, 1, 1]
    y_proba = [0.9, 0.4, 0.8, 0.6]
    m = compute_clinical_metrics(y_true, y_pred, y_proba)  # must not raise
    assert (
        m["roc_auc"] != m["roc_auc"] or m["roc_auc"] is None or np.isnan(m["roc_auc"])
    )
    assert m["specificity"] != m["specificity"]  # NaN: no negatives exist


def test_empty_group_does_not_crash():
    m = compute_clinical_metrics([], [], [])
    assert m["n"] == 0


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    rng = np.random.default_rng(0)
    y_proba = rng.uniform(0, 1, 2000)
    y_true = (rng.uniform(0, 1, 2000) < y_proba).astype(int)
    ece = expected_calibration_error(y_true, y_proba, n_bins=10)
    assert ece < 0.05  # well-calibrated by construction


def test_ece_is_high_for_badly_miscalibrated_predictions():
    y_true = np.array([0] * 100)
    y_proba = np.array([0.95] * 100)  # confidently wrong
    ece = expected_calibration_error(y_true, y_proba, n_bins=10)
    assert ece > 0.8


def test_calibration_slope_near_one_for_well_calibrated_data():
    rng = np.random.default_rng(1)
    y_proba = rng.uniform(0.05, 0.95, 3000)
    y_true = (rng.uniform(0, 1, 3000) < y_proba).astype(int)
    intercept, slope = calibration_intercept_slope(y_true, y_proba)
    assert 0.5 < slope < 1.5
    assert abs(intercept) < 0.5


def test_calibration_returns_nan_for_single_class():
    intercept, slope = calibration_intercept_slope([1, 1, 1], [0.5, 0.6, 0.7])
    assert intercept != intercept and slope != slope
