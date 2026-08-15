"""Tests for brset_dp_pipeline.fairness.thresholds."""

from unittest.mock import patch

import numpy as np
import pytest

from brset_dp_pipeline.fairness.thresholds import (
    apply_threshold,
    select_threshold_for_target_sensitivity,
    select_threshold_for_target_sensitivity_with_fallback,
    select_threshold_youden,
)


def _synthetic_scores(n=500, seed=0):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, n)
    y_proba = np.clip(y_true * 0.5 + rng.normal(0.3, 0.2, n), 0, 1)
    return y_true, y_proba


def test_select_threshold_youden_between_0_and_1():
    y_true, y_proba = _synthetic_scores()
    t = select_threshold_youden(y_true, y_proba)
    assert 0.0 <= t <= 1.0


def test_select_threshold_youden_requires_both_classes():
    with pytest.raises(ValueError):
        select_threshold_youden([1, 1, 1], [0.5, 0.6, 0.7])


def test_target_sensitivity_threshold_achieves_at_least_target():
    y_true, y_proba = _synthetic_scores(n=1000)
    threshold = select_threshold_for_target_sensitivity(y_true, y_proba, 0.9)
    y_pred = apply_threshold(y_proba, threshold)
    tp = int(((y_pred == 1) & (np.array(y_true) == 1)).sum())
    fn = int(((y_pred == 0) & (np.array(y_true) == 1)).sum())
    achieved_sensitivity = tp / (tp + fn)
    assert achieved_sensitivity >= 0.9 - 0.02  # small tolerance for discrete ROC points


def test_target_sensitivity_out_of_range_raises():
    y_true, y_proba = _synthetic_scores()
    with pytest.raises(ValueError):
        select_threshold_for_target_sensitivity(y_true, y_proba, 1.5)


def test_apply_threshold_basic():
    preds = apply_threshold([0.1, 0.4, 0.5, 0.9], 0.5)
    assert list(preds) == [0, 0, 1, 1]


def test_fallback_matches_raising_version_when_target_achievable():
    y_true, y_proba = _synthetic_scores(n=1000)
    raising_threshold = select_threshold_for_target_sensitivity(y_true, y_proba, 0.9)
    result = select_threshold_for_target_sensitivity_with_fallback(y_true, y_proba, 0.9)
    assert result["target_achieved"] is True
    assert result["threshold"] == pytest.approx(raising_threshold)
    assert result["achieved_sensitivity"] >= 0.9 - 1e-9
    assert result["target_sensitivity"] == 0.9


def test_fallback_flags_target_not_achieved_instead_of_raising():
    # sklearn's roc_curve always appends the (fpr=1, tpr=1) "classify
    # everyone positive" endpoint, so max(tpr) == 1.0 always -- any
    # target_sensitivity <= 1.0 (the only values this function
    # accepts) is therefore always technically reachable via real ROC
    # curve data, and the not-achieved branch cannot be exercised with
    # real scores. It is still real, reachable code (e.g. if this
    # function is ever pointed at a curve without that guaranteed
    # endpoint), so it is tested here by patching roc_curve to return
    # a curve whose maximum TPR is capped below the target.
    y_true, y_proba = _synthetic_scores(n=1000)
    fake_fpr = np.array([0.0, 0.3, 0.6])
    fake_tpr = np.array([0.0, 0.4, 0.7])  # max achievable TPR = 0.7
    fake_thresholds = np.array([0.9, 0.5, 0.1])
    with patch(
        "brset_dp_pipeline.fairness.thresholds.roc_curve",
        return_value=(fake_fpr, fake_tpr, fake_thresholds),
    ):
        result = select_threshold_for_target_sensitivity_with_fallback(
            y_true, y_proba, 0.9
        )
    assert result["target_achieved"] is False
    assert result["achieved_sensitivity"] == pytest.approx(0.7)
    assert result["threshold"] == pytest.approx(0.1)  # fake_thresholds[argmax(tpr)]
    assert result["target_sensitivity"] == 0.9


def test_fallback_out_of_range_raises():
    y_true, y_proba = _synthetic_scores()
    with pytest.raises(ValueError):
        select_threshold_for_target_sensitivity_with_fallback(y_true, y_proba, 1.5)


def test_fallback_requires_both_classes():
    with pytest.raises(ValueError):
        select_threshold_for_target_sensitivity_with_fallback(
            [1, 1, 1], [0.5, 0.6, 0.7], 0.9
        )
