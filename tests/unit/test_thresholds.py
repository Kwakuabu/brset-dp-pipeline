"""Tests for brset_dp_pipeline.fairness.thresholds."""

import numpy as np
import pytest

from brset_dp_pipeline.fairness.thresholds import (
    apply_threshold,
    select_threshold_for_target_sensitivity,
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
