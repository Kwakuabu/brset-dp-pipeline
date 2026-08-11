"""Tests for brset_dp_pipeline.statistics.multiplicity."""

import numpy as np
from statsmodels.stats.multitest import multipletests

from brset_dp_pipeline.statistics.multiplicity import (
    P_VALUE_FLOOR,
    benjamini_hochberg_correction,
    holm_correction,
    safe_p_value,
)


def test_p_value_never_exactly_zero():
    assert safe_p_value(0.0) == P_VALUE_FLOOR
    assert safe_p_value(1e-500) == P_VALUE_FLOOR


def test_p_value_passthrough_when_above_floor():
    assert safe_p_value(0.03) == 0.03


def test_nan_passes_through_safe_p_value():
    assert safe_p_value(float("nan")) != safe_p_value(float("nan"))  # NaN != NaN


def test_holm_correction_matches_statsmodels_reference():
    p_values = [0.01, 0.02, 0.03, 0.04, 0.005]
    ours = holm_correction(p_values)
    _reject, reference, _a, _b = multipletests(p_values, method="holm")
    np.testing.assert_allclose(ours, reference, atol=1e-10)


def test_benjamini_hochberg_matches_statsmodels_reference():
    p_values = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    ours = benjamini_hochberg_correction(p_values)
    _reject, reference, _a, _b = multipletests(p_values, method="fdr_bh")
    np.testing.assert_allclose(ours, reference, atol=1e-10)


def test_holm_correction_never_exceeds_one():
    p_values = [0.9, 0.8, 0.99, 0.5]
    adjusted = holm_correction(p_values)
    assert all(a <= 1.0 for a in adjusted)


def test_holm_correction_output_never_zero():
    p_values = [0.0, 1e-400, 0.5]
    adjusted = holm_correction(p_values)
    assert all(a >= P_VALUE_FLOOR for a in adjusted)


def test_correction_preserves_input_order():
    p_values = [0.5, 0.001, 0.3]
    adjusted = holm_correction(p_values)
    assert len(adjusted) == 3
    # the smallest input p-value should still map to the smallest (or
    # tied-smallest) adjusted p-value
    assert adjusted[1] <= adjusted[0]
    assert adjusted[1] <= adjusted[2]
