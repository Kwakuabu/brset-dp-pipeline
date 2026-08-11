"""Tests for brset_dp_pipeline.statistics.equivalence -- TOST
equivalence testing (Problem H.14), the corrected replacement for
interpreting a non-significant Friedman test as "invariance"."""

import numpy as np
import pytest

from brset_dp_pipeline.statistics.equivalence import tost_equivalence_test


def test_truly_equivalent_data_is_declared_equivalent():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.0, 0.01, 200)  # tiny differences, well within margin
    result = tost_equivalence_test(diffs, margin=0.1)
    assert result["equivalent"] is True
    assert result["p_value"] < 0.05


def test_clearly_different_data_is_not_declared_equivalent():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.5, 0.05, 200)  # large, consistent difference
    result = tost_equivalence_test(diffs, margin=0.1)
    assert result["equivalent"] is False


def test_margin_must_be_positive():
    with pytest.raises(ValueError):
        tost_equivalence_test([0.1, 0.2, 0.1], margin=0.0)
    with pytest.raises(ValueError):
        tost_equivalence_test([0.1, 0.2, 0.1], margin=-0.5)


def test_insufficient_data_returns_none_not_a_crash():
    result = tost_equivalence_test([0.1], margin=0.1)
    assert result["equivalent"] is None


def test_p_value_never_exactly_zero():
    diffs = np.zeros(100)  # perfectly identical -> would compute p=0 without flooring
    result = tost_equivalence_test(diffs, margin=0.5)
    assert result["p_value"] > 0


def test_non_significant_difference_test_is_not_conflated_with_equivalence():
    """A small sample with high variance can fail to show a
    significant DIFFERENCE without being declared equivalent either --
    this is the exact distinction the legacy Friedman-as-invariance
    pattern collapsed. With a tight margin and noisy data, equivalence
    should often NOT be established even though a simple difference
    test might also fail to reject."""
    rng = np.random.default_rng(1)
    diffs = rng.normal(0.0, 0.5, 5)  # high variance, small n
    result = tost_equivalence_test(diffs, margin=0.05)  # tight margin
    assert result["equivalent"] is False
