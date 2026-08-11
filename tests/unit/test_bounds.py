"""Tests for brset_dp_pipeline.privacy.bounds (Track 1 fixed-bound
preprocessing)."""
import numpy as np
import pytest

from brset_dp_pipeline.privacy.bounds import (BoundsError, bounded_scale,
                                               bounded_scale_train_test,
                                               load_feature_bounds)
from brset_dp_pipeline.data.feature_provenance import \
    get_primary_feature_columns


def test_bounds_registered_for_every_primary_feature():
    bounds = load_feature_bounds()
    missing = [c for c in get_primary_feature_columns() if c not in bounds]
    assert missing == [], f"missing declared bounds for: {missing}"


def test_bounded_scale_maps_declared_range_to_unit_interval():
    bounds = {"x": {"min": 0.0, "max": 2.0}}
    X = np.array([[0.0], [1.0], [2.0]])
    scaled = bounded_scale(X, ["x"], bounds)
    np.testing.assert_allclose(scaled[:, 0], [0.0, 0.5, 1.0])


def test_bounded_scale_clips_out_of_range_values():
    bounds = {"x": {"min": 0.0, "max": 2.0}}
    X = np.array([[-5.0], [10.0]])
    scaled = bounded_scale(X, ["x"], bounds)
    np.testing.assert_allclose(scaled[:, 0], [0.0, 1.0])


def test_bounded_scale_raises_for_undeclared_feature():
    with pytest.raises(BoundsError):
        bounded_scale(np.zeros((5, 1)), ["not_a_declared_feature"], {})


def test_bounded_scale_does_not_depend_on_data_distribution():
    """Unlike StandardScaler, the same raw value must scale to the same
    output regardless of what else is in the batch -- proof that no
    fitting occurs."""
    bounds = {"x": {"min": 0.0, "max": 10.0}}
    X_a = np.array([[5.0], [5.0], [5.0]])
    X_b = np.array([[5.0], [0.0], [10.0], [5.0]])
    scaled_a = bounded_scale(X_a, ["x"], bounds)
    scaled_b = bounded_scale(X_b, ["x"], bounds)
    assert scaled_a[0, 0] == scaled_b[0, 0] == scaled_b[3, 0]


def test_bounded_scale_train_test_uses_identical_bounds_for_both():
    bounds = {"x": {"min": 0.0, "max": 10.0}}
    X_train = np.array([[2.0], [8.0]])
    X_test = np.array([[2.0]])
    X_train_s, X_test_s = bounded_scale_train_test(X_train, X_test, ["x"], bounds)
    assert X_train_s[0, 0] == X_test_s[0, 0]  # same raw value -> same scaled value


def test_invalid_bound_raises():
    with pytest.raises(BoundsError):
        bounded_scale(np.zeros((3, 1)), ["x"], {"x": {"min": 5.0, "max": 1.0}})
