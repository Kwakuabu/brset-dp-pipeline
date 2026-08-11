"""Tests for train-only preprocessing (Problem D/G)."""

import numpy as np

from brset_dp_pipeline.evaluation.preprocessing import fit_transform_train_test


def test_scaler_statistics_come_from_train_only():
    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 3))
    X_test = rng.normal(
        loc=50.0, scale=1.0, size=(50, 3)
    )  # very different distribution

    _Xtr_s, _Xte_s, scaler = fit_transform_train_test(X_train, X_test)

    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0), atol=1e-10)
    # if test data had leaked into the fit, the mean would be pulled
    # toward 50 -- assert it manifestly was not
    assert np.all(np.abs(scaler.mean_) < 5)


def test_test_set_is_only_transformed_not_fit():
    rng = np.random.default_rng(1)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 2))
    X_test = rng.normal(loc=0.0, scale=1.0, size=(200, 2))

    _Xtr_s, Xte_s, scaler = fit_transform_train_test(X_train, X_test)
    manual_transform = (X_test - scaler.mean_) / scaler.scale_
    np.testing.assert_allclose(Xte_s, manual_transform, atol=1e-10)


def test_train_transform_matches_standard_scaling():
    rng = np.random.default_rng(2)
    X_train = rng.normal(loc=5.0, scale=2.0, size=(300, 4))
    X_test = X_train[:10]  # arbitrary, unused for this assertion

    Xtr_s, _Xte_s, _scaler = fit_transform_train_test(X_train, X_test)
    np.testing.assert_allclose(Xtr_s.mean(axis=0), 0.0, atol=1e-8)
    np.testing.assert_allclose(Xtr_s.std(axis=0), 1.0, atol=1e-8)
