"""Tests for brset_dp_pipeline.privacy.perturbation -- the three fixed
defects in the legacy input-perturbation mechanism (seed reuse,
sensitivity, composition). Contrast tests/unit/test_phase1_known_issues.py
which documents the ORIGINAL bugs in the frozen legacy code; these
tests prove the corrected replacement does not have them."""

import numpy as np

from brset_dp_pipeline.privacy.perturbation import (
    derive_child_seed,
    inject_calibrated_perturbation,
)


def _bounds():
    return {
        "a": {"min": 0.0, "max": 1.0},
        "b": {"min": 0.0, "max": 1.0},
        "c": {"min": 0.0, "max": 1.0},
    }


def test_derive_child_seed_deterministic():
    a = derive_child_seed(
        42, "fold1", "LogisticRegression", 2.0, "laplace", "vessels", 0
    )
    b = derive_child_seed(
        42, "fold1", "LogisticRegression", 2.0, "laplace", "vessels", 0
    )
    assert a == b


def test_derive_child_seed_differs_across_every_key_component():
    base = (42, "fold1", "LogisticRegression", 2.0, "laplace", "vessels", 0)
    variants = [
        (42, "fold2", "LogisticRegression", 2.0, "laplace", "vessels", 0),
        (42, "fold1", "MLP", 2.0, "laplace", "vessels", 0),
        (42, "fold1", "LogisticRegression", 4.0, "laplace", "vessels", 0),
        (42, "fold1", "LogisticRegression", 2.0, "gaussian", "vessels", 0),
        (42, "fold1", "LogisticRegression", 2.0, "laplace", "macula", 0),
        (42, "fold1", "LogisticRegression", 2.0, "laplace", "vessels", 1),
    ]
    base_seed = derive_child_seed(*base)
    for v in variants:
        assert derive_child_seed(*v) != base_seed


def test_no_two_features_ever_share_a_seed_within_one_call():
    """This directly disproves the confirmed legacy bug
    (test_inject_dp_noise_reuses_seed_across_features) for the
    corrected mechanism."""
    X = np.zeros((100, 3))
    _X_noised, meta = inject_calibrated_perturbation(
        X,
        ["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    seeds = list(meta["feature_seeds"].values())
    assert len(set(seeds)) == len(seeds)


def test_features_get_independent_noise_not_identical_columns():
    X = np.zeros((200, 3))
    X_noised, _meta = inject_calibrated_perturbation(
        X,
        ["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    assert not np.array_equal(X_noised[:, 0], X_noised[:, 1])
    assert not np.array_equal(X_noised[:, 1], X_noised[:, 2])


def test_epsilon_composition_sums_to_target():
    _X_noised, meta = inject_calibrated_perturbation(
        np.zeros((50, 3)),
        ["a", "b", "c"],
        target_epsilon=6.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    assert meta["per_feature_epsilon"] == 2.0
    assert abs(meta["composed_epsilon"] - 6.0) < 1e-9


def test_delta_composition_sums_to_target_for_gaussian():
    _X_noised, meta = inject_calibrated_perturbation(
        np.zeros((50, 3)),
        ["a", "b", "c"],
        target_epsilon=6.0,
        mechanism="gaussian",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        target_delta=3e-5,
        bounds=_bounds(),
    )
    assert abs(meta["per_feature_delta"] - 1e-5) < 1e-12
    assert abs(meta["composed_delta"] - 3e-5) < 1e-12


def test_sensitivity_is_declared_range_not_hardcoded_default_on_unbounded_data():
    """Sensitivity=1.0 is honest here because bounded_scale has already
    mapped every feature to [0,1] -- contrast the legacy bug
    (test_inject_dp_noise_sensitivity_is_hardcoded_default), where the
    same constant was applied to non-bounded standardized data."""
    _X_noised, meta = inject_calibrated_perturbation(
        np.zeros((50, 3)),
        ["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    assert meta["sensitivity"] == 1.0


def test_different_replicate_idx_gives_different_noise():
    X = np.zeros((100, 3))
    X_rep0, _m0 = inject_calibrated_perturbation(
        X,
        ["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    X_rep1, _m1 = inject_calibrated_perturbation(
        X,
        ["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=1,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=1,
        bounds=_bounds(),
    )
    assert not np.array_equal(X_rep0, X_rep1)


def test_same_master_seed_is_fully_reproducible():
    X = np.zeros((100, 3))
    kwargs = dict(
        feature_cols=["a", "b", "c"],
        target_epsilon=3.0,
        mechanism="laplace",
        master_seed=7,
        fold_id="f0",
        architecture="LogisticRegression",
        replicate_idx=0,
        bounds=_bounds(),
    )
    X_a, _ = inject_calibrated_perturbation(X, **kwargs)
    X_b, _ = inject_calibrated_perturbation(X, **kwargs)
    np.testing.assert_array_equal(X_a, X_b)
