"""Integration tests for the Track 1 formal-DP-SGD harness
(brset_dp_pipeline.privacy.dpsgd_runner). Synthetic data only, small
epoch counts for test speed. Validates the Opacus integration itself
(achieved epsilon close to target), not a from-scratch re-derivation of
RDP accounting math -- see docs/methodology/privacy_threat_model.md
Sec 5 for why Track 1 does not re-implement accountant math.
"""

import numpy as np
import pytest

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.privacy.dpsgd_runner import (
    NoValidFoldsError,
    compute_delta,
    run_outer_cv_dp,
    run_outer_cv_nonprivate,
)
from brset_dp_pipeline.privacy.models_torch import build_logistic_model, build_mlp_model
from tests.fixtures.synthetic_brset import make_synthetic_patient_level_df

pytestmark = pytest.mark.integration


def _build(n_patients=120, seed=0, positive_rate=0.35, n_splits=3, n_repeats=1):
    df = make_synthetic_patient_level_df(
        n_patients=n_patients, seed=seed, positive_rate=positive_rate
    )
    feature_cols = get_primary_feature_columns()
    # bounded_scale clips to declared ranges; synthetic normal() features
    # are fine to clip for these tests (behavior under clipping is
    # exercised directly in test_bounds.py)
    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_seed=42,
    )
    return df, feature_cols, folds


def test_compute_delta_satisfies_less_than_one_over_n():
    for n in [10, 100, 1000, 8524]:
        delta = compute_delta(n)
        assert delta < 1.0 / n


def test_compute_delta_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        compute_delta(0)


@pytest.mark.parametrize(
    "architecture,builder",
    [
        ("logistic", build_logistic_model),
        ("mlp", build_mlp_model),
    ],
)
def test_achieved_epsilon_close_to_target_for_both_architectures(architecture, builder):
    df, feature_cols, folds = _build(n_patients=150, n_splits=3, n_repeats=1)
    oof_df, privacy_df, failures = run_outer_cv_dp(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],  # one fold is enough to validate the accountant integration
        builder,
        architecture,
        config_id=f"test_{architecture}",
        target_epsilons=[2.0],
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seeds=[1],
    )
    assert len(failures) == 0
    row = privacy_df.iloc[0]
    assert abs(row["achieved_epsilon"] - 2.0) < 0.5
    assert row["delta"] < 1.0 / row["n_train"]
    assert row["noise_multiplier"] > 0
    assert row["accountant"] == "rdp"
    assert row["n_steps"] > 0


def test_achieved_epsilon_identical_across_noise_seeds_same_config():
    """Achieved epsilon is a property of the mechanism's parameters,
    not of the noise draw -- documented explicitly in
    docs/methodology/privacy_threat_model.md Sec 6."""
    df, feature_cols, folds = _build(n_patients=150, n_splits=3, n_repeats=1)
    _oof, privacy_df, failures = run_outer_cv_dp(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_seeds",
        target_epsilons=[2.0],
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seeds=[11, 22, 33],
    )
    assert len(failures) == 0
    assert privacy_df["achieved_epsilon"].nunique() == 1


def test_different_noise_seeds_give_different_predictions():
    df, feature_cols, folds = _build(n_patients=150, n_splits=3, n_repeats=1)
    oof_df, _privacy_df, failures = run_outer_cv_dp(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_mlp_model,
        "mlp",
        config_id="test_seed_diversity",
        target_epsilons=[4.0],
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seeds=[111, 222],
    )
    assert len(failures) == 0
    by_seed = {
        s: g.sort_values("patient_group_id")["y_proba"].values
        for s, g in oof_df.groupby("noise_seed")
    }
    seeds = list(by_seed.keys())
    assert not np.allclose(by_seed[seeds[0]], by_seed[seeds[1]])


def test_same_seed_is_reproducible():
    df, feature_cols, folds = _build(n_patients=150, n_splits=3, n_repeats=1)
    kwargs = dict(
        patient_df=df,
        feature_cols=feature_cols,
        target_col="DR_binary_patient",
        patient_id_col="patient_group_id",
        folds=folds[:1],
        model_builder=build_logistic_model,
        architecture="logistic",
        target_epsilons=[2.0],
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seeds=[42],
    )
    oof_a, _pa, _fa = run_outer_cv_dp(config_id="run_a", **kwargs)
    oof_b, _pb, _fb = run_outer_cv_dp(config_id="run_b", **kwargs)
    a = oof_a.sort_values("patient_group_id")["y_proba"].values
    b = oof_b.sort_values("patient_group_id")["y_proba"].values
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_leakage_column_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=60, n_splits=3, n_repeats=1)
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv_dp(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="leaky",
            target_epsilons=[2.0],
            epochs=2,
            batch_size=16,
            max_grad_norm=1.0,
            noise_seeds=[1],
        )


def test_nonprivate_comparator_uses_same_folds_and_bounds():
    df, feature_cols, folds = _build(n_patients=120, n_splits=3, n_repeats=1)
    oof_df, failures = run_outer_cv_nonprivate(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="nonprivate_test",
        epochs=3,
        batch_size=16,
        seeds=[1, 2],
    )
    assert len(failures) == 0
    assert set(oof_df["privacy_track"]) == {"none_nonprivate_comparator"}
    assert oof_df["target_epsilon"].isna().all()


def test_no_valid_folds_raises_for_degenerate_all_single_class_data():
    df, feature_cols, folds = _build(n_patients=60, n_splits=3, n_repeats=1)
    df = df.copy()
    df["DR_binary_patient"] = 0  # every fold's training split is now single-class
    with pytest.raises(NoValidFoldsError):
        run_outer_cv_dp(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="degenerate",
            target_epsilons=[2.0],
            epochs=2,
            batch_size=16,
            max_grad_norm=1.0,
            noise_seeds=[1],
        )
