"""Integration tests for the Track 2 calibrated input-perturbation
robustness harness. Synthetic data only."""

import numpy as np
import pytest

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.privacy.perturbation_runner import (
    PRIVACY_TRACK_LABEL,
    NoValidFoldsError,
    get_track2_models,
    run_outer_cv_perturbation,
)
from tests.fixtures.synthetic_brset import make_synthetic_patient_level_df

pytestmark = pytest.mark.integration


def _build(n_patients=150, seed=0, positive_rate=0.35, n_splits=3, n_repeats=1):
    df = make_synthetic_patient_level_df(
        n_patients=n_patients, seed=seed, positive_rate=positive_rate
    )
    feature_cols = get_primary_feature_columns()
    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_seed=42,
    )
    return df, feature_cols, folds


def test_output_labeled_track2_never_track1():
    df, feature_cols, folds = _build()
    models = get_track2_models()
    oof_df, records_df, failures = run_outer_cv_perturbation(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        models["LogisticRegression"],
        "LogisticRegression",
        config_id="test_track2",
        target_epsilons=[2.0],
        mechanisms=["laplace"],
        n_replicates=2,
        master_seed=1,
    )
    assert len(failures) == 0
    assert set(oof_df["privacy_track"]) == {PRIVACY_TRACK_LABEL}
    assert PRIVACY_TRACK_LABEL == "track2_perturbation_robustness"


def test_replicates_produce_different_predictions():
    df, feature_cols, folds = _build()
    models = get_track2_models()
    oof_df, _records, failures = run_outer_cv_perturbation(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        models["LogisticRegression"],
        "LogisticRegression",
        config_id="test_replicates",
        target_epsilons=[2.0],
        mechanisms=["laplace"],
        n_replicates=3,
        master_seed=1,
    )
    assert len(failures) == 0
    by_rep = {
        r: g.sort_values("patient_group_id")["y_proba"].values
        for r, g in oof_df.groupby("replicate_idx")
    }
    reps = sorted(by_rep.keys())
    assert not np.allclose(by_rep[reps[0]], by_rep[reps[1]])


def test_same_master_seed_reproducible_across_runs():
    df, feature_cols, folds = _build()
    models = get_track2_models()
    kwargs = dict(
        patient_df=df,
        feature_cols=feature_cols,
        target_col="DR_binary_patient",
        patient_id_col="patient_group_id",
        folds=folds[:1],
        model_factory=models["LogisticRegression"],
        architecture="LogisticRegression",
        target_epsilons=[2.0],
        mechanisms=["laplace"],
        n_replicates=1,
        master_seed=99,
    )
    oof_a, _ra, _fa = run_outer_cv_perturbation(config_id="run_a", **kwargs)
    oof_b, _rb, _fb = run_outer_cv_perturbation(config_id="run_b", **kwargs)
    a = oof_a.sort_values("patient_group_id")["y_proba"].values
    b = oof_b.sort_values("patient_group_id")["y_proba"].values
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_composition_metadata_recorded_per_row():
    df, feature_cols, folds = _build()
    models = get_track2_models()
    _oof, records_df, failures = run_outer_cv_perturbation(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        models["LogisticRegression"],
        "LogisticRegression",
        config_id="test_meta",
        target_epsilons=[4.0],
        mechanisms=["laplace", "gaussian"],
        n_replicates=1,
        master_seed=5,
    )
    assert len(failures) == 0
    for _, row in records_df.iterrows():
        np.testing.assert_allclose(row["composed_epsilon"], 4.0, atol=1e-9)
        assert row["per_feature_epsilon"] == pytest.approx(4.0 / row["n_features"])
        assert row["sensitivity"] == 1.0


def test_gaussian_mechanism_handles_high_per_feature_epsilon_without_error():
    """Regression test for the diffprivlib classic-Gaussian epsilon<=1
    restriction encountered during development -- GaussianAnalytic must
    be used so this does not raise even with few features / large
    target_epsilon."""
    df, feature_cols, folds = _build()
    models = get_track2_models()
    oof_df, _records, failures = run_outer_cv_perturbation(
        df,
        feature_cols[:2],
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        models["LogisticRegression"],
        "LogisticRegression",
        config_id="test_high_eps",
        target_epsilons=[10.0],
        mechanisms=["gaussian"],
        n_replicates=1,
        master_seed=1,
    )
    assert len(failures) == 0
    assert len(oof_df) > 0


def test_all_four_architectures_run():
    df, feature_cols, folds = _build(n_patients=150)
    models = get_track2_models()
    for name, factory in models.items():
        oof_df, _records, failures = run_outer_cv_perturbation(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds[:1],
            factory,
            name,
            config_id=f"test_{name}",
            target_epsilons=[2.0],
            mechanisms=["laplace"],
            n_replicates=1,
            master_seed=1,
        )
        assert len(failures) == 0, f"{name} had failures: {failures}"
        assert len(oof_df) > 0


def test_leakage_column_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=60)
    models = get_track2_models()
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv_perturbation(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            folds,
            models["LogisticRegression"],
            "LogisticRegression",
            config_id="leaky",
            target_epsilons=[2.0],
            mechanisms=["laplace"],
            n_replicates=1,
            master_seed=1,
        )


def test_no_valid_folds_raises_for_degenerate_data():
    df, feature_cols, folds = _build(n_patients=60)
    df = df.copy()
    df["DR_binary_patient"] = 0
    models = get_track2_models()
    with pytest.raises(NoValidFoldsError):
        run_outer_cv_perturbation(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            models["LogisticRegression"],
            "LogisticRegression",
            config_id="degenerate",
            target_epsilons=[2.0],
            mechanisms=["laplace"],
            n_replicates=1,
            master_seed=1,
        )
