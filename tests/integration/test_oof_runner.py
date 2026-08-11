"""Integration test for the shared outer-CV harness
(brset_dp_pipeline.evaluation.oof_runner). Synthetic data only.

This is the test that proves the Problem A fix at the mechanics level:
one shared model produces predictions for every subgroup in a test
fold, as opposed to the legacy per-subgroup-trained-model design
documented in docs/audit/current_methodology_audit.md Sec 3.1.
"""

import pytest
from sklearn.linear_model import LogisticRegression

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.evaluation.oof_runner import NoValidFoldsError, run_outer_cv
from brset_dp_pipeline.evaluation.run_io import load_run_artifacts, save_run_artifacts
from brset_dp_pipeline.evaluation.provenance import capture_environment
from brset_dp_pipeline.config.run_config import RunConfig, compute_run_id
from tests.fixtures.synthetic_brset import make_synthetic_patient_level_df

pytestmark = pytest.mark.integration


def _build(n_patients=300, seed=0, positive_rate=0.3):
    df = make_synthetic_patient_level_df(
        n_patients=n_patients, seed=seed, positive_rate=positive_rate
    )
    feature_cols = get_primary_feature_columns()
    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=5,
        n_repeats=2,
        random_seed=42,
    )
    return df, feature_cols, folds


def test_one_model_per_fold_covers_every_subgroup():
    """ONE model is fit per fold on ALL training patients (no
    per-subgroup branching in oof_runner.py); predictions exist for
    every patient in every fold's test set, spanning both sexes and
    both diabetes strata -- i.e. one shared model's predictions can be
    sliced by any demographic attribute downstream, which is exactly
    the shared-model fairness precondition the legacy design violated."""
    df, feature_cols, folds = _build()
    oof_df, fold_reports, failures = run_outer_cv(
        patient_df=df,
        feature_cols=feature_cols,
        target_col="DR_binary_patient",
        patient_id_col="patient_group_id",
        model_factory=lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        folds=folds,
        config_id="test_config_lr",
    )

    assert len(failures) == 0
    demo = df.set_index("patient_group_id")[["patient_sex_binary", "diabetes_int"]]
    predicted_ids = set(oof_df["patient_group_id"])
    joined = demo.loc[list(predicted_ids)]
    assert joined["patient_sex_binary"].nunique() == 2
    assert joined["diabetes_int"].nunique() == 2

    # every patient predicted exactly once per repeat
    for repeat_idx in oof_df["repeat_idx"].unique():
        repeat_preds = oof_df[oof_df["repeat_idx"] == repeat_idx]
        assert repeat_preds["patient_group_id"].nunique() == len(repeat_preds)
        assert set(repeat_preds["patient_group_id"]) == set(df["patient_group_id"])


def test_same_folds_reused_across_two_architectures_give_same_test_sets():
    df, feature_cols, folds = _build()

    oof_lr, _, _ = run_outer_cv(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        folds,
        config_id="config_lr",
    )
    from sklearn.tree import DecisionTreeClassifier

    oof_dt, _, _ = run_outer_cv(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
        folds,
        config_id="config_dt",
    )

    lr_test_sets = oof_lr.groupby("fold_id")["patient_group_id"].apply(
        lambda s: frozenset(s)
    )
    dt_test_sets = oof_dt.groupby("fold_id")["patient_group_id"].apply(
        lambda s: frozenset(s)
    )
    assert lr_test_sets.equals(dt_test_sets)


def test_leakage_column_in_feature_cols_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=50)
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            lambda: LogisticRegression(max_iter=200),
            folds,
            config_id="leaky_config",
        )


def test_no_valid_folds_raises_not_silently_returns_empty():
    df, feature_cols, _ = _build(
        n_patients=50, positive_rate=0.0
    )  # single class overall
    df["DR_binary_patient"] = 0
    # build folds against a df with at least one positive to allow fold
    # generation, then re-evaluate against the all-negative df so every
    # fold's train split is single-class and gets skipped
    df_for_folds = df.copy()
    df_for_folds.loc[df_for_folds.index[:5], "DR_binary_patient"] = 1
    folds = generate_patient_folds(
        df_for_folds["patient_group_id"],
        df_for_folds["DR_binary_patient"],
        n_splits=5,
        n_repeats=1,
        random_seed=1,
    )
    with pytest.raises(NoValidFoldsError):
        run_outer_cv(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            lambda: LogisticRegression(max_iter=200),
            folds,
            config_id="degenerate_config",
        )


def test_end_to_end_run_artifact_round_trip(tmp_path):
    df, feature_cols, folds = _build(n_patients=150)
    config = RunConfig(
        privacy_track="none",
        feature_set="combined_leakage_free",
        model_architecture="LogisticRegression",
        n_splits=5,
        n_repeats=2,
        random_seed=42,
    )
    provenance = capture_environment()
    run_id = compute_run_id(config, provenance["git_commit"])

    oof_df, fold_reports, failures = run_outer_cv(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        folds,
        config_id=run_id,
    )

    run_dir = tmp_path / "runs" / run_id
    save_run_artifacts(
        run_dir, run_id, config, provenance, folds, oof_df, fold_reports, failures
    )

    reloaded = load_run_artifacts(run_dir)
    assert reloaded["run_config"]["run_id"] == run_id
    assert len(reloaded["oof_predictions"]) == len(oof_df)
    assert reloaded["provenance"]["package_versions"]["numpy"]
    assert len(reloaded["fold_reports"]) == len(fold_reports)
