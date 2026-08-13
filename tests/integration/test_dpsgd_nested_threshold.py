"""Integration tests for the threshold-calibrated Track 1 (DP-SGD)
harness. Synthetic data only, small epoch counts for test speed."""

import pytest

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.privacy.dpsgd_nested_threshold import (
    run_outer_cv_dp_with_nested_threshold,
)
from brset_dp_pipeline.privacy.dpsgd_runner import NoValidFoldsError
from brset_dp_pipeline.privacy.models_torch import build_logistic_model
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


def test_inner_split_never_overlaps_outer_test_and_thresholds_are_valid():
    df, feature_cols, folds = _build()
    oof_df, fold_reports, failures = run_outer_cv_dp_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_nested_dp",
        target_epsilon=4.0,
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seed=1,
    )
    assert len(failures) == 0
    for report in fold_reports:
        assert (
            report["n_inner_train"] + report["n_inner_val"] == report["n_outer_train"]
        )
        assert 0.0 <= report["selected_threshold"] <= 1.0
        assert report["achieved_epsilon"] > 0


def test_removing_test_fold_labels_cannot_change_selected_threshold():
    """Directly proves test-fold independence for the DP-SGD nested
    runner, mirroring the sklearn nested_threshold_runner proof:
    corrupting y_true ONLY within the outer test rows must not change
    the selected threshold, since selection only reads inner_val (a
    subset of the outer TRAINING patients)."""
    df, feature_cols, folds = _build(n_patients=150, n_splits=3)
    kwargs = dict(
        feature_cols=feature_cols,
        target_col="DR_binary_patient",
        patient_id_col="patient_group_id",
        folds=folds[:1],
        model_builder=build_logistic_model,
        architecture="logistic",
        target_epsilon=4.0,
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seed=7,
    )

    _oof_a, reports_a, failures_a = run_outer_cv_dp_with_nested_threshold(
        df, config_id="run_a", **kwargs
    )

    corrupted = df.copy()
    fold0_test_ids = set(folds[0].test_patient_ids)
    mask = corrupted["patient_group_id"].isin(fold0_test_ids)
    corrupted.loc[mask, "DR_binary_patient"] = (
        1 - corrupted.loc[mask, "DR_binary_patient"]
    )

    _oof_b, reports_b, failures_b = run_outer_cv_dp_with_nested_threshold(
        corrupted, config_id="run_b", **kwargs
    )

    assert len(failures_a) == 0 and len(failures_b) == 0
    thr_a = {r["fold_id"]: r["selected_threshold"] for r in reports_a}
    thr_b = {r["fold_id"]: r["selected_threshold"] for r in reports_b}
    assert thr_a[folds[0].fold_id] == pytest.approx(thr_b[folds[0].fold_id])


def test_nested_and_default_threshold_predictions_both_present():
    df, feature_cols, folds = _build()
    oof_df, _reports, failures = run_outer_cv_dp_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_both_preds",
        target_epsilon=4.0,
        epochs=3,
        batch_size=16,
        max_grad_norm=1.0,
        noise_seed=1,
    )
    assert len(failures) == 0
    assert {"y_pred_default_threshold", "y_pred_nested_threshold"} <= set(
        oof_df.columns
    )
    assert set(oof_df["y_pred_default_threshold"].unique()) <= {0, 1}
    assert set(oof_df["y_pred_nested_threshold"].unique()) <= {0, 1}


def test_leakage_column_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=60)
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv_dp_with_nested_threshold(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="leaky",
            target_epsilon=4.0,
            epochs=2,
            batch_size=16,
            max_grad_norm=1.0,
            noise_seed=1,
        )


def test_no_valid_folds_raises_for_degenerate_data():
    df, feature_cols, folds = _build(n_patients=60)
    df = df.copy()
    df["DR_binary_patient"] = 0
    with pytest.raises(NoValidFoldsError):
        run_outer_cv_dp_with_nested_threshold(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="degenerate",
            target_epsilon=4.0,
            epochs=2,
            batch_size=16,
            max_grad_norm=1.0,
            noise_seed=1,
        )
