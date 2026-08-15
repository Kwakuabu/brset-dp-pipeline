"""Integration tests for the threshold-calibrated non-private Track 1
comparator harness -- the direct non-private mirror of
test_dpsgd_nested_threshold.py, closing the threshold-policy
comparability gap an independent audit identified (only DP models had
ever been nested-threshold-calibrated). Synthetic data only."""

import pytest

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.privacy.dpsgd_runner import NoValidFoldsError
from brset_dp_pipeline.privacy.models_torch import build_logistic_model
from brset_dp_pipeline.privacy.nonprivate_nested_threshold import (
    THRESHOLD_POLICY_SENSITIVITY_TARGET,
    THRESHOLD_POLICY_YOUDEN,
    run_outer_cv_nonprivate_with_nested_threshold,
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


def test_inner_split_never_overlaps_outer_test_and_thresholds_are_valid():
    df, feature_cols, folds = _build()
    oof_df, fold_reports, failures = run_outer_cv_nonprivate_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_nested_nonprivate",
        epochs=3,
        batch_size=16,
        model_seed=1,
    )
    assert len(failures) == 0
    for report in fold_reports:
        assert (
            report["n_inner_train"] + report["n_inner_val"] == report["n_outer_train"]
        )
        assert 0.0 <= report["selected_threshold"] <= 1.0
        assert report["threshold_policy"] == THRESHOLD_POLICY_YOUDEN


def test_removing_test_fold_labels_cannot_change_selected_threshold():
    """Test-fold independence, mirroring the DP nested runner's proof:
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
        epochs=3,
        batch_size=16,
        model_seed=7,
    )

    _oof_a, reports_a, failures_a = run_outer_cv_nonprivate_with_nested_threshold(
        df, config_id="run_a", **kwargs
    )

    corrupted = df.copy()
    fold0_test_ids = set(folds[0].test_patient_ids)
    mask = corrupted["patient_group_id"].isin(fold0_test_ids)
    corrupted.loc[mask, "DR_binary_patient"] = (
        1 - corrupted.loc[mask, "DR_binary_patient"]
    )

    _oof_b, reports_b, failures_b = run_outer_cv_nonprivate_with_nested_threshold(
        corrupted, config_id="run_b", **kwargs
    )

    assert len(failures_a) == 0 and len(failures_b) == 0
    thr_a = {r["fold_id"]: r["selected_threshold"] for r in reports_a}
    thr_b = {r["fold_id"]: r["selected_threshold"] for r in reports_b}
    assert thr_a[folds[0].fold_id] == pytest.approx(thr_b[folds[0].fold_id])


def test_nested_and_default_threshold_predictions_both_present():
    df, feature_cols, folds = _build()
    oof_df, _reports, failures = run_outer_cv_nonprivate_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_both_preds",
        epochs=3,
        batch_size=16,
        model_seed=1,
    )
    assert len(failures) == 0
    assert {"y_pred_default_threshold", "y_pred_nested_threshold"} <= set(
        oof_df.columns
    )
    assert set(oof_df["y_pred_default_threshold"].unique()) <= {0, 1}
    assert set(oof_df["y_pred_nested_threshold"].unique()) <= {0, 1}


def test_required_schema_columns_present():
    """Acceptance criterion: every fairness/threshold output must
    include a threshold_policy column, and the non-private artifact
    must carry the full schema Part A of the correction requires."""
    df, feature_cols, folds = _build()
    oof_df, _reports, failures = run_outer_cv_nonprivate_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds[:1],
        build_logistic_model,
        "logistic",
        config_id="test_schema",
        epochs=3,
        batch_size=16,
        model_seed=1,
    )
    assert len(failures) == 0
    required = {
        "config_id",
        "fold_id",
        "repeat_idx",
        "split_idx",
        "architecture",
        "privacy_track",
        "patient_group_id",
        "y_true",
        "y_proba",
        "y_pred_default_threshold",
        "y_pred_nested_threshold",
        "selected_threshold",
        "threshold_policy",
        "inner_split_seed",
        "model_seed",
    }
    assert required <= set(oof_df.columns)
    assert (oof_df["privacy_track"] == "none_nonprivate_comparator").all()


def test_sensitivity_target_policy_selected_without_outer_test_labels():
    """The sensitivity-target policy must select its threshold from
    inner-val only, exactly like Youden -- proven the same way: outer
    -test label corruption must not change the selected threshold."""
    df, feature_cols, folds = _build(n_patients=200, n_splits=3, positive_rate=0.3)
    kwargs = dict(
        feature_cols=feature_cols,
        target_col="DR_binary_patient",
        patient_id_col="patient_group_id",
        folds=folds[:1],
        model_builder=build_logistic_model,
        architecture="logistic",
        epochs=3,
        batch_size=16,
        model_seed=3,
        threshold_policy=THRESHOLD_POLICY_SENSITIVITY_TARGET,
        target_sensitivity=0.8,
    )

    oof_a, reports_a, failures_a = run_outer_cv_nonprivate_with_nested_threshold(
        df, config_id="sens_a", **kwargs
    )

    corrupted = df.copy()
    fold0_test_ids = set(folds[0].test_patient_ids)
    mask = corrupted["patient_group_id"].isin(fold0_test_ids)
    corrupted.loc[mask, "DR_binary_patient"] = (
        1 - corrupted.loc[mask, "DR_binary_patient"]
    )
    oof_b, reports_b, failures_b = run_outer_cv_nonprivate_with_nested_threshold(
        corrupted, config_id="sens_b", **kwargs
    )

    assert len(failures_a) == 0 and len(failures_b) == 0
    thr_a = {r["fold_id"]: r["selected_threshold"] for r in reports_a}
    thr_b = {r["fold_id"]: r["selected_threshold"] for r in reports_b}
    assert thr_a[folds[0].fold_id] == pytest.approx(thr_b[folds[0].fold_id])
    assert (oof_a["threshold_policy"] == THRESHOLD_POLICY_SENSITIVITY_TARGET).all()
    for report in reports_a:
        assert report["target_sensitivity"] == 0.8
        assert report["target_achieved"] in (True, False)


def test_sensitivity_target_requires_target_value():
    df, feature_cols, folds = _build()
    with pytest.raises(ValueError):
        run_outer_cv_nonprivate_with_nested_threshold(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds[:1],
            build_logistic_model,
            "logistic",
            config_id="missing_target",
            epochs=3,
            batch_size=16,
            model_seed=1,
            threshold_policy=THRESHOLD_POLICY_SENSITIVITY_TARGET,
        )


def test_leakage_column_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=60)
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv_nonprivate_with_nested_threshold(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="leaky",
            epochs=2,
            batch_size=16,
            model_seed=1,
        )


def test_no_valid_folds_raises_for_degenerate_data():
    df, feature_cols, folds = _build(n_patients=60)
    df = df.copy()
    df["DR_binary_patient"] = 0
    with pytest.raises(NoValidFoldsError):
        run_outer_cv_nonprivate_with_nested_threshold(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            build_logistic_model,
            "logistic",
            config_id="degenerate",
            epochs=2,
            batch_size=16,
            model_seed=1,
        )
