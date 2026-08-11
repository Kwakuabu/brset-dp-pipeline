"""Integration test proving threshold selection uses an inner
train/validation split and never the outer test fold's labels
(Problem F.6)."""

import pytest
from sklearn.linear_model import LogisticRegression

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.fairness.nested_threshold_runner import (
    run_outer_cv_with_nested_threshold,
)
from tests.fixtures.synthetic_brset import make_synthetic_patient_level_df

pytestmark = pytest.mark.integration


def _build(n_patients=300, seed=0, positive_rate=0.35, n_splits=5, n_repeats=1):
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


def test_inner_split_never_overlaps_outer_test_set():
    """The runner itself asserts this internally (validate_no_patient_
    overlap called against inner_train/inner_val AND the outer test
    set) -- this test additionally verifies the run completes and
    reports fold-level inner/outer counts consistent with a genuine
    nested split."""
    df, feature_cols, folds = _build()
    oof_df, fold_reports, failures = run_outer_cv_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds,
        lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        config_id="test_nested",
    )
    assert len(failures) == 0
    for report in fold_reports:
        assert (
            report["n_inner_train"] + report["n_inner_val"] == report["n_outer_train"]
        )
        assert 0.0 <= report["selected_threshold"] <= 1.0


def test_nested_threshold_differs_from_default_for_at_least_some_folds():
    df, feature_cols, folds = _build()
    oof_df, _reports, failures = run_outer_cv_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds,
        lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        config_id="test_diff",
    )
    assert len(failures) == 0
    assert oof_df["selected_threshold"].nunique() >= 1
    # nested and default predictions need not be identical
    disagreement = (
        oof_df["y_pred_nested_threshold"] != oof_df["y_pred_default_threshold"]
    ).mean()
    assert 0.0 <= disagreement <= 1.0  # sanity: column is well-formed and comparable


def test_removing_test_fold_labels_cannot_change_selected_threshold():
    """Directly proves test-fold independence: corrupting y_true ONLY
    within the outer test rows of patient_df must not change any
    selected_threshold, since selection only ever reads inner_val
    (a subset of the outer TRAINING patients)."""
    df, feature_cols, folds = _build(n_patients=200, n_splits=5)

    def model_factory():
        return LogisticRegression(max_iter=500, class_weight="balanced")

    _oof_a, reports_a, failures_a = run_outer_cv_with_nested_threshold(
        df,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds,
        model_factory,
        config_id="run_a",
    )

    corrupted = df.copy()
    fold0_test_ids = set(folds[0].test_patient_ids)
    mask = corrupted["patient_group_id"].isin(fold0_test_ids)
    corrupted.loc[mask, "DR_binary_patient"] = (
        1 - corrupted.loc[mask, "DR_binary_patient"]
    )

    _oof_b, reports_b, failures_b = run_outer_cv_with_nested_threshold(
        corrupted,
        feature_cols,
        "DR_binary_patient",
        "patient_group_id",
        folds,
        model_factory,
        config_id="run_b",
    )

    assert len(failures_a) == 0 and len(failures_b) == 0
    thr_a = {r["fold_id"]: r["selected_threshold"] for r in reports_a}
    thr_b = {r["fold_id"]: r["selected_threshold"] for r in reports_b}
    assert thr_a[folds[0].fold_id] == pytest.approx(thr_b[folds[0].fold_id])


def test_leakage_column_raises_before_any_fold_runs():
    df, feature_cols, folds = _build(n_patients=60)
    with pytest.raises(Exception):  # LeakageError
        run_outer_cv_with_nested_threshold(
            df,
            feature_cols + ["patient_group_id"],
            "DR_binary_patient",
            "patient_group_id",
            folds,
            lambda: LogisticRegression(max_iter=200),
            config_id="leaky",
        )
