"""Threshold selection with a genuine inner train/validation split
inside each outer training fold -- not just a documented policy.
Problem F.6: "Never select a threshold using the test fold." Problem
G.3: "If tuning is required, use inner cross-validation within the
outer training fold."

Composes existing Phase 3 pieces (evaluation/preprocessing.py's
train-only fit contract, the same Fold objects as every other track)
rather than modifying oof_runner.py in place -- this is an additional,
optional capability layered on top, not a replacement for the
default-threshold (0.5) shared-model predictions oof_runner already
produces.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from brset_dp_pipeline.data.feature_provenance import assert_no_leakage
from brset_dp_pipeline.evaluation.folds import Fold
from brset_dp_pipeline.evaluation.patient_overlap import (
    assert_one_row_per_patient,
    validate_no_patient_overlap,
)
from brset_dp_pipeline.evaluation.preprocessing import fit_transform_train_test
from brset_dp_pipeline.fairness.thresholds import (
    DEFAULT_THRESHOLD,
    apply_threshold,
    select_threshold_youden,
)

logger = logging.getLogger(__name__)


class NoValidFoldsError(RuntimeError):
    pass


def run_outer_cv_with_nested_threshold(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    folds: list[Fold],
    model_factory,
    config_id: str,
    inner_val_fraction: float = 0.2,
    inner_split_seed: int = 0,
) -> tuple[pd.DataFrame, list[dict], list]:
    """For each outer fold: splits the outer-training patients into an
    inner-train/inner-validation split, fits on inner-train, selects a
    Youden threshold on inner-validation predictions, THEN refits on
    the FULL outer-training set and predicts on the outer-test set
    using the inner-validation-selected threshold. The outer-test
    fold's labels are never seen by select_threshold_youden."""
    assert_no_leakage(feature_cols)
    if target_col in feature_cols or patient_id_col in feature_cols:
        raise ValueError("target/patient id column must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows, fold_reports, failures = [], [], []

    for f in folds:
        validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)
        missing_train = set(f.train_patient_ids) - set(indexed.index)
        missing_test = set(f.test_patient_ids) - set(indexed.index)
        if missing_train or missing_test:
            reason = "missing patient ids in patient_df"
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        train_df = indexed.loc[f.train_patient_ids]
        test_df = indexed.loc[f.test_patient_ids]
        y_train_full = train_df[target_col].values.astype(int)
        y_test = test_df[target_col].values.astype(int)

        if len(np.unique(y_train_full)) < 2:
            reason = "outer training fold has a single class"
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        inner_train_ids, inner_val_ids = train_test_split(
            f.train_patient_ids,
            test_size=inner_val_fraction,
            stratify=y_train_full,
            random_state=inner_split_seed,
        )
        assert_one_row_per_patient(inner_train_ids + inner_val_ids)
        validate_no_patient_overlap(inner_train_ids, inner_val_ids)
        # sanity: inner split must not touch the outer test set at all
        validate_no_patient_overlap(inner_train_ids, f.test_patient_ids)
        validate_no_patient_overlap(inner_val_ids, f.test_patient_ids)

        inner_train_df = indexed.loc[inner_train_ids]
        inner_val_df = indexed.loc[inner_val_ids]
        y_inner_train = inner_train_df[target_col].values.astype(int)
        y_inner_val = inner_val_df[target_col].values.astype(int)

        if len(np.unique(y_inner_train)) < 2 or len(np.unique(y_inner_val)) < 2:
            reason = "inner train/val split produced a single-class subset"
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        X_inner_train = inner_train_df[feature_cols].values
        X_inner_val = inner_val_df[feature_cols].values
        X_it_s, X_iv_s, _ = fit_transform_train_test(X_inner_train, X_inner_val)

        try:
            inner_model = model_factory()
            inner_model.fit(X_it_s, y_inner_train)
            inner_val_proba = inner_model.predict_proba(X_iv_s)[:, 1]
            threshold = select_threshold_youden(y_inner_val, inner_val_proba)
        except ValueError as e:
            reason = f"inner threshold selection failed: {e}"
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        X_train_full = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        X_train_full_s, X_test_s, _ = fit_transform_train_test(X_train_full, X_test)

        final_model = model_factory()
        final_model.fit(X_train_full_s, y_train_full)
        y_test_proba = final_model.predict_proba(X_test_s)[:, 1]
        y_test_pred_nested = apply_threshold(y_test_proba, threshold)
        y_test_pred_default = apply_threshold(y_test_proba, DEFAULT_THRESHOLD)

        for pid, yt, ypr, yp_nested, yp_default in zip(
            f.test_patient_ids,
            y_test,
            y_test_proba,
            y_test_pred_nested,
            y_test_pred_default,
        ):
            oof_rows.append(
                {
                    "config_id": config_id,
                    "fold_id": f.fold_id,
                    "repeat_idx": f.repeat_idx,
                    "split_idx": f.split_idx,
                    "patient_group_id": pid,
                    "y_true": int(yt),
                    "y_proba": float(ypr),
                    "y_pred_default_threshold": int(yp_default),
                    "y_pred_nested_threshold": int(yp_nested),
                    "selected_threshold": float(threshold),
                }
            )
        fold_reports.append(
            {
                "fold_id": f.fold_id,
                "config_id": config_id,
                "status": "ok",
                "selected_threshold": float(threshold),
                "n_inner_train": len(y_inner_train),
                "n_inner_val": len(y_inner_val),
                "n_outer_train": len(y_train_full),
                "n_outer_test": len(y_test),
            }
        )

    if not oof_rows:
        raise NoValidFoldsError(
            f"config={config_id}: every fold failed ({len(failures)} failures)."
        )

    return pd.DataFrame(oof_rows), fold_reports, failures
