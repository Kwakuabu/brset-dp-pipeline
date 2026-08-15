"""Threshold-calibrated Track 1 (DP-SGD) evaluation, extending the
same inner-train/inner-validation-split discipline
`brset_dp_pipeline/fairness/nested_threshold_runner.py` uses for
sklearn models to the Opacus DP-SGD models in
`brset_dp_pipeline/privacy/dpsgd_runner.py`.

Motivation (a real finding from the Phase 8 real-data run, not a
hypothetical): at the DEFAULT 0.5 threshold, Track 1's DP-SGD models
show sensitivity approximately 0 across nearly every tested epsilon,
despite ROC-AUC remaining ~0.85-0.90 -- the model retains
discrimination but the default threshold makes it non-functional as a
screening classifier under this dataset's ~7.5% DR prevalence. This
module answers "what does utility look like under DP-SGD once the
threshold is properly calibrated on held-out data instead of left at
0.5" -- see `docs/methodology/privacy_threat_model.md` and
`manuscript/v2/sections/10_limitations.md` for the full context this
was written to close out.

Design: for each outer fold, (1) split the outer-training patients
into inner-train/inner-validation; (2) train a DP-SGD model on
inner-train ONLY (never released, used solely to score inner-val);
(3) select a Youden threshold from those inner-val scores; (4) train
the FINAL (would-be-released) DP-SGD model on the FULL outer-training
set, exactly as `run_outer_cv_dp` already does; (5) apply the
inner-val-selected threshold to the final model's outer-test
predictions. The outer test fold's labels are never used for
threshold selection.

PRIVACY-ACCOUNTING CAVEAT, stated explicitly rather than glossed over:
the threshold itself is a data-dependent statistic derived from a
DP-trained inner model's scores on inner-val. If this threshold were
released alongside the final model, its own privacy cost is not
accounted for here -- this extends the same "model/configuration
selection is not accounted for" limitation already documented in
`docs/methodology/privacy_threat_model.md` Sec 8, and is not a new,
separate gap.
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
from brset_dp_pipeline.fairness.thresholds import (
    apply_threshold,
    select_threshold_for_target_sensitivity_with_fallback,
    select_threshold_youden,
)
from brset_dp_pipeline.privacy.bounds import bounded_scale, bounded_scale_train_test
from brset_dp_pipeline.privacy.dpsgd_runner import NoValidFoldsError, train_one_fold_dp

logger = logging.getLogger(__name__)

THRESHOLD_POLICY_YOUDEN = "nested_youden"
THRESHOLD_POLICY_SENSITIVITY_TARGET = "nested_sensitivity_target"


def run_outer_cv_dp_with_nested_threshold(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    folds: list[Fold],
    model_builder,
    architecture: str,
    config_id: str,
    target_epsilon: float,
    epochs: int,
    batch_size: int,
    max_grad_norm: float,
    noise_seed: int,
    threshold_policy: str = THRESHOLD_POLICY_YOUDEN,
    target_sensitivity: float | None = None,
    inner_val_fraction: float = 0.2,
    inner_split_seed: int = 0,
) -> tuple[pd.DataFrame, list[dict], list]:
    if (
        threshold_policy == THRESHOLD_POLICY_SENSITIVITY_TARGET
        and target_sensitivity is None
    ):
        raise ValueError(
            "target_sensitivity is required when "
            "threshold_policy == THRESHOLD_POLICY_SENSITIVITY_TARGET"
        )
    assert_no_leakage(feature_cols)
    if target_col in feature_cols or patient_id_col in feature_cols:
        raise ValueError("target/patient id column must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows: list[dict] = []
    fold_reports: list[dict] = []
    failures: list[dict] = []

    for f in folds:
        validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)
        missing_train = set(f.train_patient_ids) - set(indexed.index)
        missing_test = set(f.test_patient_ids) - set(indexed.index)
        if missing_train or missing_test:
            failures.append(
                {
                    "fold_id": f.fold_id,
                    "config_id": config_id,
                    "reason": "missing patient ids in patient_df",
                }
            )
            continue

        train_df = indexed.loc[f.train_patient_ids]
        test_df = indexed.loc[f.test_patient_ids]
        y_train_full = train_df[target_col].values.astype(int)
        y_test = test_df[target_col].values.astype(int)
        if len(np.unique(y_train_full)) < 2:
            failures.append(
                {
                    "fold_id": f.fold_id,
                    "config_id": config_id,
                    "reason": "outer training fold has a single class",
                }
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
        validate_no_patient_overlap(inner_train_ids, f.test_patient_ids)
        validate_no_patient_overlap(inner_val_ids, f.test_patient_ids)

        inner_train_df = indexed.loc[inner_train_ids]
        inner_val_df = indexed.loc[inner_val_ids]
        y_inner_train = inner_train_df[target_col].values.astype(int)
        y_inner_val = inner_val_df[target_col].values.astype(int)
        if len(np.unique(y_inner_train)) < 2 or len(np.unique(y_inner_val)) < 2:
            failures.append(
                {
                    "fold_id": f.fold_id,
                    "config_id": config_id,
                    "reason": "inner train/val split produced a single-class subset",
                }
            )
            continue

        X_inner_train = inner_train_df[feature_cols].values
        X_inner_val = inner_val_df[feature_cols].values
        X_it_b, X_iv_b = bounded_scale_train_test(
            X_inner_train, X_inner_val, feature_cols
        )

        try:
            _pred, inner_val_proba, _rec = train_one_fold_dp(
                X_it_b,
                y_inner_train,
                X_iv_b,
                y_inner_val,
                model_builder,
                architecture,
                f"{config_id}_inner",
                f.fold_id,
                target_epsilon,
                epochs,
                batch_size,
                max_grad_norm,
                noise_seed,
            )
            target_achieved = None
            achieved_sensitivity = None
            if threshold_policy == THRESHOLD_POLICY_YOUDEN:
                threshold = select_threshold_youden(y_inner_val, inner_val_proba)
            else:
                assert target_sensitivity is not None  # validated above
                result = select_threshold_for_target_sensitivity_with_fallback(
                    y_inner_val, inner_val_proba, target_sensitivity
                )
                threshold = result["threshold"]
                target_achieved = result["target_achieved"]
                achieved_sensitivity = result["achieved_sensitivity"]
        except (ValueError, RuntimeError) as e:
            failures.append(
                {
                    "fold_id": f.fold_id,
                    "config_id": config_id,
                    "reason": f"inner threshold selection failed: {e}",
                }
            )
            continue

        X_train_full = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        X_train_full_b = bounded_scale(X_train_full, feature_cols)
        X_test_b = bounded_scale(X_test, feature_cols)

        try:
            y_pred_default, y_test_proba, record = train_one_fold_dp(
                X_train_full_b,
                y_train_full,
                X_test_b,
                y_test,
                model_builder,
                architecture,
                config_id,
                f.fold_id,
                target_epsilon,
                epochs,
                batch_size,
                max_grad_norm,
                noise_seed,
            )
        except (ValueError, RuntimeError) as e:
            failures.append(
                {
                    "fold_id": f.fold_id,
                    "config_id": config_id,
                    "reason": f"final model training failed: {e}",
                }
            )
            continue

        y_pred_nested = apply_threshold(y_test_proba, threshold)

        for pid, yt, ypr, yp_nested, yp_default in zip(
            f.test_patient_ids, y_test, y_test_proba, y_pred_nested, y_pred_default
        ):
            oof_rows.append(
                {
                    "config_id": config_id,
                    "fold_id": f.fold_id,
                    "repeat_idx": f.repeat_idx,
                    "split_idx": f.split_idx,
                    "architecture": architecture,
                    "privacy_track": "track1_formal_dp",
                    "target_epsilon": target_epsilon,
                    "noise_seed": noise_seed,
                    "patient_group_id": pid,
                    "y_true": int(yt),
                    "y_proba": float(ypr),
                    "y_pred_default_threshold": int(yp_default),
                    "y_pred_nested_threshold": int(yp_nested),
                    "selected_threshold": float(threshold),
                    "threshold_policy": threshold_policy,
                    "inner_split_seed": inner_split_seed,
                    "model_seed": noise_seed,
                }
            )
        fold_reports.append(
            {
                "fold_id": f.fold_id,
                "config_id": config_id,
                "status": "ok",
                "threshold_policy": threshold_policy,
                "selected_threshold": float(threshold),
                "target_sensitivity": target_sensitivity,
                "target_achieved": target_achieved,
                "achieved_sensitivity": achieved_sensitivity,
                "achieved_epsilon": record.achieved_epsilon,
                "delta": record.delta,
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
