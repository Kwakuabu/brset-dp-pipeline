"""Shared model-evaluation harness: fits ONE model per outer fold on
the full patient-level training split, predicts on the full patient-
level test split, and returns out-of-fold predictions with no
demographic attributes attached.

This is the shared engine every experiment track (Phase 4 formal DP,
Phase 5 perturbation robustness, Phase 6 fairness) is built on, so
"same outer folds across architectures/epsilon/mechanisms" (Problem G)
holds by construction: callers pass in an already-generated `folds`
list; this module never regenerates folds itself.

It also mechanically implements the Problem A fix at its root: there is
no per-subgroup branching anywhere in this file. One `model_factory()`
instance is fit per fold on ALL training patients in that fold, and
`predict`/`predict_proba` are called once per fold on ALL test
patients. Demographic attributes are attached to these predictions
downstream (Phase 6), never here -- see
tests/integration/test_oof_runner.py::test_one_model_per_fold_covers_every_subgroup
for the test proving this.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from brset_dp_pipeline.data.feature_provenance import assert_no_leakage
from brset_dp_pipeline.evaluation.folds import Fold
from brset_dp_pipeline.evaluation.patient_overlap import validate_no_patient_overlap
from brset_dp_pipeline.evaluation.preprocessing import fit_transform_train_test

logger = logging.getLogger(__name__)


class NoValidFoldsError(RuntimeError):
    """Raised when every fold in a configuration fails. Problem G:
    abort rather than silently return an empty/misleading summary."""


@dataclass
class FoldFailure:
    fold_id: str
    config_id: str
    reason: str


def run_outer_cv(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    model_factory,
    folds: list[Fold],
    config_id: str,
) -> tuple[pd.DataFrame, list[dict], list[FoldFailure]]:
    """model_factory: zero-arg callable returning a fresh, unfitted
    sklearn-compatible estimator -- called once per fold, never reused
    across folds. Returns (oof_predictions_df, fold_reports, failures).
    """
    assert_no_leakage(feature_cols)  # abort before any fold is touched
    if target_col in feature_cols:
        raise ValueError(f"target column {target_col!r} must not be in feature_cols")
    if patient_id_col in feature_cols:
        raise ValueError(f"{patient_id_col} must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows: list[dict] = []
    fold_reports: list[dict] = []
    failures: list[FoldFailure] = []

    for f in folds:
        validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)

        missing_train = set(f.train_patient_ids) - set(indexed.index)
        missing_test = set(f.test_patient_ids) - set(indexed.index)
        if missing_train or missing_test:
            reason = (
                f"{len(missing_train)} train / {len(missing_test)} test "
                f"patient_ids not found in patient_df"
            )
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, reason
            )
            failures.append(FoldFailure(f.fold_id, config_id, reason))
            continue

        train_df = indexed.loc[f.train_patient_ids]
        test_df = indexed.loc[f.test_patient_ids]
        y_train = train_df[target_col].values
        y_test = test_df[target_col].values

        if len(np.unique(y_train)) < 2:
            reason = "training fold has a single class; cannot fit a classifier"
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, reason
            )
            failures.append(FoldFailure(f.fold_id, config_id, reason))
            continue

        X_train = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        X_train_s, X_test_s, _scaler = fit_transform_train_test(X_train, X_test)

        try:
            model = model_factory()  # ONE model instance for this fold
            model.fit(X_train_s, y_train)  # fit ONCE on ALL training patients
            y_pred = model.predict(X_test_s)  # predict ONCE for ALL test patients
            y_proba = (
                model.predict_proba(X_test_s)[:, 1]
                if hasattr(model, "predict_proba")
                else np.full(len(y_test), np.nan)
            )
        except ValueError as e:
            reason = f"model fit/predict failed: {e}"
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, reason
            )
            failures.append(FoldFailure(f.fold_id, config_id, reason))
            continue

        for pid, yt, yp, ypr in zip(f.test_patient_ids, y_test, y_pred, y_proba):
            oof_rows.append(
                {
                    "config_id": config_id,
                    "fold_id": f.fold_id,
                    "repeat_idx": f.repeat_idx,
                    "split_idx": f.split_idx,
                    "patient_group_id": pid,
                    "y_true": int(yt),
                    "y_pred": int(yp),
                    "y_proba": float(ypr),
                }
            )
        fold_reports.append(
            {
                "fold_id": f.fold_id,
                "config_id": config_id,
                "status": "ok",
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "train_prevalence": float(np.mean(y_train)),
                "test_prevalence": float(np.mean(y_test)),
            }
        )

    if not oof_rows:
        raise NoValidFoldsError(
            f"config={config_id}: every fold failed ({len(failures)} failures) -- "
            f"aborting rather than returning an empty/misleading summary."
        )

    return pd.DataFrame(oof_rows), fold_reports, failures
