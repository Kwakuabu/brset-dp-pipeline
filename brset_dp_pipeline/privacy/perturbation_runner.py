"""Track 2 outer-CV harness: calibrated input-perturbation robustness.

Reuses the SAME patient-level Fold objects as every other track
(Problem G). Noise is added to the TRAINING fold's bounded features
only (never the test fold's) -- an ordinary (non-private) sklearn
estimator is then fit on the noised training data and evaluated on the
CLEAN (but still fixed-bound-scaled, for consistency) test data, so
utility is reported honestly against unperturbed ground truth while
only the training release is perturbed. This mirrors the legacy
design's train/test split (src/dp/dp_engine_v2.py inject_dp_noise was
also applied to X_train_s only) but fixes its three defects -- see
brset_dp_pipeline/privacy/perturbation.py's module docstring.

privacy_track is always "track2_perturbation_robustness" in the output
-- never "track1_formal_dp" -- and these results must never be
combined with a Track 1 privacy conclusion (see
docs/methodology/privacy_threat_model.md Sec 11).
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from brset_dp_pipeline.data.feature_provenance import assert_no_leakage
from brset_dp_pipeline.evaluation.folds import Fold
from brset_dp_pipeline.evaluation.patient_overlap import validate_no_patient_overlap
from brset_dp_pipeline.privacy.bounds import bounded_scale
from brset_dp_pipeline.privacy.perturbation import inject_calibrated_perturbation

logger = logging.getLogger(__name__)

PRIVACY_TRACK_LABEL = "track2_perturbation_robustness"


class NoValidFoldsError(RuntimeError):
    pass


def get_track2_models() -> dict:
    """The four architectures named in the task: Logistic Regression,
    Random Forest, SVM, MLP. A fresh instance must be constructed per
    fold/replicate -- callers should call this factory anew, not reuse
    a single fitted instance."""
    return {
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=-1
        ),
        "SVM": lambda: SVC(kernel="rbf", class_weight="balanced", probability=True),
        "MLP": lambda: MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True
        ),
    }


def run_outer_cv_perturbation(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    folds: list[Fold],
    model_factory,
    architecture: str,
    config_id: str,
    target_epsilons: list,
    mechanisms: list,
    n_replicates: int,
    master_seed: int,
    target_delta: float = 1e-5,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    assert_no_leakage(feature_cols)
    if target_col in feature_cols or patient_id_col in feature_cols:
        raise ValueError("target/patient id column must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows: list[dict] = []
    perturbation_records: list[dict] = []
    failures: list[dict] = []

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
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        train_df = indexed.loc[f.train_patient_ids]
        test_df = indexed.loc[f.test_patient_ids]
        y_train = train_df[target_col].values.astype(int)
        y_test = test_df[target_col].values.astype(int)
        if len(np.unique(y_train)) < 2:
            reason = "training fold has a single class; cannot fit a classifier"
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, reason
            )
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": reason}
            )
            continue

        X_train = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        X_test_bounded = bounded_scale(
            X_test, feature_cols
        )  # clean, no noise -- honest utility eval

        for target_epsilon in target_epsilons:
            for mechanism in mechanisms:
                for replicate_idx in range(n_replicates):
                    X_train_noised, meta = inject_calibrated_perturbation(
                        X_train,
                        feature_cols,
                        target_epsilon,
                        mechanism,
                        master_seed,
                        f.fold_id,
                        architecture,
                        replicate_idx,
                        target_delta=target_delta,
                    )
                    try:
                        model = model_factory()
                        model.fit(X_train_noised, y_train)
                        y_pred = model.predict(X_test_bounded)
                        y_proba = (
                            model.predict_proba(X_test_bounded)[:, 1]
                            if hasattr(model, "predict_proba")
                            else np.full(len(y_test), np.nan)
                        )
                    except ValueError as e:
                        reason = f"model fit/predict failed: {e}"
                        logger.warning(
                            "fold=%s eps=%s mech=%s rep=%s config=%s SKIPPED: %s",
                            f.fold_id,
                            target_epsilon,
                            mechanism,
                            replicate_idx,
                            config_id,
                            reason,
                        )
                        failures.append(
                            {
                                "fold_id": f.fold_id,
                                "config_id": config_id,
                                "target_epsilon": target_epsilon,
                                "mechanism": mechanism,
                                "replicate_idx": replicate_idx,
                                "reason": reason,
                            }
                        )
                        continue

                    for pid, yt, yp, ypr in zip(
                        f.test_patient_ids, y_test, y_pred, y_proba
                    ):
                        oof_rows.append(
                            {
                                "config_id": config_id,
                                "fold_id": f.fold_id,
                                "repeat_idx": f.repeat_idx,
                                "split_idx": f.split_idx,
                                "architecture": architecture,
                                "privacy_track": PRIVACY_TRACK_LABEL,
                                "target_epsilon": target_epsilon,
                                "mechanism": mechanism,
                                "replicate_idx": replicate_idx,
                                "patient_group_id": pid,
                                "y_true": int(yt),
                                "y_pred": int(yp),
                                "y_proba": float(ypr),
                            }
                        )
                    perturbation_records.append(
                        {
                            "config_id": config_id,
                            "fold_id": f.fold_id,
                            "architecture": architecture,
                            "mechanism": meta["mechanism"],
                            "target_epsilon": meta["target_epsilon"],
                            "target_delta": meta["target_delta"],
                            "n_features": meta["n_features"],
                            "per_feature_epsilon": meta["per_feature_epsilon"],
                            "per_feature_delta": meta["per_feature_delta"],
                            "composed_epsilon": meta["composed_epsilon"],
                            "composed_delta": meta["composed_delta"],
                            "sensitivity": meta["sensitivity"],
                            "master_seed": meta["master_seed"],
                            "replicate_idx": replicate_idx,
                            "n_train": len(y_train),
                            "n_test": len(y_test),
                        }
                    )

    if not oof_rows:
        raise NoValidFoldsError(
            f"config={config_id}: every fold/epsilon/mechanism/replicate combination "
            f"failed ({len(failures)} failures)."
        )

    return pd.DataFrame(oof_rows), pd.DataFrame(perturbation_records), failures
