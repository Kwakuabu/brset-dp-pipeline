"""Track 1: primary formal-DP learning experiment (DP-SGD via Opacus).

Reuses the SAME patient-level outer folds as every other track
(Problem G) and FIXED, fold-independent bounded preprocessing
(privacy/bounds.py -- not evaluation/preprocessing.py's StandardScaler,
which is data-dependent in a way Track 1 must avoid per Problem D).

Neighbouring-datasets definition (see
docs/methodology/privacy_threat_model.md Sec 2 for the full statement):
two datasets differ by the presence/absence of exactly one patient's
row (add/remove neighboring relation). Because the primary analytical
table is one row per patient (Phase 2), Opacus's standard per-example
DP-SGD guarantee is a per-PATIENT guarantee here -- this equivalence is
the reason Phase 2 built a patient-level table before this module
existed. No manual RDP/zCDP re-derivation happens anywhere in this
module (contrast the frozen-legacy src/dp/dp_engine_v2.py, Problem I):
achieved epsilon is read directly from Opacus's own RDP accountant.
"""

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from torch.utils.data import DataLoader, TensorDataset

from brset_dp_pipeline.data.feature_provenance import assert_no_leakage
from brset_dp_pipeline.evaluation.folds import Fold
from brset_dp_pipeline.evaluation.patient_overlap import validate_no_patient_overlap
from brset_dp_pipeline.privacy.bounds import bounded_scale_train_test

logger = logging.getLogger(__name__)


class NoValidFoldsError(RuntimeError):
    pass


@dataclass
class PrivacyRunRecord:
    config_id: str
    fold_id: str
    architecture: str
    noise_seed: int
    target_epsilon: float
    achieved_epsilon: float
    delta: float
    noise_multiplier: float
    max_grad_norm: float
    sampling_rate: float
    epochs: int
    n_steps: int
    accountant: str
    n_train: int
    n_test: int


def compute_delta(n_train: int) -> float:
    """Documented delta rule: delta = 1 / (10 * N). Satisfies the
    "delta < 1/N" requirement by construction for any N > 0, and is
    reported (not just assumed) per fold since N varies by fold."""
    if n_train <= 0:
        raise ValueError("n_train must be positive")
    return 1.0 / (10 * n_train)


def _make_loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, seed: int
) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=generator)


def train_one_fold_dp(
    X_train,
    y_train,
    X_test,
    y_test,
    model_builder,
    architecture: str,
    config_id: str,
    fold_id: str,
    target_epsilon: float,
    epochs: int,
    batch_size: int,
    max_grad_norm: float,
    noise_seed: int,
) -> tuple:
    """Trains ONE model with DP-SGD on one fold, at one target epsilon,
    with one noise seed. Returns (y_pred, y_proba, PrivacyRunRecord)."""
    delta = compute_delta(len(y_train))
    torch.manual_seed(noise_seed)

    model = model_builder(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    train_loader = _make_loader(X_train, y_train, batch_size, noise_seed)

    privacy_engine = PrivacyEngine(accountant="rdp")
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=target_epsilon,
        target_delta=delta,
        epochs=epochs,
        max_grad_norm=max_grad_norm,
    )

    criterion = nn.CrossEntropyLoss()
    n_steps = 0
    model.train()
    for _epoch in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            n_steps += 1

    achieved_epsilon = privacy_engine.get_epsilon(delta=delta)  # ACHIEVED, not assumed

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1)[:, 1].numpy()
        pred = (proba >= 0.5).astype(int)

    record = PrivacyRunRecord(
        config_id=config_id,
        fold_id=fold_id,
        architecture=architecture,
        noise_seed=noise_seed,
        target_epsilon=float(target_epsilon),
        achieved_epsilon=float(achieved_epsilon),
        delta=delta,
        noise_multiplier=float(optimizer.noise_multiplier),
        max_grad_norm=float(max_grad_norm),
        sampling_rate=float(train_loader.sample_rate),
        epochs=epochs,
        n_steps=n_steps,
        accountant="rdp",
        n_train=len(y_train),
        n_test=len(y_test),
    )
    return pred, proba, record


def train_one_fold_nonprivate(
    X_train, y_train, X_test, y_test, model_builder, epochs, batch_size, seed
):
    """Non-private comparator: same architecture, same bounded
    preprocessing, same optimizer settings, no PrivacyEngine -- for a
    fair "with vs. without DP" comparison per architecture."""
    torch.manual_seed(seed)
    model = model_builder(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = _make_loader(X_train, y_train, batch_size, seed)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1)[:, 1].numpy()
        pred = (proba >= 0.5).astype(int)
    return pred, proba


def _prepare_fold(
    f: Fold, patient_df_indexed: pd.DataFrame, feature_cols: list, target_col: str
):
    missing_train = set(f.train_patient_ids) - set(patient_df_indexed.index)
    missing_test = set(f.test_patient_ids) - set(patient_df_indexed.index)
    if missing_train or missing_test:
        return None, (
            f"{len(missing_train)} train / {len(missing_test)} test "
            f"patient_ids not found in patient_df"
        )

    train_df = patient_df_indexed.loc[f.train_patient_ids]
    test_df = patient_df_indexed.loc[f.test_patient_ids]
    y_train = train_df[target_col].values.astype(int)
    y_test = test_df[target_col].values.astype(int)
    if len(np.unique(y_train)) < 2:
        return None, "training fold has a single class; cannot fit a classifier"

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values
    X_train_b, X_test_b = bounded_scale_train_test(X_train, X_test, feature_cols)
    return (X_train_b, y_train, X_test_b, y_test), None


def run_outer_cv_dp(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    folds: list[Fold],
    model_builder,
    architecture: str,
    config_id: str,
    target_epsilons: list,
    epochs: int,
    batch_size: int,
    max_grad_norm: float,
    noise_seeds: list,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    assert_no_leakage(feature_cols)
    if target_col in feature_cols or patient_id_col in feature_cols:
        raise ValueError("target/patient id column must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows, privacy_records, failures = [], [], []

    for f in folds:
        validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)
        prepared, failure_reason = _prepare_fold(f, indexed, feature_cols, target_col)
        if prepared is None:
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, failure_reason
            )
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": failure_reason}
            )
            continue
        X_train_b, y_train, X_test_b, y_test = prepared

        for target_epsilon in target_epsilons:
            for noise_seed in noise_seeds:
                try:
                    y_pred, y_proba, record = train_one_fold_dp(
                        X_train_b,
                        y_train,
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
                    reason = f"DP-SGD training failed: {e}"
                    logger.warning(
                        "fold=%s eps=%s seed=%s config=%s SKIPPED: %s",
                        f.fold_id,
                        target_epsilon,
                        noise_seed,
                        config_id,
                        reason,
                    )
                    failures.append(
                        {
                            "fold_id": f.fold_id,
                            "config_id": config_id,
                            "target_epsilon": target_epsilon,
                            "noise_seed": noise_seed,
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
                            "privacy_track": "track1_formal_dp",
                            "target_epsilon": target_epsilon,
                            "noise_seed": noise_seed,
                            "patient_group_id": pid,
                            "y_true": int(yt),
                            "y_pred": int(yp),
                            "y_proba": float(ypr),
                        }
                    )
                privacy_records.append(record)

    if not oof_rows:
        raise NoValidFoldsError(
            f"config={config_id}: every fold/epsilon/seed combination failed "
            f"({len(failures)} failures) -- aborting rather than returning an "
            f"empty/misleading summary."
        )

    oof_df = pd.DataFrame(oof_rows)
    privacy_df = pd.DataFrame([asdict(r) for r in privacy_records])
    return oof_df, privacy_df, failures


def run_outer_cv_nonprivate(
    patient_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    patient_id_col: str,
    folds: list[Fold],
    model_builder,
    architecture: str,
    config_id: str,
    epochs: int,
    batch_size: int,
    seeds: list,
) -> tuple[pd.DataFrame, list]:
    """Non-private comparator harness, parallel to run_outer_cv_dp but
    without any privacy mechanism. Same folds, same bounded
    preprocessing, same architecture/optimizer settings."""
    assert_no_leakage(feature_cols)
    if target_col in feature_cols or patient_id_col in feature_cols:
        raise ValueError("target/patient id column must not be in feature_cols")

    indexed = patient_df.set_index(patient_id_col)
    oof_rows, failures = [], []

    for f in folds:
        validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)
        prepared, failure_reason = _prepare_fold(f, indexed, feature_cols, target_col)
        if prepared is None:
            logger.warning(
                "fold=%s config=%s SKIPPED: %s", f.fold_id, config_id, failure_reason
            )
            failures.append(
                {"fold_id": f.fold_id, "config_id": config_id, "reason": failure_reason}
            )
            continue
        X_train_b, y_train, X_test_b, y_test = prepared

        for seed in seeds:
            y_pred, y_proba = train_one_fold_nonprivate(
                X_train_b,
                y_train,
                X_test_b,
                y_test,
                model_builder,
                epochs,
                batch_size,
                seed,
            )
            for pid, yt, yp, ypr in zip(f.test_patient_ids, y_test, y_pred, y_proba):
                oof_rows.append(
                    {
                        "config_id": config_id,
                        "fold_id": f.fold_id,
                        "repeat_idx": f.repeat_idx,
                        "split_idx": f.split_idx,
                        "architecture": architecture,
                        "privacy_track": "none_nonprivate_comparator",
                        "target_epsilon": None,
                        "noise_seed": seed,
                        "patient_group_id": pid,
                        "y_true": int(yt),
                        "y_pred": int(yp),
                        "y_proba": float(ypr),
                    }
                )

    if not oof_rows:
        raise NoValidFoldsError(
            f"config={config_id}: every fold/seed combination failed "
            f"({len(failures)} failures)."
        )
    return pd.DataFrame(oof_rows), failures
