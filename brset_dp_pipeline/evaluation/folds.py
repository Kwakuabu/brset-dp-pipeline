"""Patient-level outer fold generation, persistence, and validation.

Folds are generated once per run configuration and reused identically
across every architecture / privacy track / mechanism / epsilon
evaluated in that run (Problem G: "same outer folds across
architectures, epsilon values and mechanisms"). Persisted to a
versioned JSON file so a later phase, or a separate process, loads the
exact same fold assignment rather than regenerating it.

StratifiedGroupKFold (grouped by patient_group_id) is used even though
the primary analytical table is already one row per patient (Phase 2)
-- this is a deliberate defense-in-depth choice: if a future regression
ever produced duplicate patient rows, group-aware splitting still keeps
every row for one patient in the same fold rather than silently
reintroducing leakage.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from brset_dp_pipeline.evaluation.patient_overlap import (
    PatientOverlapError,
    validate_no_patient_overlap,
)

FOLDS_SCHEMA_VERSION = "1.0"


@dataclass
class Fold:
    fold_id: str
    repeat_idx: int
    split_idx: int
    train_patient_ids: list
    test_patient_ids: list


class FoldGenerationError(RuntimeError):
    """Raised when fold generation or validation fails -- per Problem
    G this must abort, not silently continue with an empty or
    corrupted fold set."""


def generate_patient_folds(
    patient_ids, y, n_splits: int = 5, n_repeats: int = 5, random_seed: int = 42
) -> list[Fold]:
    patient_ids = np.asarray(patient_ids)
    y = np.asarray(y)
    if len(patient_ids) != len(y):
        raise ValueError("patient_ids and y must be the same length")
    if len(set(patient_ids.tolist())) != len(patient_ids):
        raise FoldGenerationError(
            "generate_patient_folds requires one row per patient; duplicate "
            "patient_group_id values were found in the input."
        )

    # independent child seed per repeat, derived from one master seed
    # (deterministic given the master seed, but not the same draw reused
    # across repeats)
    seed_seq = np.random.SeedSequence(random_seed)
    repeat_seeds = seed_seq.spawn(n_repeats)

    folds = []
    for repeat_idx, child_seed in enumerate(repeat_seeds):
        repeat_random_state = int(child_seed.generate_state(1)[0] % (2**31 - 1))
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=repeat_random_state
        )
        for split_idx, (train_idx, test_idx) in enumerate(
            splitter.split(patient_ids, y, groups=patient_ids)
        ):
            folds.append(
                Fold(
                    fold_id=f"r{repeat_idx}_s{split_idx}",
                    repeat_idx=repeat_idx,
                    split_idx=split_idx,
                    train_patient_ids=sorted(patient_ids[train_idx].tolist()),
                    test_patient_ids=sorted(patient_ids[test_idx].tolist()),
                )
            )

    if not folds:
        raise FoldGenerationError("generate_patient_folds produced zero folds")

    validate_folds(folds)  # abort here, not downstream, if anything is wrong
    return folds


def validate_folds(folds: list[Fold]) -> list[dict]:
    """Hard-abort validation: no patient overlap in ANY fold, and no
    fold with an empty train or test set. Raises FoldGenerationError
    immediately on the first violation found (these are correctness
    violations, not recoverable per-fold failures like the ones
    reported by the OOF runner for e.g. a single-class training fold)."""
    reports = []
    for f in folds:
        status, reason = "ok", None
        try:
            validate_no_patient_overlap(f.train_patient_ids, f.test_patient_ids)
        except PatientOverlapError as e:
            status, reason = "FAILED_OVERLAP", str(e)
        if not f.train_patient_ids or not f.test_patient_ids:
            status, reason = "FAILED_EMPTY", "empty train or test patient set"
        reports.append({"fold_id": f.fold_id, "status": status, "reason": reason})
        if status != "ok":
            raise FoldGenerationError(
                f"Fold {f.fold_id} failed validation: {status} -- {reason}"
            )
    return reports


def save_folds(folds: list[Fold], path, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": FOLDS_SCHEMA_VERSION,
        "config": config,
        "folds": [asdict(f) for f in folds],
    }
    path.write_text(json.dumps(payload, indent=2))


def load_folds(path) -> tuple[list[Fold], dict, str]:
    path = Path(path)
    payload = json.loads(path.read_text())
    folds = [Fold(**f) for f in payload["folds"]]
    return folds, payload["config"], payload["schema_version"]
