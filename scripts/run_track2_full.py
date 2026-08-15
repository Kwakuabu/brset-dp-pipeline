#!/usr/bin/env python3
"""Phase 8, step 3b (full grid): run Track 2 (calibrated
input-perturbation robustness) against the real patient-level table
using the full prespecified grid (configs/privacy_track2.yaml) -- 4
architectures x 2 mechanisms x 15 epsilons x 5 replicates x 25 folds =
15,000 combinations. Measured at ~1.55s/combination average (SVM
alone ~4.4s/combination) in the timing run that motivated
scripts/run_track2_reduced.py -- expect roughly 6-7 hours wall time.

Writes to separate output paths from the reduced-grid run
(outputs/track2_perturbation_robustness/full/, data/derived/
track2_full_raw/) so the already-committed reduced-grid results are
never overwritten; both remain reproducible and citable independently.

Checkpointed per (architecture, mechanism, epsilon) chunk -- 120 chunks
of 125 combinations (5 replicates x 25 folds) each, worst case (SVM)
~9 minutes per chunk. This granularity exists because this execution
environment has been observed to kill long-running background
processes at roughly the 30-40 minute mark regardless of nohup/
caffeinate protection (cause not fully diagnosed -- no OOM, no reboot,
no sleep event found in system logs for either kill); per-architecture
checkpointing (~35 min per architecture on average, ~4.6h worst case
for SVM alone) was too coarse to survive that -- SVM would restart
from zero every relaunch and never finish. Chunk seeds are keyed by
content (master_seed + architecture/mechanism/epsilon/fold/replicate
via derive_child_seed, see perturbation.py) not by loop position, so
splitting the grid into chunks and running them across many separate
process launches is bit-for-bit equivalent to one uninterrupted run.

Re-running this script skips any chunk whose checkpoint file already
exists. The final combined outputs/summary are only written once every
expected chunk is present; otherwise the script reports how many
chunks remain and exits without touching the final summary files, so
outputs/track2_perturbation_robustness/full/summary.csv is never a
partial result silently passed off as complete.

Raw per-patient out-of-fold predictions are written under data/derived/
(git-ignored). Only aggregate summaries are written under
outputs/track2_perturbation_robustness/full/ (safe to commit).
"""
import json
import time
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds, save_folds
from brset_dp_pipeline.evaluation.provenance import capture_environment
from brset_dp_pipeline.privacy.perturbation_runner import (
    get_track2_models,
    run_outer_cv_perturbation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "data" / "derived" / "track2_full_raw"
CHECKPOINT_DIR = DERIVED_DIR / "checkpoints"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track2_perturbation_robustness" / "full"


def chunk_key(architecture: str, mechanism: str, epsilon: float) -> str:
    eps_str = str(epsilon).replace(".", "p")
    return f"{architecture}__{mechanism}__eps{eps_str}"


def summarize_utility(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["architecture", "mechanism", "target_epsilon"]
    for keys, g in oof_df.groupby(group_cols):
        architecture, mechanism, target_epsilon = keys
        y_true, y_pred = g["y_true"].values, g["y_pred"].values
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
        specificity = tn / (tn + fp) if (tn + fp) else float("nan")
        accuracy = float((y_pred == y_true).mean())
        rows.append(
            {
                "architecture": architecture,
                "mechanism": mechanism,
                "target_epsilon": target_epsilon,
                "n_predictions": len(g),
                "n_replicates": g["replicate_idx"].nunique(),
                "accuracy": round(accuracy, 4),
                "sensitivity": round(sensitivity, 4),
                "specificity": round(specificity, 4),
            }
        )
    return pd.DataFrame(rows)


def main():
    with open(REPO_ROOT / "configs" / "privacy_track2.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_parquet(REPO_ROOT / "data" / "derived" / "real_patient_table.parquet")
    feature_cols = get_primary_feature_columns()

    n_splits, n_repeats = 5, 5  # 25 folds, matching Track 1's prespecified grid
    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_seed=42,
    )
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not (DERIVED_DIR / "folds.json").exists():
        save_folds(
            folds,
            DERIVED_DIR / "folds.json",
            config={"n_splits": n_splits, "n_repeats": n_repeats, "random_seed": 42},
        )
    if not (DERIVED_DIR / "provenance.json").exists():
        provenance = capture_environment()
        (DERIVED_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2))

    models = get_track2_models()
    mechanisms = config["mechanisms"]
    epsilons = config["target_epsilons"]
    n_replicates = config["n_replicates"]
    master_seed = config["master_seed"]

    chunks = list(product(models.items(), mechanisms, epsilons))
    total = len(chunks)
    print(
        f"[track2-full] {total} chunks total (architecture x mechanism x epsilon), "
        f"{n_replicates} replicates x {len(folds)} folds each",
        flush=True,
    )

    t_start = time.time()
    ran_this_session = 0
    for (architecture, factory), mechanism, epsilon in chunks:
        key = chunk_key(architecture, mechanism, epsilon)
        oof_path = CHECKPOINT_DIR / f"{key}__oof.csv"
        records_path = CHECKPOINT_DIR / f"{key}__records.csv"
        failures_path = CHECKPOINT_DIR / f"{key}__failures.json"
        if oof_path.exists() and records_path.exists() and failures_path.exists():
            continue

        t0 = time.time()
        oof_df, records_df, failures = run_outer_cv_perturbation(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            factory,
            architecture,
            config_id=f"track2_full_{key}",
            target_epsilons=[epsilon],
            mechanisms=[mechanism],
            n_replicates=n_replicates,
            master_seed=master_seed,
        )
        dt = time.time() - t0

        # Atomic-ish: write to temp names, then rename, so a kill mid-write
        # never leaves a checkpoint that exists but is truncated/corrupt.
        oof_tmp, records_tmp = oof_path.with_suffix(".tmp"), records_path.with_suffix(
            ".tmp"
        )
        oof_df.to_csv(oof_tmp, index=False)
        records_df.to_csv(records_tmp, index=False)
        oof_tmp.rename(oof_path)
        records_tmp.rename(records_path)
        failures_path.write_text(json.dumps(failures, indent=2))

        ran_this_session += 1
        done = sum(
            1
            for (a, _), m, e in chunks
            if (CHECKPOINT_DIR / f"{chunk_key(a, m, e)}__oof.csv").exists()
        )
        print(
            f"[track2-full] {key}: {len(oof_df)} predictions, {len(failures)} "
            f"failures, {dt:.0f}s -- {done}/{total} chunks done overall",
            flush=True,
        )

    done = sum(
        1
        for (a, _), m, e in chunks
        if (CHECKPOINT_DIR / f"{chunk_key(a, m, e)}__oof.csv").exists()
    )
    session_dt = time.time() - t_start
    print(
        f"[track2-full] session ran {ran_this_session} new chunks in "
        f"{session_dt:.0f}s ({session_dt/60:.1f} min); "
        f"{done}/{total} chunks done overall",
        flush=True,
    )

    if done < total:
        print(
            f"[track2-full] {total - done} chunks remain -- NOT finalizing "
            f"combined outputs yet. Re-run this script to resume.",
            flush=True,
        )
        return

    all_oof, all_records, all_failures = [], [], []
    for (architecture, _), mechanism, epsilon in chunks:
        key = chunk_key(architecture, mechanism, epsilon)
        all_oof.append(pd.read_csv(CHECKPOINT_DIR / f"{key}__oof.csv"))
        all_records.append(pd.read_csv(CHECKPOINT_DIR / f"{key}__records.csv"))
        all_failures.extend(
            json.loads((CHECKPOINT_DIR / f"{key}__failures.json").read_text())
        )

    oof_all = pd.concat(all_oof, ignore_index=True)
    records_all = pd.concat(all_records, ignore_index=True)

    oof_all.to_csv(DERIVED_DIR / "oof_predictions.csv", index=False)
    records_all.to_csv(DERIVED_DIR / "perturbation_records.csv", index=False)
    (DERIVED_DIR / "failures.json").write_text(json.dumps(all_failures, indent=2))

    summary = summarize_utility(oof_all)
    summary.to_csv(OUTPUTS_DIR / "summary.csv", index=False)

    composition_summary = (
        records_all.groupby(["architecture", "mechanism", "target_epsilon"])[
            ["composed_epsilon", "composed_delta", "sensitivity"]
        ]
        .first()
        .reset_index()
    )
    composition_summary.to_csv(OUTPUTS_DIR / "composition_summary.csv", index=False)

    print(f"\n[track2-full] ALL {total} chunks complete. Final outputs written:")
    print(f"  {OUTPUTS_DIR / 'summary.csv'} ({len(summary)} rows)")
    print(
        f"  {OUTPUTS_DIR / 'composition_summary.csv'} ({len(composition_summary)} rows)"
    )
    print(
        f"  Raw predictions (LOCAL ONLY, not committed): "
        f"{DERIVED_DIR / 'oof_predictions.csv'}"
    )
    print(f"  Failures: {len(all_failures)}")


if __name__ == "__main__":
    main()
