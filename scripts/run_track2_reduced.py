#!/usr/bin/env python3
"""Phase 8, step 3b: run Track 2 (calibrated input-perturbation
robustness) against the real patient-level table.

REDUCED grid relative to configs/privacy_track2.yaml, documented here
rather than silently truncated: the full prespecified grid (4
architectures x 2 mechanisms x 15 epsilons x 5 replicates x 25 folds =
15,000 combinations) was timed at ~1.55s/combination average (SVM
alone ~4.4s/combination) -- roughly 6.5 hours total, infeasible for
this run. This script uses a coarser epsilon grid (6 points spanning
the same 0.1-10.0 range), fewer replicates (3), and fewer folds
(n_splits=5, n_repeats=1 = 5 folds instead of 25), while keeping ALL
FOUR required architectures and BOTH mechanisms. Total: 4 x 2 x 6 x 3
x 5 = 720 combinations, ~20 minutes. The full grid can be run later
with configs/privacy_track2.yaml unchanged and this script's
REDUCED_* constants reverted -- see README "Running the corrected
pipeline".

Raw per-patient out-of-fold predictions are written under data/derived/
(git-ignored). Only aggregate summaries are written under
outputs/track2_perturbation_robustness/ (safe to commit).
"""
import json
import time
from pathlib import Path

import pandas as pd

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds, save_folds
from brset_dp_pipeline.evaluation.provenance import capture_environment
from brset_dp_pipeline.privacy.perturbation_runner import (
    get_track2_models,
    run_outer_cv_perturbation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "data" / "derived" / "track2_raw"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track2_perturbation_robustness"

REDUCED_EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
REDUCED_N_REPLICATES = 3
REDUCED_N_SPLITS = 5
REDUCED_N_REPEATS = 1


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
    df = pd.read_parquet(REPO_ROOT / "data" / "derived" / "real_patient_table.parquet")
    feature_cols = get_primary_feature_columns()

    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=REDUCED_N_SPLITS,
        n_repeats=REDUCED_N_REPEATS,
        random_seed=42,
    )
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    save_folds(
        folds,
        DERIVED_DIR / "folds.json",
        config={
            "n_splits": REDUCED_N_SPLITS,
            "n_repeats": REDUCED_N_REPEATS,
            "random_seed": 42,
        },
    )
    print(f"[folds] {len(folds)} folds generated (reduced grid, see module docstring)")

    provenance = capture_environment()
    (DERIVED_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2))

    models = get_track2_models()
    all_oof, all_records, all_failures = [], [], []
    t_start = time.time()

    for architecture, factory in models.items():
        t0 = time.time()
        oof_df, records_df, failures = run_outer_cv_perturbation(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            factory,
            architecture,
            config_id=f"track2_{architecture}",
            target_epsilons=REDUCED_EPSILONS,
            mechanisms=["laplace", "gaussian"],
            n_replicates=REDUCED_N_REPLICATES,
            master_seed=20260811,
        )
        dt = time.time() - t0
        print(
            f"[track2] {architecture}: {len(oof_df)} predictions, "
            f"{len(failures)} failures, {dt:.0f}s"
        )
        all_oof.append(oof_df)
        all_records.append(records_df)
        all_failures.extend(failures)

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

    total_dt = time.time() - t_start
    print(f"\n[track2] TOTAL runtime: {total_dt:.0f}s ({total_dt/60:.1f} min)")
    print(f"Wrote {OUTPUTS_DIR / 'summary.csv'} ({len(summary)} rows)")
    print(
        f"Wrote {OUTPUTS_DIR / 'composition_summary.csv'} "
        f"({len(composition_summary)} rows)"
    )
    print(
        f"Raw predictions (LOCAL ONLY, not committed): "
        f"{DERIVED_DIR / 'oof_predictions.csv'}"
    )


if __name__ == "__main__":
    main()
