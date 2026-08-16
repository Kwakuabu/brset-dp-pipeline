#!/usr/bin/env python3
"""Part C of the independent-audit correction: computes threshold-
INDEPENDENT discrimination and calibration metrics (ROC-AUC, PR-AUC,
Brier score, calibration intercept/slope, expected calibration error)
plus fixed-threshold sensitivity/specificity/macro-F1/balanced
accuracy for every (architecture, mechanism, epsilon, replicate) in
Track 2's full grid.

No retraining required: Track 2's already-saved raw predictions
(data/derived/track2_full_raw/oof_predictions.csv, the full 15,000-
combination grid) already contain y_proba for every architecture,
including Random Forest and SVM. This closes exactly the gap an
independent audit identified: the existing Track 2 full-grid summary
reports only fixed-threshold (0.5) accuracy/sensitivity/specificity,
so "SVM alone retained meaningful sensitivity" conflates discrimination
loss with threshold/calibration failure (Track 1 already showed these
are not the same thing -- near-zero default-threshold sensitivity
coexisted with ROC-AUC ~0.85-0.90). This script computes the metrics
needed to tell them apart, using brset_dp_pipeline.fairness.metrics.
compute_clinical_metrics -- the same metric implementation already
used and tested for the fairness analyses, not a new one.

Reads only the columns needed (usecols) with memory-efficient dtypes,
since the source file is ~3.5GB / ~25.6M rows -- loading it with
default dtypes would multiply that substantially in memory.
"""
import time
from pathlib import Path

import pandas as pd

from brset_dp_pipeline.fairness.metrics import compute_clinical_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = REPO_ROOT / "data" / "derived" / "track2_full_raw" / "oof_predictions.csv"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track2_perturbation_robustness" / "full"

USECOLS = [
    "architecture",
    "mechanism",
    "target_epsilon",
    "replicate_idx",
    "y_true",
    "y_pred",
    "y_proba",
]
DTYPES = {
    "architecture": "category",
    "mechanism": "category",
    "target_epsilon": "float32",
    "replicate_idx": "int8",
    "y_true": "int8",
    "y_pred": "int8",
    "y_proba": "float32",
}


def main():
    t0 = time.time()
    print(
        f"[track2-discrimination] reading {SOURCE_PATH} (usecols only)...", flush=True
    )
    df = pd.read_csv(SOURCE_PATH, usecols=USECOLS, dtype=DTYPES)
    print(
        f"[track2-discrimination] loaded {len(df):,} rows in {time.time()-t0:.1f}s, "
        f"memory={df.memory_usage(deep=True).sum()/1e9:.2f}GB",
        flush=True,
    )

    group_cols = ["architecture", "mechanism", "target_epsilon", "replicate_idx"]
    rows = []
    t0 = time.time()
    n_groups = 0
    for keys, g in df.groupby(group_cols, observed=True):
        architecture, mechanism, target_epsilon, replicate_idx = keys
        metrics = compute_clinical_metrics(
            g["y_true"].values, g["y_pred"].values, g["y_proba"].values
        )
        metrics.update(
            {
                "architecture": architecture,
                "mechanism": mechanism,
                "target_epsilon": float(target_epsilon),
                "replicate_idx": int(replicate_idx),
            }
        )
        rows.append(metrics)
        n_groups += 1
        if n_groups % 100 == 0:
            print(f"[track2-discrimination] {n_groups}/600 groups done", flush=True)

    per_replicate = pd.DataFrame(rows)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    per_replicate.to_csv(
        OUTPUTS_DIR / "discrimination_calibration_per_replicate.csv", index=False
    )

    # Aggregated over replicates -- mean/std across the 5 replicates
    # for each (architecture, mechanism, epsilon), since a single
    # replicate's ROC-AUC etc. is a noisy point estimate.
    metric_cols = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "calibration_intercept",
        "calibration_slope",
        "expected_calibration_error",
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "macro_f1",
    ]
    agg_rows = []
    for keys, g in per_replicate.groupby(
        ["architecture", "mechanism", "target_epsilon"]
    ):
        architecture, mechanism, target_epsilon = keys
        row = {
            "architecture": architecture,
            "mechanism": mechanism,
            "target_epsilon": target_epsilon,
            "n_replicates": len(g),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = round(float(g[col].mean()), 4)
            row[f"{col}_std"] = round(float(g[col].std()), 4)
        agg_rows.append(row)
    aggregated = pd.DataFrame(agg_rows)
    aggregated.to_csv(
        OUTPUTS_DIR / "discrimination_calibration_summary.csv", index=False
    )

    total_dt = time.time() - t0
    print(f"\n[track2-discrimination] metric computation: {total_dt:.1f}s")
    print(
        f"Wrote {OUTPUTS_DIR / 'discrimination_calibration_per_replicate.csv'} "
        f"({len(per_replicate)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'discrimination_calibration_summary.csv'} "
        f"({len(aggregated)} rows)"
    )


if __name__ == "__main__":
    main()
