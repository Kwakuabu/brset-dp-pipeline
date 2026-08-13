#!/usr/bin/env python3
"""Phase 8 follow-up: threshold-calibrated Track 1 re-analysis on the
real patient-level table, directly addressing the default-threshold
sensitivity-collapse finding from the initial Phase 8 pass (see
docs/audit/remediation_plan.md Phase 8, manuscript/v2/sections/
10_limitations.md).

Covers both architectures across the full Track 1 epsilon grid
(configs/privacy_track1.yaml's target_epsilons), one noise seed
(1001, matching the fairness analysis for comparability), all 25
folds -- a reduced scope relative to the full 3-seed grid because each
fold now trains TWO DP-SGD models (inner + final) instead of one, and
this is documented as a first pass on threshold calibration, not the
final word.

Raw per-patient predictions land under data/derived/ (git-ignored);
only aggregate summaries land under outputs/track1_formal_dp/ (safe to
commit).
"""
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import load_folds
from brset_dp_pipeline.privacy.dpsgd_nested_threshold import (
    run_outer_cv_dp_with_nested_threshold,
)
from brset_dp_pipeline.privacy.models_torch import build_logistic_model, build_mlp_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "data" / "derived" / "track1_threshold_recalibrated_raw"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track1_formal_dp"

MODEL_BUILDERS = {"logistic": build_logistic_model, "mlp": build_mlp_model}
NOISE_SEED = 1001


def summarize(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in oof_df.groupby(["architecture", "target_epsilon"]):
        architecture, target_epsilon = keys
        y_true = g["y_true"].values
        for pred_col, label in (
            ("y_pred_default_threshold", "default_0.5"),
            ("y_pred_nested_threshold", "nested_calibrated"),
        ):
            y_pred = g[pred_col].values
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
                    "target_epsilon": target_epsilon,
                    "threshold_policy": label,
                    "n_predictions": len(g),
                    "n_unique_patients": g["patient_group_id"].nunique(),
                    "accuracy": round(accuracy, 4),
                    "sensitivity": round(sensitivity, 4),
                    "specificity": round(specificity, 4),
                }
            )
    return pd.DataFrame(rows)


def main():
    with open(REPO_ROOT / "configs" / "privacy_track1.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_parquet(REPO_ROOT / "data" / "derived" / "real_patient_table.parquet")
    feature_cols = get_primary_feature_columns()

    # reuse the EXACT same folds already generated and saved for Track 1's
    # original run -- Problem G: same outer folds across configs
    folds, fold_config, _schema = load_folds(
        REPO_ROOT / "data" / "derived" / "track1_raw" / "folds.json"
    )
    print(
        f"[folds] loaded {len(folds)} folds from the original Track 1 run "
        f"(config={fold_config})"
    )

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    all_oof, all_reports, all_failures = [], [], []
    t_start = time.time()

    for architecture in config["architectures"]:
        builder = MODEL_BUILDERS[architecture]
        for target_epsilon in config["target_epsilons"]:
            t0 = time.time()
            oof_df, fold_reports, failures = run_outer_cv_dp_with_nested_threshold(
                df,
                feature_cols,
                "DR_binary_patient",
                "patient_group_id",
                folds,
                builder,
                architecture,
                config_id=f"threshold_recal_{architecture}_eps{target_epsilon}",
                target_epsilon=target_epsilon,
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                max_grad_norm=config["max_grad_norm"],
                noise_seed=NOISE_SEED,
            )
            dt = time.time() - t0
            print(
                f"[threshold-recal] {architecture} eps={target_epsilon}: "
                f"{len(oof_df)} predictions, {len(failures)} failures, {dt:.0f}s"
            )
            all_oof.append(oof_df)
            all_reports.extend(fold_reports)
            all_failures.extend(failures)

    oof_all = pd.concat(all_oof, ignore_index=True)
    oof_all.to_csv(DERIVED_DIR / "oof_predictions.csv", index=False)
    (DERIVED_DIR / "fold_reports.json").write_text(json.dumps(all_reports, indent=2))
    (DERIVED_DIR / "failures.json").write_text(json.dumps(all_failures, indent=2))

    summary = summarize(oof_all)
    summary.to_csv(OUTPUTS_DIR / "threshold_recalibrated_summary.csv", index=False)

    threshold_stats = (
        pd.DataFrame(all_reports)
        .groupby(["config_id"])["selected_threshold"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    threshold_stats.to_csv(
        OUTPUTS_DIR / "threshold_recalibrated_thresholds.csv", index=False
    )

    total_dt = time.time() - t_start
    print(f"\n[threshold-recal] TOTAL runtime: {total_dt:.0f}s ({total_dt/60:.1f} min)")
    print(
        f"Wrote {OUTPUTS_DIR / 'threshold_recalibrated_summary.csv'} "
        f"({len(summary)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'threshold_recalibrated_thresholds.csv'} "
        f"({len(threshold_stats)} rows)"
    )


if __name__ == "__main__":
    main()
