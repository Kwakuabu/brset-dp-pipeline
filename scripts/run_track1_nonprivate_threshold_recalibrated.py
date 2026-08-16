#!/usr/bin/env python3
"""Threshold-calibrated NON-PRIVATE Track 1 comparator, the direct
counterpart to run_track1_threshold_recalibrated.py (which calibrates
only the DP models). Independent-audit correction: without this
script, every DP-vs-non-private comparison in this repository compares
a calibrated-threshold DP model against a default-threshold non-
private model -- a threshold-policy confound, not a privacy
comparison. This script applies the IDENTICAL nested (inner-train/
inner-validation) Youden calibration to the non-private comparator,
using the same folds, same inner_val_fraction/inner_split_seed
defaults, same feature set, same PyTorch architectures/optimizer
settings as the DP version.

Covers both architectures across all three prespecified seeds
(1001/1002/1003 -- matching the DP threshold-recalibrated run's
coverage after its own seed-coverage correction) and all 25 folds.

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
from brset_dp_pipeline.privacy.models_torch import build_logistic_model, build_mlp_model
from brset_dp_pipeline.privacy.nonprivate_nested_threshold import (
    THRESHOLD_POLICY_YOUDEN,
    run_outer_cv_nonprivate_with_nested_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = (
    REPO_ROOT / "data" / "derived" / "track1_nonprivate_threshold_recalibrated_raw"
)
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track1_formal_dp"

MODEL_BUILDERS = {"logistic": build_logistic_model, "mlp": build_mlp_model}
MODEL_SEEDS = [1001, 1002, 1003]  # matches DP threshold-recal's noise_seeds coverage


def summarize(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["architecture", "model_seed"]
    for keys, g in oof_df.groupby(group_cols):
        architecture, model_seed = keys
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
                    "model_seed": model_seed,
                    "prediction_type": label,
                    "n_predictions": len(g),
                    "n_unique_patients": g["patient_group_id"].nunique(),
                    "accuracy": round(accuracy, 4),
                    "sensitivity": round(sensitivity, 4),
                    "specificity": round(specificity, 4),
                }
            )
    return pd.DataFrame(rows)


def summarize_seed_aggregated(per_seed_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["architecture", "prediction_type"]
    for keys, g in per_seed_summary.groupby(group_cols):
        architecture, prediction_type = keys
        rows.append(
            {
                "architecture": architecture,
                "prediction_type": prediction_type,
                "n_seeds": len(g),
                "sensitivity_mean": round(g["sensitivity"].mean(), 4),
                "sensitivity_std": round(g["sensitivity"].std(), 4),
                "sensitivity_min": round(g["sensitivity"].min(), 4),
                "sensitivity_max": round(g["sensitivity"].max(), 4),
                "specificity_mean": round(g["specificity"].mean(), 4),
                "specificity_std": round(g["specificity"].std(), 4),
                "accuracy_mean": round(g["accuracy"].mean(), 4),
                "accuracy_std": round(g["accuracy"].std(), 4),
            }
        )
    return pd.DataFrame(rows)


def main():
    with open(REPO_ROOT / "configs" / "privacy_track1.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_parquet(REPO_ROOT / "data" / "derived" / "real_patient_table.parquet")
    feature_cols = get_primary_feature_columns()

    # SAME folds as Track 1's original run and the DP threshold-recal
    # run -- Problem G: same outer folds across every config.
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
        for model_seed in MODEL_SEEDS:
            t0 = time.time()
            oof_df, fold_reports, failures = (
                run_outer_cv_nonprivate_with_nested_threshold(
                    df,
                    feature_cols,
                    "DR_binary_patient",
                    "patient_group_id",
                    folds,
                    builder,
                    architecture,
                    config_id=f"nonprivate_threshold_recal_{architecture}_seed{model_seed}",
                    epochs=config["epochs"],
                    batch_size=config["batch_size"],
                    model_seed=model_seed,
                    threshold_policy=THRESHOLD_POLICY_YOUDEN,
                )
            )
            dt = time.time() - t0
            print(
                f"[nonprivate-threshold-recal] {architecture} seed={model_seed}: "
                f"{len(oof_df)} predictions, {len(failures)} failures, {dt:.1f}s",
                flush=True,
            )
            all_oof.append(oof_df)
            all_reports.extend(fold_reports)
            all_failures.extend(failures)

    oof_all = pd.concat(all_oof, ignore_index=True)
    oof_all.to_csv(DERIVED_DIR / "oof_predictions.csv", index=False)
    (DERIVED_DIR / "fold_reports.json").write_text(json.dumps(all_reports, indent=2))
    (DERIVED_DIR / "failures.json").write_text(json.dumps(all_failures, indent=2))

    per_seed_summary = summarize(oof_all)
    per_seed_summary.to_csv(
        OUTPUTS_DIR / "nonprivate_threshold_recalibrated_summary_per_seed.csv",
        index=False,
    )

    seed_aggregated = summarize_seed_aggregated(per_seed_summary)
    seed_aggregated.to_csv(
        OUTPUTS_DIR / "nonprivate_threshold_recalibrated_summary.csv", index=False
    )

    threshold_stats = (
        pd.DataFrame(all_reports)
        .groupby(["config_id"])["selected_threshold"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    threshold_stats.to_csv(
        OUTPUTS_DIR / "nonprivate_threshold_recalibrated_thresholds.csv", index=False
    )

    total_dt = time.time() - t_start
    print(f"\n[nonprivate-threshold-recal] TOTAL runtime: {total_dt:.1f}s")
    print(f"Model seeds covered: {MODEL_SEEDS}")
    print(f"Failures: {len(all_failures)}")
    per_seed_path = (
        OUTPUTS_DIR / "nonprivate_threshold_recalibrated_summary_per_seed.csv"
    )
    print(f"Wrote {per_seed_path} ({len(per_seed_summary)} rows)")
    print(
        f"Wrote {OUTPUTS_DIR / 'nonprivate_threshold_recalibrated_summary.csv'} "
        f"({len(seed_aggregated)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'nonprivate_threshold_recalibrated_thresholds.csv'} "
        f"({len(threshold_stats)} rows)"
    )


if __name__ == "__main__":
    main()
