#!/usr/bin/env python3
"""Phase 8 follow-up: threshold-calibrated Track 1 re-analysis on the
real patient-level table, directly addressing the default-threshold
sensitivity-collapse finding from the initial Phase 8 pass (see
docs/audit/remediation_plan.md Phase 8, manuscript/v2/sections/
10_limitations.md).

Covers both architectures across the full Track 1 epsilon grid
(configs/privacy_track1.yaml's target_epsilons) and ALL THREE
prespecified DP noise seeds (1001/1002/1003) -- an independent audit
found the first version of this script covered only seed 1001, an
undocumented scope reduction relative to the primary Track 1 grid's
three-seed coverage. Seed-level noise variability is preserved through
to the aggregate summary (grouped by noise_seed, never averaged away
before it reaches outputs/), consistent with
docs/methodology/statistical_analysis_plan.md Sec 3's requirement that
DP-noise uncertainty be tracked, not silently discarded.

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
    THRESHOLD_POLICY_YOUDEN,
    run_outer_cv_dp_with_nested_threshold,
)
from brset_dp_pipeline.privacy.models_torch import build_logistic_model, build_mlp_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "data" / "derived" / "track1_threshold_recalibrated_raw"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track1_formal_dp"

MODEL_BUILDERS = {"logistic": build_logistic_model, "mlp": build_mlp_model}


def summarize(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Grouped by (architecture, target_epsilon, noise_seed) -- seed
    is preserved as its own column, never averaged away here, so
    downstream analyses can report seed-level uncertainty rather than
    a single collapsed number."""
    rows = []
    group_cols = ["architecture", "target_epsilon", "noise_seed"]
    for keys, g in oof_df.groupby(group_cols):
        architecture, target_epsilon, noise_seed = keys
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
                    "noise_seed": noise_seed,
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
    """Seed-level uncertainty rolled up: mean/std/min/max across the
    three noise seeds for each (architecture, target_epsilon,
    prediction_type) -- the seed dimension is described, not erased."""
    rows = []
    group_cols = ["architecture", "target_epsilon", "prediction_type"]
    for keys, g in per_seed_summary.groupby(group_cols):
        architecture, target_epsilon, prediction_type = keys
        rows.append(
            {
                "architecture": architecture,
                "target_epsilon": target_epsilon,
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

    noise_seeds = config["noise_seeds"]  # [1001, 1002, 1003] -- full coverage
    for architecture in config["architectures"]:
        builder = MODEL_BUILDERS[architecture]
        for target_epsilon in config["target_epsilons"]:
            for noise_seed in noise_seeds:
                t0 = time.time()
                oof_df, fold_reports, failures = run_outer_cv_dp_with_nested_threshold(
                    df,
                    feature_cols,
                    "DR_binary_patient",
                    "patient_group_id",
                    folds,
                    builder,
                    architecture,
                    config_id=(
                        f"threshold_recal_{architecture}_eps{target_epsilon}"
                        f"_seed{noise_seed}"
                    ),
                    target_epsilon=target_epsilon,
                    epochs=config["epochs"],
                    batch_size=config["batch_size"],
                    max_grad_norm=config["max_grad_norm"],
                    noise_seed=noise_seed,
                    threshold_policy=THRESHOLD_POLICY_YOUDEN,
                )
                dt = time.time() - t0
                print(
                    f"[threshold-recal] {architecture} eps={target_epsilon} "
                    f"seed={noise_seed}: {len(oof_df)} predictions, "
                    f"{len(failures)} failures, {dt:.0f}s",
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
        OUTPUTS_DIR / "threshold_recalibrated_summary_per_seed.csv", index=False
    )

    seed_aggregated = summarize_seed_aggregated(per_seed_summary)
    seed_aggregated.to_csv(
        OUTPUTS_DIR / "threshold_recalibrated_summary.csv", index=False
    )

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
    print(f"Noise seeds covered: {noise_seeds}")
    print(f"Failures: {len(all_failures)}")
    print(
        f"Wrote {OUTPUTS_DIR / 'threshold_recalibrated_summary_per_seed.csv'} "
        f"({len(per_seed_summary)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'threshold_recalibrated_summary.csv'} "
        f"({len(seed_aggregated)} rows, seed-aggregated with mean/std/min/max)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'threshold_recalibrated_thresholds.csv'} "
        f"({len(threshold_stats)} rows)"
    )


if __name__ == "__main__":
    main()
