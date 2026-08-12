#!/usr/bin/env python3
"""Phase 8, step 3: run Track 1 (formal DP-SGD) full prespecified grid
(configs/privacy_track1.yaml) against the real patient-level table.

Raw per-patient out-of-fold predictions and fold assignments are
written under data/derived/ (git-ignored -- /data/ anchor in
.gitignore). Only AGGREGATE, patient-free summary statistics are
written under outputs/track1_formal_dp/ (safe to commit).
"""
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from brset_dp_pipeline.config.run_config import RunConfig, compute_run_id
from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.evaluation.folds import generate_patient_folds, save_folds
from brset_dp_pipeline.evaluation.provenance import capture_environment
from brset_dp_pipeline.privacy.dpsgd_runner import (
    run_outer_cv_dp,
    run_outer_cv_nonprivate,
)
from brset_dp_pipeline.privacy.models_torch import build_logistic_model, build_mlp_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = REPO_ROOT / "data" / "derived" / "track1_raw"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track1_formal_dp"

MODEL_BUILDERS = {"logistic": build_logistic_model, "mlp": build_mlp_model}


def summarize_utility(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["architecture", "target_epsilon", "noise_seed"]
    for keys, g in oof_df.groupby(group_cols):
        architecture, target_epsilon, noise_seed = keys
        y_true, y_pred = g["y_true"].values, g["y_pred"].values
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
        specificity = tn / (tn + fp) if (tn + fp) else float("nan")
        accuracy = float((y_pred == y_true).mean())
        try:
            from sklearn.metrics import roc_auc_score

            auc = (
                roc_auc_score(y_true, g["y_proba"].values)
                if len(set(y_true)) > 1
                else float("nan")
            )
        except ValueError:
            auc = float("nan")
        rows.append(
            {
                "architecture": architecture,
                "target_epsilon": target_epsilon,
                "noise_seed": noise_seed,
                "n_predictions": len(g),
                "n_unique_patients": g["patient_group_id"].nunique(),
                "accuracy": round(accuracy, 4),
                "sensitivity": round(sensitivity, 4),
                "specificity": round(specificity, 4),
                "roc_auc": round(float(auc), 4) if auc == auc else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def main():
    with open(REPO_ROOT / "configs" / "privacy_track1.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_parquet(REPO_ROOT / "data" / "derived" / "real_patient_table.parquet")
    feature_cols = get_primary_feature_columns()

    folds = generate_patient_folds(
        df["patient_group_id"],
        df["DR_binary_patient"],
        n_splits=5,
        n_repeats=5,
        random_seed=42,
    )
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    save_folds(
        folds,
        DERIVED_DIR / "folds.json",
        config={"n_splits": 5, "n_repeats": 5, "random_seed": 42},
    )
    print(
        f"[folds] {len(folds)} folds generated and saved (SAME folds reused across all "
        f"architectures/epsilons/seeds below, per Problem G)"
    )

    provenance = capture_environment()
    (DERIVED_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2))

    all_oof, all_privacy, all_failures = [], [], []
    t_start = time.time()

    for architecture in config["architectures"]:
        builder = MODEL_BUILDERS[architecture]
        run_config = RunConfig(
            privacy_track="track1_formal_dp",
            feature_set="combined_leakage_free",
            model_architecture=architecture,
            n_splits=5,
            n_repeats=5,
            random_seed=42,
        )
        run_id = compute_run_id(run_config, provenance["git_commit"])
        t0 = time.time()
        oof_df, privacy_df, failures = run_outer_cv_dp(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            builder,
            architecture,
            config_id=run_id,
            target_epsilons=config["target_epsilons"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            max_grad_norm=config["max_grad_norm"],
            noise_seeds=config["noise_seeds"],
        )
        dt = time.time() - t0
        print(
            f"[track1-dp] {architecture}: {len(oof_df)} predictions, "
            f"{len(failures)} failures, {dt:.0f}s"
        )
        all_oof.append(oof_df)
        all_privacy.append(privacy_df)
        all_failures.extend(failures)

        # non-private comparator, same folds, same architecture
        t0 = time.time()
        nonprivate_oof, np_failures = run_outer_cv_nonprivate(
            df,
            feature_cols,
            "DR_binary_patient",
            "patient_group_id",
            folds,
            builder,
            architecture,
            config_id=f"{run_id}_nonprivate",
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            seeds=config["noise_seeds"],
        )
        dt = time.time() - t0
        print(
            f"[track1-nonprivate] {architecture}: {len(nonprivate_oof)} predictions, "
            f"{len(np_failures)} failures, {dt:.0f}s"
        )
        nonprivate_oof["target_epsilon"] = "nonprivate"
        all_oof.append(nonprivate_oof)
        all_failures.extend(np_failures)

    oof_all = pd.concat(all_oof, ignore_index=True)
    privacy_all = pd.concat(all_privacy, ignore_index=True)

    oof_all.to_csv(DERIVED_DIR / "oof_predictions.csv", index=False)
    privacy_all.to_csv(DERIVED_DIR / "privacy_records.csv", index=False)
    (DERIVED_DIR / "failures.json").write_text(json.dumps(all_failures, indent=2))

    dp_only = oof_all[oof_all["target_epsilon"] != "nonprivate"].copy()
    dp_only["target_epsilon"] = dp_only["target_epsilon"].astype(float)
    summary = summarize_utility(dp_only)

    # BUG FIX (found post-run, Phase 8): do NOT overwrite target_epsilon
    # to np.nan before grouping -- pandas groupby drops NaN keys by
    # default, which silently produced 0 rows here in the first run.
    # Keep the "nonprivate" string label through the groupby instead.
    nonprivate_only = oof_all[oof_all["target_epsilon"] == "nonprivate"].copy()
    nonprivate_summary = summarize_utility(nonprivate_only)

    achieved_eps_summary = (
        privacy_all.groupby(["architecture", "target_epsilon"])["achieved_epsilon"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary.to_csv(OUTPUTS_DIR / "summary.csv", index=False)
    nonprivate_summary.to_csv(OUTPUTS_DIR / "nonprivate_summary.csv", index=False)
    achieved_eps_summary.to_csv(
        OUTPUTS_DIR / "achieved_epsilon_summary.csv", index=False
    )

    total_dt = time.time() - t_start
    print(f"\n[track1] TOTAL runtime: {total_dt:.0f}s ({total_dt/60:.1f} min)")
    print(f"Wrote {OUTPUTS_DIR / 'summary.csv'} ({len(summary)} rows)")
    print(
        f"Wrote {OUTPUTS_DIR / 'nonprivate_summary.csv'} "
        f"({len(nonprivate_summary)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'achieved_epsilon_summary.csv'} "
        f"({len(achieved_eps_summary)} rows)"
    )
    print(
        f"Raw predictions (LOCAL ONLY, not committed): "
        f"{DERIVED_DIR / 'oof_predictions.csv'}"
    )


if __name__ == "__main__":
    main()
