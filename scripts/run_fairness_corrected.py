#!/usr/bin/env python3
"""Part B of the independent-audit correction: rebuilds the fairness
analysis with LIKE-FOR-LIKE threshold policies on both sides of every
DP-vs-non-private comparison, closing the exact confound identified in
Part A -- the previous fairness pass compared a default-threshold
non-private model against a Youden-calibrated DP model.

Produces TWO separate, never-mixed analyses:

- fixed_threshold: both non-private and DP at the conventional 0.5
  threshold, from data/derived/track1_raw/oof_predictions.csv's
  y_pred column (already default-threshold for both sides).
- youden_calibrated: both non-private and DP under the identical
  nested Youden threshold-calibration policy --
  data/derived/track1_nonprivate_threshold_recalibrated_raw/ and the
  3-seed-extended data/derived/track1_threshold_recalibrated_raw/,
  both using y_pred_nested_threshold.

Each analysis pools all 3 available seeds (matching noise_seed
1001/1002/1003 on the DP side, model_seed 1001/1002/1003 on the
non-private side) into one set of predictions per (architecture,
config) BEFORE the patient-level bootstrap -- exactly like CV
repeat_idx is already pooled, not analyzed as separate strata -- so
seed-to-seed variability is reflected in the reported confidence
intervals rather than silently averaged away or ignored.

Uses the corrected permutation-based gap p-value
(brset_dp_pipeline.statistics.bootstrap.permutation_gap_p_value, see
docs/audit/remediation_plan.md's earlier fix) throughout -- not the
old bootstrap_p_value misapplication.

Checkpointed per (policy, config, scheme) -- see
scripts/run_fairness_analysis_expanded.py for the pattern this
mirrors (this execution environment has been observed to kill
long-running background processes at roughly the 30-40 minute mark).

Every output row carries a threshold_policy column (acceptance
criterion: "Every fairness output includes a threshold_policy
column"). Outputs land under
outputs/fairness_corrected/{fixed_threshold,youden_calibrated}/ --
never mixed into one table.
"""
import json
from pathlib import Path

import pandas as pd

from brset_dp_pipeline.fairness.attach import attach_group_labels
from brset_dp_pipeline.fairness.disparity import (
    compute_group_metrics,
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    max_min_gap,
)
from brset_dp_pipeline.fairness.taxonomy import build_fairness_groups
from brset_dp_pipeline.statistics.bootstrap import (
    bootstrap_gap_directly,
    permutation_gap_p_value,
)
from brset_dp_pipeline.statistics.multiplicity import holm_correction

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK1_BASELINE_OOF_PATH = (
    REPO_ROOT / "data" / "derived" / "track1_raw" / "oof_predictions.csv"
)
TRACK1_DP_RECAL_OOF_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
TRACK1_NONPRIVATE_RECAL_OOF_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_nonprivate_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
PATIENT_TABLE_PATH = REPO_ROOT / "data" / "derived" / "real_patient_table.parquet"
OUTPUTS_ROOT = REPO_ROOT / "outputs" / "fairness_corrected"
CHECKPOINT_ROOT = REPO_ROOT / "data" / "derived" / "fairness_corrected_checkpoints"

ARCHITECTURES = ["logistic", "mlp"]
EPSILONS = [1.0, 2.0, 4.0, 8.0]
SEEDS = [1001, 1002, 1003]
N_BOOT = 300
N_PERM = 300

FIXED_THRESHOLD = "fixed_threshold"
YOUDEN_CALIBRATED = "youden_calibrated"


def sensitivity_metric(group_df: pd.DataFrame) -> float:
    y_true, y_pred = group_df["y_true"].values, group_df["y_pred"].values
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def load_fixed_threshold_configs() -> dict:
    """Both non-private and DP at the default 0.5 threshold, pooled
    across all 3 seeds, from the ORIGINAL Track 1 grid (never
    threshold-recalibrated -- that grid's y_pred column already is the
    default-threshold prediction for both sides)."""
    baseline = pd.read_csv(TRACK1_BASELINE_OOF_PATH, dtype={"target_epsilon": str})
    configs = {}
    for arch in ARCHITECTURES:
        mask = (baseline["architecture"] == arch) & (
            baseline["target_epsilon"] == "nonprivate"
        )
        sub = baseline[mask].copy()
        if not sub.empty:
            configs[f"{arch}_nonprivate"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]
        for eps in EPSILONS:
            mask = (baseline["architecture"] == arch) & (
                baseline["target_epsilon"].astype(str) == str(eps)
            )
            sub = baseline[mask].copy()
            if sub.empty:
                continue
            configs[f"{arch}_eps_{eps}"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]
    return configs


def load_youden_calibrated_configs() -> dict:
    """Both non-private and DP under the identical nested Youden
    policy, pooled across all 3 seeds, using y_pred_nested_threshold
    from each side's threshold-recalibrated artifact."""
    dp_recal = pd.read_csv(TRACK1_DP_RECAL_OOF_PATH, dtype={"target_epsilon": str})
    nonpriv_recal = pd.read_csv(TRACK1_NONPRIVATE_RECAL_OOF_PATH)

    configs = {}
    for arch in ARCHITECTURES:
        mask = nonpriv_recal["architecture"] == arch
        sub = nonpriv_recal[mask].copy()
        if not sub.empty:
            sub = sub.rename(columns={"y_pred_nested_threshold": "y_pred"})
            configs[f"{arch}_nonprivate"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]
        for eps in EPSILONS:
            mask = (dp_recal["architecture"] == arch) & (
                dp_recal["target_epsilon"].astype(str) == str(eps)
            )
            sub = dp_recal[mask].copy()
            if sub.empty:
                continue
            sub = sub.rename(columns={"y_pred_nested_threshold": "y_pred"})
            configs[f"{arch}_eps_{eps}"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]
    return configs


def checkpoint_paths(policy: str, label: str, scheme_name: str) -> tuple[Path, Path]:
    key = f"{policy}__{label}__{scheme_name}"
    return (
        CHECKPOINT_ROOT / f"{key}__gap.json",
        CHECKPOINT_ROOT / f"{key}__group_metrics.csv",
    )


def compute_one(policy, label, architecture, config_oof, scheme_name, scheme):
    annotated = attach_group_labels(config_oof, scheme.labels, scheme_name)
    group_metrics = compute_group_metrics(annotated, scheme_name)
    group_metrics["config"] = label
    group_metrics["scheme"] = scheme_name
    group_metrics["architecture"] = architecture
    group_metrics["threshold_policy"] = policy

    eo_gap = equal_opportunity_difference(group_metrics)
    dp_gap = demographic_parity_difference(group_metrics)
    eodds_gap = equalized_odds_difference(group_metrics)
    sens_gap_info = max_min_gap(group_metrics, "sensitivity", scheme_name)

    boot = bootstrap_gap_directly(
        annotated, scheme_name, sensitivity_metric, n_boot=N_BOOT, random_seed=1
    )
    p_val = permutation_gap_p_value(
        annotated, scheme_name, sensitivity_metric, n_perm=N_PERM, random_seed=1
    )

    n_patients = int(annotated["patient_group_id"].nunique())
    n_positive = int((annotated["y_true"] == 1).sum())

    gap_row = {
        "threshold_policy": policy,
        "config": label,
        "scheme": scheme_name,
        "architecture": architecture,
        "n_patients": n_patients,
        "n_positive": n_positive,
        "equal_opportunity_gap": round(eo_gap, 4) if eo_gap == eo_gap else None,
        "demographic_parity_gap": round(dp_gap, 4) if dp_gap == dp_gap else None,
        "equalized_odds_gap": round(eodds_gap, 4) if eodds_gap == eodds_gap else None,
        "sensitivity_gap_point_estimate": (
            round(boot["point_estimate"], 4)
            if boot["point_estimate"] == boot["point_estimate"]
            else None
        ),
        "sensitivity_gap_ci_lower": (
            round(boot["ci_lower"], 4) if boot["ci_lower"] == boot["ci_lower"] else None
        ),
        "sensitivity_gap_ci_upper": (
            round(boot["ci_upper"], 4) if boot["ci_upper"] == boot["ci_upper"] else None
        ),
        "sensitivity_gap_best_group": sens_gap_info["best_group"],
        "sensitivity_gap_worst_group": sens_gap_info["worst_group"],
        "n_stable_groups": sens_gap_info["n_stable_groups"],
        "permutation_p_value_unadjusted": round(p_val, 6) if p_val == p_val else None,
        "n_boot": N_BOOT,
        "n_perm": N_PERM,
    }
    return gap_row, group_metrics


def main():
    patient_df = pd.read_parquet(PATIENT_TABLE_PATH).set_index(
        "patient_group_id", drop=False
    )
    schemes = build_fairness_groups(patient_df)

    policy_configs = {
        FIXED_THRESHOLD: load_fixed_threshold_configs(),
        YOUDEN_CALIBRATED: load_youden_calibrated_configs(),
    }

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    for policy in policy_configs:
        (OUTPUTS_ROOT / policy).mkdir(parents=True, exist_ok=True)

    combos = [
        (policy, label, label.split("_", 1)[0], scheme_name)
        for policy, configs in policy_configs.items()
        for label in configs
        for scheme_name in schemes
    ]
    total = len(combos)
    print(
        f"[fairness-corrected] {total} (policy, config, scheme) combinations",
        flush=True,
    )

    for policy, label, architecture, scheme_name in combos:
        gap_path, gm_path = checkpoint_paths(policy, label, scheme_name)
        if gap_path.exists() and gm_path.exists():
            continue
        config_oof = policy_configs[policy][label]
        gap_row, group_metrics = compute_one(
            policy, label, architecture, config_oof, scheme_name, schemes[scheme_name]
        )
        gm_tmp = gm_path.with_suffix(".tmp")
        group_metrics.to_csv(gm_tmp, index=False)
        gm_tmp.rename(gm_path)
        gap_path.write_text(json.dumps(gap_row, indent=2))

        done = sum(
            1 for p_, l_, _a_, s_ in combos if checkpoint_paths(p_, l_, s_)[0].exists()
        )
        print(
            f"[fairness-corrected] {policy}/{label}/{scheme_name} done -- "
            f"{done}/{total}",
            flush=True,
        )

    done = sum(
        1 for p_, l_, _a_, s_ in combos if checkpoint_paths(p_, l_, s_)[0].exists()
    )
    if done < total:
        print(
            f"[fairness-corrected] {total - done} combinations remain -- "
            f"NOT finalizing outputs yet. Re-run this script to resume.",
            flush=True,
        )
        return

    for policy in policy_configs:
        policy_combos = [
            (label_, scheme_) for (p_, label_, _a, scheme_) in combos if p_ == policy
        ]
        all_gap_rows, all_group_metrics = [], []
        for label, scheme_name in policy_combos:
            gap_path, gm_path = checkpoint_paths(policy, label, scheme_name)
            all_gap_rows.append(json.loads(gap_path.read_text()))
            all_group_metrics.append(pd.read_csv(gm_path))

        by_config: dict = {}
        for row in all_gap_rows:
            by_config.setdefault(row["config"], []).append(row)
        for _label, rows in by_config.items():
            raw_p = [r["permutation_p_value_unadjusted"] for r in rows]
            adjusted_p = holm_correction(raw_p)
            for row, adj in zip(rows, adjusted_p):
                row["permutation_p_value_holm_adjusted"] = round(adj, 6)

        group_metrics_df = pd.concat(all_group_metrics, ignore_index=True)
        gap_summary_df = pd.DataFrame(all_gap_rows)

        out_dir = OUTPUTS_ROOT / policy
        group_metrics_df.to_csv(out_dir / "subgroup_metrics_summary.csv", index=False)
        gap_summary_df.to_csv(out_dir / "gap_summary.csv", index=False)
        print(f"\n[fairness-corrected] {policy}: wrote {out_dir}")
        print(f"  subgroup_metrics_summary.csv ({len(group_metrics_df)} rows)")
        print(f"  gap_summary.csv ({len(gap_summary_df)} rows)")

    print(f"\n[fairness-corrected] ALL {total} combinations complete.")


if __name__ == "__main__":
    main()
