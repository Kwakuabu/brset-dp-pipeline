#!/usr/bin/env python3
"""Phase 8 follow-up: expanded shared-model fairness analysis, closing
out two gaps in the initial Phase 8 fairness pass
(docs/audit/remediation_plan.md Phase 8):

1. Covers BOTH architectures (logistic and mlp), not just logistic.
2. Covers the FULL Track 1 epsilon grid (1.0, 2.0, 4.0, 8.0), not just
   one illustrative epsilon.
3. Uses the THRESHOLD-CALIBRATED predictions
   (scripts/run_track1_threshold_recalibrated.py) for every DP
   configuration, not the default 0.5 threshold -- the initial pass's
   default-threshold predictions were degenerate (~0 sensitivity for
   nearly every DP config), which would have made every fairness gap
   trivially ~0 for the wrong reason (a non-functional classifier, not
   equalized performance). Using calibrated thresholds is what makes
   this fairness comparison scientifically meaningful.

Demographics are attached to already-produced predictions AFTER
prediction (brset_dp_pipeline/fairness/attach.py) -- this script never
refits a model. Only aggregate, patient-free group-level statistics
are written under outputs/fairness/ (safe to commit).
"""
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
    bootstrap_p_value,
)
from brset_dp_pipeline.statistics.multiplicity import holm_correction

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK1_BASELINE_OOF_PATH = (
    REPO_ROOT / "data" / "derived" / "track1_raw" / "oof_predictions.csv"
)
TRACK1_RECAL_OOF_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
PATIENT_TABLE_PATH = REPO_ROOT / "data" / "derived" / "real_patient_table.parquet"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "fairness"

ARCHITECTURES = ["logistic", "mlp"]
EPSILONS = [1.0, 2.0, 4.0, 8.0]
SINGLE_NOISE_SEED = 1001
N_BOOT = 300


def sensitivity_metric(group_df: pd.DataFrame) -> float:
    y_true, y_pred = group_df["y_true"].values, group_df["y_pred"].values
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def load_configs() -> dict:
    """Returns {config_label: DataFrame with y_true/y_pred/y_proba/
    patient_group_id} for every (architecture, nonprivate-or-epsilon)
    combination this script covers."""
    baseline = pd.read_csv(TRACK1_BASELINE_OOF_PATH, dtype={"target_epsilon": str})
    recal = pd.read_csv(TRACK1_RECAL_OOF_PATH, dtype={"target_epsilon": str})

    configs = {}
    for arch in ARCHITECTURES:
        mask = (
            (baseline["architecture"] == arch)
            & (baseline["target_epsilon"] == "nonprivate")
            & (baseline["noise_seed"] == SINGLE_NOISE_SEED)
        )
        sub = baseline[mask].copy()
        if not sub.empty:
            configs[f"{arch}_nonprivate"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]

        for eps in EPSILONS:
            mask = (recal["architecture"] == arch) & (
                recal["target_epsilon"].astype(str) == str(eps)
            )
            sub = recal[mask].copy()
            if sub.empty:
                continue
            sub = sub.rename(columns={"y_pred_nested_threshold": "y_pred"})
            configs[f"{arch}_eps_{eps}"] = sub[
                ["patient_group_id", "y_true", "y_pred", "y_proba"]
            ]
    return configs


def main():
    configs = load_configs()
    patient_df = pd.read_parquet(PATIENT_TABLE_PATH).set_index(
        "patient_group_id", drop=False
    )
    schemes = build_fairness_groups(patient_df)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    all_group_metrics = []
    all_gap_rows = []

    for label, config_oof in configs.items():
        architecture = label.split("_", 1)[0]
        print(
            f"[fairness-expanded] {label}: {len(config_oof)} predictions, "
            f"{config_oof['patient_group_id'].nunique()} unique patients",
            flush=True,
        )

        gap_pvals = {}
        for scheme_name, scheme in schemes.items():
            annotated = attach_group_labels(config_oof, scheme.labels, scheme_name)
            group_metrics = compute_group_metrics(annotated, scheme_name)
            group_metrics["config"] = label
            group_metrics["scheme"] = scheme_name
            group_metrics["architecture"] = architecture
            all_group_metrics.append(group_metrics)

            eo_gap = equal_opportunity_difference(group_metrics)
            dp_gap = demographic_parity_difference(group_metrics)
            eodds_gap = equalized_odds_difference(group_metrics)
            sens_gap_info = max_min_gap(group_metrics, "sensitivity", scheme_name)

            boot = bootstrap_gap_directly(
                annotated, scheme_name, sensitivity_metric, n_boot=N_BOOT, random_seed=1
            )
            p_val = bootstrap_p_value(boot["boot_distribution"])
            gap_pvals[scheme_name] = p_val

            all_gap_rows.append(
                {
                    "config": label,
                    "scheme": scheme_name,
                    "architecture": architecture,
                    "equal_opportunity_gap": (
                        round(eo_gap, 4) if eo_gap == eo_gap else None
                    ),
                    "demographic_parity_gap": (
                        round(dp_gap, 4) if dp_gap == dp_gap else None
                    ),
                    "equalized_odds_gap": (
                        round(eodds_gap, 4) if eodds_gap == eodds_gap else None
                    ),
                    "sensitivity_gap_point_estimate": (
                        round(boot["point_estimate"], 4)
                        if boot["point_estimate"] == boot["point_estimate"]
                        else None
                    ),
                    "sensitivity_gap_ci_lower": (
                        round(boot["ci_lower"], 4)
                        if boot["ci_lower"] == boot["ci_lower"]
                        else None
                    ),
                    "sensitivity_gap_ci_upper": (
                        round(boot["ci_upper"], 4)
                        if boot["ci_upper"] == boot["ci_upper"]
                        else None
                    ),
                    "sensitivity_gap_best_group": sens_gap_info["best_group"],
                    "sensitivity_gap_worst_group": sens_gap_info["worst_group"],
                    "n_stable_groups": sens_gap_info["n_stable_groups"],
                    "bootstrap_p_value_unadjusted": (
                        round(p_val, 6) if p_val == p_val else None
                    ),
                    "n_boot": N_BOOT,
                }
            )
            print(f"  [{label}] scheme={scheme_name} done", flush=True)

        scheme_names = list(gap_pvals.keys())
        raw_p = [gap_pvals[s] for s in scheme_names]
        adjusted_p = holm_correction(raw_p)
        adj_map = dict(zip(scheme_names, adjusted_p))
        for row in all_gap_rows:
            if row["config"] == label:
                row["bootstrap_p_value_holm_adjusted"] = round(
                    adj_map[row["scheme"]], 6
                )

    group_metrics_df = pd.concat(all_group_metrics, ignore_index=True)
    gap_summary_df = pd.DataFrame(all_gap_rows)

    group_metrics_df.to_csv(
        OUTPUTS_DIR / "subgroup_metrics_summary_expanded.csv", index=False
    )
    gap_summary_df.to_csv(OUTPUTS_DIR / "gap_summary_expanded.csv", index=False)

    print(
        f"\nWrote {OUTPUTS_DIR / 'subgroup_metrics_summary_expanded.csv'} "
        f"({len(group_metrics_df)} rows)"
    )
    print(
        f"Wrote {OUTPUTS_DIR / 'gap_summary_expanded.csv'} ({len(gap_summary_df)} rows)"
    )


if __name__ == "__main__":
    main()
