#!/usr/bin/env python3
"""Phase 8, step 4: shared-model fairness analysis on Track 1's
out-of-fold predictions.

Uses the LOGISTIC architecture's predictions at two configurations:
the non-private baseline and target_epsilon=2.0 -- epsilon=2.0 is used
here purely as ONE ILLUSTRATIVE OPERATING POINT for this analysis, not
a recommendation (see docs/methodology/privacy_threat_model.md Sec 7).
Demographics are attached to these predictions AFTER prediction
(brset_dp_pipeline/fairness/attach.py) -- this script never refits a
model.

Only aggregate, patient-free group-level statistics are written under
outputs/fairness/ (safe to commit) -- no raw per-patient row is
written by this script.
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
    permutation_gap_p_value,
)
from brset_dp_pipeline.statistics.multiplicity import holm_correction

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK1_OOF_PATH = REPO_ROOT / "data" / "derived" / "track1_raw" / "oof_predictions.csv"
PATIENT_TABLE_PATH = REPO_ROOT / "data" / "derived" / "real_patient_table.parquet"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "fairness"

ARCHITECTURE = "logistic"
CONFIGS_TO_ANALYSE = [("nonprivate", "nonprivate"), (2.0, "eps_2.0")]
# Restricted to one noise_seed (of the 3 available) to keep the
# bootstrap tractable -- a first background attempt at N_BOOT=1000
# over all 3 seeds' pooled predictions (~127k rows/config) was killed
# by the environment with no output at all (empty log), most likely a
# resource/time ceiling on background jobs. Reduced scope here,
# documented rather than silently retried at the same size.
SINGLE_NOISE_SEED = 1001
N_BOOT = 300
N_PERM = 300


def sensitivity_metric(group_df: pd.DataFrame) -> float:
    y_true, y_pred = group_df["y_true"].values, group_df["y_pred"].values
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def main():
    # dtype forced to str: target_epsilon mixes floats ("2.0") with the
    # literal string "nonprivate" -- letting pandas infer per-chunk
    # dtypes produces an inconsistent mix and a DtypeWarning.
    oof = pd.read_csv(TRACK1_OOF_PATH, dtype={"target_epsilon": str})
    patient_df = pd.read_parquet(PATIENT_TABLE_PATH).set_index(
        "patient_group_id", drop=False
    )
    schemes = build_fairness_groups(patient_df)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    all_group_metrics = []
    all_gap_rows = []

    for target_epsilon, label in CONFIGS_TO_ANALYSE:
        if target_epsilon == "nonprivate":
            mask = (oof["architecture"] == ARCHITECTURE) & (
                oof["target_epsilon"] == "nonprivate"
            )
        else:
            mask = (oof["architecture"] == ARCHITECTURE) & (
                oof["target_epsilon"].astype(str) == str(target_epsilon)
            )
        mask = mask & (oof["noise_seed"] == SINGLE_NOISE_SEED)
        config_oof = oof[mask].copy()
        if config_oof.empty:
            print(f"[fairness] SKIPPED {label}: no matching predictions found")
            continue
        print(
            f"[fairness] {label}: {len(config_oof)} predictions, "
            f"{config_oof['patient_group_id'].nunique()} unique patients"
        )

        gap_pvals = {}
        for scheme_name, scheme in schemes.items():
            annotated = attach_group_labels(config_oof, scheme.labels, scheme_name)
            group_metrics = compute_group_metrics(annotated, scheme_name)
            group_metrics["config"] = label
            group_metrics["scheme"] = scheme_name
            group_metrics["architecture"] = ARCHITECTURE
            all_group_metrics.append(group_metrics)

            eo_gap = equal_opportunity_difference(group_metrics)
            dp_gap = demographic_parity_difference(group_metrics)
            eodds_gap = equalized_odds_difference(group_metrics)
            sens_gap_info = max_min_gap(group_metrics, "sensitivity", scheme_name)

            boot = bootstrap_gap_directly(
                annotated, scheme_name, sensitivity_metric, n_boot=N_BOOT, random_seed=1
            )
            # NOT bootstrap_p_value(boot["boot_distribution"]) -- a
            # max-min gap is non-negative by construction, so its
            # bootstrap (sampling) distribution is almost never
            # centered on zero even when the true gap is tiny, making
            # that test structurally significant regardless of gap
            # size (see permutation_gap_p_value's docstring). The
            # correct test permutes group labels across patients to
            # build a genuine null distribution for this statistic.
            p_val = permutation_gap_p_value(
                annotated, scheme_name, sensitivity_metric, n_perm=N_PERM, random_seed=1
            )
            gap_pvals[scheme_name] = p_val
            print(f"  [{label}] scheme={scheme_name} done", flush=True)

            all_gap_rows.append(
                {
                    "config": label,
                    "scheme": scheme_name,
                    "architecture": ARCHITECTURE,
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
                    "permutation_p_value_unadjusted": (
                        round(p_val, 6) if p_val == p_val else None
                    ),
                    "n_boot": N_BOOT,
                    "n_perm": N_PERM,
                }
            )

        # Holm correction across the 7 schemes' gap tests WITHIN this config
        scheme_names = list(gap_pvals.keys())
        raw_p = [gap_pvals[s] for s in scheme_names]
        adjusted_p = holm_correction(raw_p)
        adj_map = dict(zip(scheme_names, adjusted_p))
        for row in all_gap_rows:
            if row["config"] == label:
                row["permutation_p_value_holm_adjusted"] = round(
                    adj_map[row["scheme"]], 6
                )

    group_metrics_df = pd.concat(all_group_metrics, ignore_index=True)
    gap_summary_df = pd.DataFrame(all_gap_rows)

    group_metrics_df.to_csv(OUTPUTS_DIR / "subgroup_metrics_summary.csv", index=False)
    gap_summary_df.to_csv(OUTPUTS_DIR / "gap_summary.csv", index=False)

    print(
        f"\nWrote {OUTPUTS_DIR / 'subgroup_metrics_summary.csv'} "
        f"({len(group_metrics_df)} rows)"
    )
    print(f"Wrote {OUTPUTS_DIR / 'gap_summary.csv'} ({len(gap_summary_df)} rows)")


if __name__ == "__main__":
    main()
