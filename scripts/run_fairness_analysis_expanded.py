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

Checkpointed per (config, scheme) -- 70 combinations (10 configs x 7
schemes). Each combination's dominant cost is bootstrap_gap_directly's
patient-level CI bootstrap (n_boot=300, pre-existing code, unrelated
to this script's own permutation_gap_p_value fix), measured at
roughly 0.86s/replicate for the largest (12-group) scheme on this
dataset -- about 4-5 minutes per combination, ~4-5 hours total. This
execution environment has been observed to kill long-running
background processes at roughly the 30-40 minute mark (see
scripts/run_track2_full.py's docstring for the same finding); without
checkpointing, a run this long would lose most of its progress on
every kill. Re-running this script skips any (config, scheme)
checkpoint that already exists; final combined outputs are written
only once every expected checkpoint is present.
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
TRACK1_RECAL_OOF_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
PATIENT_TABLE_PATH = REPO_ROOT / "data" / "derived" / "real_patient_table.parquet"
OUTPUTS_DIR = REPO_ROOT / "outputs" / "fairness"
CHECKPOINT_DIR = REPO_ROOT / "data" / "derived" / "fairness_expanded_checkpoints"

ARCHITECTURES = ["logistic", "mlp"]
EPSILONS = [1.0, 2.0, 4.0, 8.0]
SINGLE_NOISE_SEED = 1001
N_BOOT = 300
N_PERM = 300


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


def checkpoint_paths(label: str, scheme_name: str) -> tuple[Path, Path]:
    key = f"{label}__{scheme_name}"
    return (
        CHECKPOINT_DIR / f"{key}__gap.json",
        CHECKPOINT_DIR / f"{key}__group_metrics.csv",
    )


def compute_one(label, architecture, config_oof, scheme_name, scheme):
    annotated = attach_group_labels(config_oof, scheme.labels, scheme_name)
    group_metrics = compute_group_metrics(annotated, scheme_name)
    group_metrics["config"] = label
    group_metrics["scheme"] = scheme_name
    group_metrics["architecture"] = architecture

    eo_gap = equal_opportunity_difference(group_metrics)
    dp_gap = demographic_parity_difference(group_metrics)
    eodds_gap = equalized_odds_difference(group_metrics)
    sens_gap_info = max_min_gap(group_metrics, "sensitivity", scheme_name)

    boot = bootstrap_gap_directly(
        annotated, scheme_name, sensitivity_metric, n_boot=N_BOOT, random_seed=1
    )
    # NOT bootstrap_p_value(boot["boot_distribution"]) -- see
    # permutation_gap_p_value's docstring: a max-min gap is
    # non-negative by construction, so testing whether its bootstrap
    # distribution straddles zero is structurally significant
    # regardless of the true gap size. Permuting group labels across
    # patients gives the correct null.
    p_val = permutation_gap_p_value(
        annotated, scheme_name, sensitivity_metric, n_perm=N_PERM, random_seed=1
    )

    gap_row = {
        "config": label,
        "scheme": scheme_name,
        "architecture": architecture,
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
    configs = load_configs()
    patient_df = pd.read_parquet(PATIENT_TABLE_PATH).set_index(
        "patient_group_id", drop=False
    )
    schemes = build_fairness_groups(patient_df)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    combos = [
        (label, architecture, scheme_name)
        for label in configs
        for architecture in [label.split("_", 1)[0]]
        for scheme_name in schemes
    ]
    total = len(combos)
    print(f"[fairness-expanded] {total} (config, scheme) combinations", flush=True)

    for label, architecture, scheme_name in combos:
        gap_path, gm_path = checkpoint_paths(label, scheme_name)
        if gap_path.exists() and gm_path.exists():
            continue
        gap_row, group_metrics = compute_one(
            label, architecture, configs[label], scheme_name, schemes[scheme_name]
        )
        gm_tmp = gm_path.with_suffix(".tmp")
        group_metrics.to_csv(gm_tmp, index=False)
        gm_tmp.rename(gm_path)
        gap_path.write_text(json.dumps(gap_row, indent=2))

        done = sum(
            1
            for label_, _, scheme_ in combos
            if checkpoint_paths(label_, scheme_)[0].exists()
        )
        print(
            f"[fairness-expanded] {label}/{scheme_name} done -- {done}/{total}",
            flush=True,
        )

    done = sum(
        1
        for label_, _, scheme_ in combos
        if checkpoint_paths(label_, scheme_)[0].exists()
    )
    if done < total:
        print(
            f"[fairness-expanded] {total - done} combinations remain -- "
            f"NOT finalizing outputs yet. Re-run this script to resume.",
            flush=True,
        )
        return

    all_gap_rows = []
    all_group_metrics = []
    for label, _architecture, scheme_name in combos:
        gap_path, gm_path = checkpoint_paths(label, scheme_name)
        all_gap_rows.append(json.loads(gap_path.read_text()))
        all_group_metrics.append(pd.read_csv(gm_path))

    # Holm correction per config, across that config's 7 schemes --
    # cheap, so recomputed fresh here rather than checkpointed.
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

    group_metrics_df.to_csv(
        OUTPUTS_DIR / "subgroup_metrics_summary_expanded.csv", index=False
    )
    gap_summary_df.to_csv(OUTPUTS_DIR / "gap_summary_expanded.csv", index=False)

    print(
        f"\n[fairness-expanded] ALL {total} combinations complete. "
        "Final outputs written:"
    )
    print(
        f"  {OUTPUTS_DIR / 'subgroup_metrics_summary_expanded.csv'} "
        f"({len(group_metrics_df)} rows)"
    )
    print(f"  {OUTPUTS_DIR / 'gap_summary_expanded.csv'} ({len(gap_summary_df)} rows)")


if __name__ == "__main__":
    main()
