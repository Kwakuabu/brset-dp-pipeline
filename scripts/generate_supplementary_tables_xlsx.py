#!/usr/bin/env python3
"""Packages every supplementary CSV listed in
manuscript/draft_for_human_review/supplementary_index.md into one
workbook, manuscript/draft_for_human_review/supplementary_tables.xlsx
-- one sheet per file, sheet order matching the index. Superseded
material (outputs/superseded_threshold_mismatch/,
outputs/legacy_pre_methodology_v2/) is deliberately excluded: the
index lists those only for provenance, not as supplementary results.
"""
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"

# (sheet_name, relative path under outputs/) -- sheet names truncated
# to Excel's 31-char limit, kept unique.
SHEETS = [
    ("T1_fixed_per_seed", "track1_formal_dp/summary.csv"),
    ("T1_nonpriv_per_seed", "track1_formal_dp/nonprivate_summary.csv"),
    ("T1_achieved_epsilon", "track1_formal_dp/achieved_epsilon_summary.csv"),
    (
        "T1_recal_per_seed",
        "track1_formal_dp/threshold_recalibrated_summary_per_seed.csv",
    ),
    (
        "T1_recal_seed_agg",
        "track1_formal_dp/threshold_recalibrated_summary.csv",
    ),
    (
        "T1_recal_thresholds",
        "track1_formal_dp/threshold_recalibrated_thresholds.csv",
    ),
    (
        "T1_nonpriv_recal_per_seed",
        "track1_formal_dp/nonprivate_threshold_recalibrated_summary_per_seed.csv",
    ),
    (
        "T1_nonpriv_recal_seed_agg",
        "track1_formal_dp/nonprivate_threshold_recalibrated_summary.csv",
    ),
    (
        "T1_nonpriv_recal_thresholds",
        "track1_formal_dp/nonprivate_threshold_recalibrated_thresholds.csv",
    ),
    (
        "T1_discrim_calib_summary",
        "track1_formal_dp/discrimination_calibration_summary.csv",
    ),
    ("T2_full_summary", "track2_perturbation_robustness/full/summary.csv"),
    (
        "T2_full_composition",
        "track2_perturbation_robustness/full/composition_summary.csv",
    ),
    (
        "T2_full_discrim_per_rep",
        "track2_perturbation_robustness/full/discrimination_calibration_per_replicate.csv",
    ),
    (
        "T2_full_discrim_summary",
        "track2_perturbation_robustness/full/discrimination_calibration_summary.csv",
    ),
    ("T2_reduced_summary", "track2_perturbation_robustness/summary.csv"),
    (
        "T2_reduced_composition",
        "track2_perturbation_robustness/composition_summary.csv",
    ),
    (
        "Fair_fixed_gap",
        "fairness_corrected/fixed_threshold/gap_summary.csv",
    ),
    (
        "Fair_fixed_subgroup",
        "fairness_corrected/fixed_threshold/subgroup_metrics_summary.csv",
    ),
    (
        "Fair_youden_gap",
        "fairness_corrected/youden_calibrated/gap_summary.csv",
    ),
    (
        "Fair_youden_subgroup",
        "fairness_corrected/youden_calibrated/subgroup_metrics_summary.csv",
    ),
]


def main():
    out_path = DRAFT_DIR / "supplementary_tables.xlsx"
    seen_names = set()
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, rel_path in SHEETS:
            assert len(sheet_name) <= 31, sheet_name
            assert sheet_name not in seen_names, sheet_name
            seen_names.add(sheet_name)
            csv_path = OUTPUTS_DIR / rel_path
            if not csv_path.exists():
                raise FileNotFoundError(csv_path)
            df = pd.read_csv(csv_path)
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"[supplementary-xlsx] {sheet_name} <- {rel_path} ({len(df)} rows)")
    print(f"Wrote {out_path} ({len(SHEETS)} sheets)")


if __name__ == "__main__":
    main()
