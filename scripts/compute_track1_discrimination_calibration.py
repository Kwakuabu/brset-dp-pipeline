#!/usr/bin/env python3
"""Computes the full threshold-independent discrimination/calibration
metric set (ROC-AUC, PR-AUC, Brier score, calibration intercept/slope,
expected calibration error) plus fixed-threshold and Youden-calibrated
sensitivity/specificity for Track 1, both non-private and DP, using
brset_dp_pipeline.fairness.metrics.compute_clinical_metrics -- the
same metric implementation already used for Track 2 (Part C) and the
fairness analyses, not a new one. No retraining: uses the already-
saved y_proba in the existing OOF artifacts.

Pools all 3 seeds per (architecture, epsilon-or-nonprivate) config,
matching scripts/run_fairness_corrected.py's pooling convention.
"""
import pandas as pd

from brset_dp_pipeline.fairness.metrics import compute_clinical_metrics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "data" / "derived" / "track1_raw" / "oof_predictions.csv"
DP_RECAL_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
NONPRIV_RECAL_PATH = (
    REPO_ROOT
    / "data"
    / "derived"
    / "track1_nonprivate_threshold_recalibrated_raw"
    / "oof_predictions.csv"
)
OUTPUTS_DIR = REPO_ROOT / "outputs" / "track1_formal_dp"

ARCHITECTURES = ["logistic", "mlp"]
EPSILONS = [1.0, 2.0, 4.0, 8.0]


def main():
    baseline = pd.read_csv(BASELINE_PATH, dtype={"target_epsilon": str})
    dp_recal = pd.read_csv(DP_RECAL_PATH, dtype={"target_epsilon": str})
    nonpriv_recal = pd.read_csv(NONPRIV_RECAL_PATH)

    rows = []
    for arch in ARCHITECTURES:
        # non-private, default threshold
        sub = baseline[
            (baseline["architecture"] == arch)
            & (baseline["target_epsilon"] == "nonprivate")
        ]
        m = compute_clinical_metrics(sub["y_true"], sub["y_pred"], sub["y_proba"])
        m.update(
            {
                "architecture": arch,
                "config": "nonprivate",
                "threshold_policy": "fixed_threshold",
            }
        )
        rows.append(m)

        # non-private, Youden-calibrated
        sub = nonpriv_recal[nonpriv_recal["architecture"] == arch]
        m = compute_clinical_metrics(
            sub["y_true"], sub["y_pred_nested_threshold"], sub["y_proba"]
        )
        m.update(
            {
                "architecture": arch,
                "config": "nonprivate",
                "threshold_policy": "youden_calibrated",
            }
        )
        rows.append(m)

        for eps in EPSILONS:
            # DP, default threshold
            sub = baseline[
                (baseline["architecture"] == arch)
                & (baseline["target_epsilon"].astype(str) == str(eps))
            ]
            m = compute_clinical_metrics(sub["y_true"], sub["y_pred"], sub["y_proba"])
            m.update(
                {
                    "architecture": arch,
                    "config": f"eps_{eps}",
                    "threshold_policy": "fixed_threshold",
                }
            )
            rows.append(m)

            # DP, Youden-calibrated
            sub = dp_recal[
                (dp_recal["architecture"] == arch)
                & (dp_recal["target_epsilon"].astype(str) == str(eps))
            ]
            m = compute_clinical_metrics(
                sub["y_true"], sub["y_pred_nested_threshold"], sub["y_proba"]
            )
            m.update(
                {
                    "architecture": arch,
                    "config": f"eps_{eps}",
                    "threshold_policy": "youden_calibrated",
                }
            )
            rows.append(m)

    result = pd.DataFrame(rows)
    # reorder columns for readability
    lead_cols = ["architecture", "config", "threshold_policy"]
    result = result[lead_cols + [c for c in result.columns if c not in lead_cols]]
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUTS_DIR / "discrimination_calibration_summary.csv", index=False)
    print(
        f"Wrote {OUTPUTS_DIR / 'discrimination_calibration_summary.csv'} "
        f"({len(result)} rows)"
    )


if __name__ == "__main__":
    main()
