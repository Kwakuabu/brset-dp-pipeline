# Claim Verification Checklist

Every quantitative or strong interpretive claim in `manuscript_draft.md`'s
Abstract, Results, Discussion, and Conclusion, traced to its exact
source file/columns, threshold policy, architecture, and privacy
track. **Human-author approval status is `PENDING` for every claim
below by default** — this checklist records where a number came from,
not that it has been reviewed and approved for publication.

Claims dependent on `outputs/fairness_corrected/` (still generating at
the time this checklist was written) are marked **[BLOCKED ON
FAIRNESS JOB]** and must be completed — numbers filled in, table rows
added — once that job finishes; do not approve this manuscript with
those rows still blocked.

## Abstract

| # | Exact wording (or close paraphrase, quoted where numeric) | Source file | Columns/rows | Threshold policy | Architecture | Privacy track | Independently verified? | Human approval |
|---|---|---|---|---|---|---|---|---|
| A1 | "DP-SGD sensitivity was near zero for both architectures across every tested epsilon" | `outputs/track1_formal_dp/discrimination_calibration_summary.csv` | `sensitivity` where `threshold_policy=fixed_threshold`, `config` in `eps_1.0..eps_8.0` | fixed_threshold | logistic, mlp | Track 1 (DP) | Yes — values 0.0–0.0003 | PENDING |
| A2 | "ROC-AUC remaining 0.85–0.87" (DP) | same file | `roc_auc` where `threshold_policy=fixed_threshold`, `config` in `eps_*` | fixed_threshold (ROC-AUC is threshold-independent; policy column reflects the row grouping only) | logistic, mlp | Track 1 (DP) | Yes — 0.8512–0.8531 (logistic), 0.8712–0.8722 (mlp) | PENDING |
| A3 | Non-private ROC-AUC "0.88–0.89" | same file | `roc_auc` where `config=nonprivate` | fixed_threshold (grouping only) | logistic, mlp | Track 1 (non-private comparator) | Yes — 0.8818 (logistic), 0.8930 (mlp) | PENDING |
| A4 | Calibrated sensitivity "approximately 0.78–0.85 for DP-SGD" | same file | `sensitivity` where `threshold_policy=youden_calibrated`, `config` in `eps_*` | youden_calibrated | logistic, mlp | Track 1 (DP) | Yes — 0.7836–0.8509 (seed-aggregated: `threshold_recalibrated_summary.csv`) | PENDING |
| A5 | Calibrated sensitivity "0.71–0.79 for the non-private comparator" | same file / `nonprivate_threshold_recalibrated_summary.csv` | `sensitivity_mean` where `prediction_type=nested_calibrated` | youden_calibrated | logistic, mlp | Track 1 (non-private) | Yes — 0.7908 (logistic), 0.7099 (mlp) | PENDING |
| A6 | Track 2 "mean ROC-AUC across the full grid was 0.48–0.57 for all four evaluated architectures" | `outputs/track2_perturbation_robustness/full/discrimination_calibration_summary.csv` | `roc_auc_mean`, grouped by `architecture` | fixed_threshold (grouping only; ROC-AUC threshold-independent) | LogisticRegression, MLP, RandomForest, SVM | Track 2 | Yes — 0.480–0.566 | PENDING |
| A7 | "DP's effect on subgroup sensitivity gaps" direction | `outputs/fairness_corrected/youden_calibrated/gap_summary.csv` | TBD | youden_calibrated | logistic, mlp | Track 1 | **[BLOCKED ON FAIRNESS JOB]** | PENDING |

## Results (Sec 3)

| # | Claim | Source file | Columns/rows | Threshold policy | Architecture | Privacy track | Verified? | Approval |
|---|---|---|---|---|---|---|---|---|
| R1 | Dataset: 8,524 patients, 16,266 images, 7.45% prevalence, 45 patients (0.5%) inconsistent demographics | `outputs/dataset/table1_characteristics.csv` | all rows | n/a | n/a | n/a | Yes | PENDING |
| R2 | DP achieved epsilon within 0.006 of target | `outputs/track1_formal_dp/achieved_epsilon_summary.csv` | `mean` vs `target_epsilon`, all rows | n/a (accountant property) | logistic, mlp | Track 1 | Yes — max deviation 0.0064 (eps=8, logistic) | PENDING |
| R3 | Sec 3.2 all sensitivity/ROC-AUC numbers (fixed and calibrated, both architectures, all epsilons + nonprivate) | `outputs/track1_formal_dp/discrimination_calibration_summary.csv` | full table | both (labelled per row) | logistic, mlp | Track 1, both DP and non-private | Yes | PENDING |
| R4 | Sec 3.3 fairness gap numbers | `outputs/fairness_corrected/{fixed_threshold,youden_calibrated}/gap_summary.csv` | TBD | both | logistic, mlp | Track 1 | **[BLOCKED ON FAIRNESS JOB]** | PENDING |
| R5 | Track 2: per-architecture mean ROC-AUC, sensitivity, specificity, balanced accuracy | `outputs/track2_perturbation_robustness/full/discrimination_calibration_summary.csv` | `roc_auc_mean`, `sensitivity_mean`, `specificity_mean`, `balanced_accuracy_mean`, grouped by `architecture` | fixed_threshold (grouping only) | LogisticRegression, MLP, RandomForest, SVM | Track 2 | Yes — SVM: ROC-AUC 0.495, sensitivity 0.791, specificity 0.221, balanced accuracy 0.506 | PENDING |
| R6 | Random forest "exactly 0.000, at every tested configuration" | `outputs/track2_perturbation_robustness/full/summary.csv` | `sensitivity` where `architecture=RandomForest`, all 30 rows (15 eps x 2 mechanisms) | fixed_threshold | RandomForest | Track 2 | Yes — confirmed all 30 rows are exactly 0.0 | PENDING |

## Discussion (Sec 4)

| # | Claim | Source | Verified? | Approval |
|---|---|---|---|---|
| D1 | "low sensitivity ... primarily reflected decision-threshold miscalibration ... rather than a loss of ranking discrimination" | Inference from R2/R3 (ROC-AUC retained while fixed-threshold sensitivity near 0, calibrated sensitivity recovers) | Yes, as an inference from verified numbers; interpretive framing itself requires human-author sign-off | PENDING |
| D2 | Fairness-axis-specific direction claims (4.3) | `outputs/fairness_corrected/youden_calibrated/gap_summary.csv` | **[BLOCKED ON FAIRNESS JOB]** | PENDING |
| D3 | "no architecture retained ranking ability distinguishable from chance" (Track 2) | R5 above (all four architectures' ROC-AUC 0.48–0.57) | Yes — descriptive claim ("distinguishable from chance for practical purposes") is the human author's interpretive call on the reported means; no formal chance-level hypothesis test was run against a null of 0.5 specifically for this claim — **flagged: consider adding a formal test or softening to "close to" before approval** | PENDING |
| D4 | "support vector machine's ... apparent fixed-threshold advantage ... reflected prediction bias rather than robustness" | R5 (SVM specificity 0.221, balanced accuracy 0.506) | Yes, as a direct reading of the reported numbers | PENDING |

## Conclusion (Sec 6)

| # | Claim | Source | Verified? | Approval |
|---|---|---|---|---|
| C1 | Restates A1–A5 (utility/discrimination summary) | Same as A1–A5 | Yes | PENDING |
| C2 | "DP's effect on subgroup sensitivity gaps was FINDING" | `outputs/fairness_corrected/youden_calibrated/gap_summary.csv` | **[BLOCKED ON FAIRNESS JOB]** — placeholder text must not be left in a submitted manuscript | PENDING |
| C3 | Track 2 "no architecture retaining discriminative ability distinguishable from chance" | Same as D3 | Yes, same caveat as D3 | PENDING |

## Outstanding action before this manuscript can be considered for
human sign-off

1. **Complete all [BLOCKED ON FAIRNESS JOB] rows** once
   `outputs/fairness_corrected/` finishes generating (see
   `docs/audit/final_manuscript_correction_log.md` for live status).
2. Resolve D3/C3's flagged softening (formal chance-level test vs.
   descriptive "close to chance" language) before final approval.
3. Re-run this checklist's verification for any row where the cited
   source file changes after this checklist was written — a stale
   trace is worse than no trace.
