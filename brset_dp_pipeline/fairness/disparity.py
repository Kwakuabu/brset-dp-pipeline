"""Per-group metric aggregation and fairness disparity measures
(Problem F). Operates on predictions from ONE shared model (the
oof_runner / dpsgd_runner / perturbation_runner output), with
demographic attributes attached AFTER prediction -- never on
per-subgroup-trained models (Problem A).

Primary endpoints for this screening task (Problem F.2): sensitivity
disparity and false-negative-rate disparity are treated as PRIMARY,
per the explicit instruction that a screening task should prioritize
these unless another choice is explained. All other metrics are
reported but are not the primary basis for a "fairness concern"
statement -- see docs/methodology/fairness_evaluation.md Sec 3.
"""
import pandas as pd

from brset_dp_pipeline.fairness.metrics import compute_clinical_metrics
from brset_dp_pipeline.fairness.taxonomy import (MIN_CLASS_N, MIN_SUBGROUP_N,
                                                  subgroup_stability)

PRIMARY_FAIRNESS_METRICS = ["sensitivity", "false_negative_rate"]


def compute_group_metrics(predictions_with_groups: pd.DataFrame, group_col: str,
                          y_true_col: str = "y_true", y_pred_col: str = "y_pred",
                          y_proba_col: str = "y_proba") -> pd.DataFrame:
    """predictions_with_groups: one row per (patient, fold-replicate)
    prediction, with a group_col already attached (demographics joined
    AFTER prediction -- see brset_dp_pipeline.fairness.attach). Returns
    one row per group with the full clinical metric set plus a
    'stable' flag from the prespecified minimum-N rule."""
    rows = []
    for group_name, g in predictions_with_groups.groupby(group_col, observed=True):
        m = compute_clinical_metrics(g[y_true_col], g[y_pred_col],
                                     g[y_proba_col] if y_proba_col in g else None)
        m[group_col] = group_name
        rows.append(m)
    result = pd.DataFrame(rows)
    result["stable"] = subgroup_stability(result, "n_positive", "n_negative", "n")
    return result


def demographic_parity_difference(group_metrics: pd.DataFrame,
                                   rate_col: str = "prediction_positive_rate") -> float:
    """Max - min prediction-positive rate across groups. Explicitly
    DESCRIPTIVE (Problem F.10): a difference here reflects differing
    outcome prevalence as much as it reflects model behaviour, and is
    not by itself evidence of discriminatory unfairness -- see
    docs/methodology/fairness_evaluation.md Sec 4."""
    vals = group_metrics[rate_col].dropna()
    return float(vals.max() - vals.min()) if len(vals) >= 2 else float("nan")


def equal_opportunity_difference(group_metrics: pd.DataFrame) -> float:
    """Max - min sensitivity (TPR) across groups -- PRIMARY endpoint
    for this screening task."""
    vals = group_metrics["sensitivity"].dropna()
    return float(vals.max() - vals.min()) if len(vals) >= 2 else float("nan")


def equalized_odds_difference(group_metrics: pd.DataFrame) -> float:
    """max(TPR gap, FPR gap) across groups."""
    tpr_gap = equal_opportunity_difference(group_metrics)
    fpr_vals = group_metrics["false_positive_rate"].dropna()
    fpr_gap = float(fpr_vals.max() - fpr_vals.min()) if len(fpr_vals) >= 2 else float("nan")
    gaps = [g for g in (tpr_gap, fpr_gap) if g == g]  # drop NaN
    return max(gaps) if gaps else float("nan")


def max_min_gap(group_metrics: pd.DataFrame, metric_col: str, group_col: str) -> dict:
    """Max-min gap for a single clinical metric, with the identity of
    the best/worst group -- for PRE-SPECIFIED metrics only (Problem
    F.1: 'prespecify primary fairness endpoints'), not for every metric
    computed. Only STABLE groups are used to identify best/worst
    (Problem E.5: unstable estimates are reported but should not drive
    headline gap claims). group_col must be passed explicitly (the
    column name used when compute_group_metrics() was called), never
    guessed from dtype."""
    stable = group_metrics[group_metrics["stable"]]
    vals = stable[metric_col].dropna()
    if len(vals) < 2:
        return {"gap": float("nan"), "best_group": None, "worst_group": None,
                "n_stable_groups": len(vals)}
    idx_max = vals.idxmax()
    idx_min = vals.idxmin()
    return {
        "gap": float(vals[idx_max] - vals[idx_min]),
        "best_group": stable.loc[idx_max, group_col],
        "worst_group": stable.loc[idx_min, group_col],
        "n_stable_groups": len(vals),
    }
