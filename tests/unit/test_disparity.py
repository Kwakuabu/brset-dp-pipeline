"""Tests for brset_dp_pipeline.fairness.disparity."""

import numpy as np
import pandas as pd

from brset_dp_pipeline.fairness.disparity import (
    compute_group_metrics,
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    max_min_gap,
)


def _predictions_df(n_per_group=100, seed=0):
    """Group A is constructed to have HIGH sensitivity (P(y_pred=1|y_true=1)
    directly controlled via a Bernoulli draw, not derived indirectly
    from a proba threshold comparison -- avoids the off-by-construction
    trap of deriving sensitivity from a proba range vs. a fixed 0.5
    threshold), Group B LOW sensitivity."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, sensitivity in [("A", 0.9), ("B", 0.3)]:
        y_true = rng.integers(0, 2, n_per_group)
        correct_positive = rng.uniform(0, 1, n_per_group) < sensitivity
        y_pred = np.where(
            y_true == 1,
            correct_positive.astype(int),
            (rng.uniform(0, 1, n_per_group) < 0.1).astype(int),
        )  # small FPR
        y_proba = np.where(
            y_pred == 1,
            rng.uniform(0.5, 1.0, n_per_group),
            rng.uniform(0.0, 0.5, n_per_group),
        )
        for yt, yp, ypr in zip(y_true, y_pred, y_proba):
            rows.append({"group": group, "y_true": yt, "y_pred": yp, "y_proba": ypr})
    return pd.DataFrame(rows)


def test_compute_group_metrics_one_row_per_group():
    df = _predictions_df()
    gm = compute_group_metrics(df, "group")
    assert set(gm["group"]) == {"A", "B"}
    assert len(gm) == 2


def test_stable_flag_present():
    df = _predictions_df(n_per_group=100)
    gm = compute_group_metrics(df, "group")
    assert gm["stable"].all()  # 100 per group, balanced classes -> stable


def test_equal_opportunity_difference_detects_constructed_sensitivity_gap():
    df = _predictions_df()
    gm = compute_group_metrics(df, "group")
    gap = equal_opportunity_difference(gm)
    assert gap > 0.2  # constructed 0.9 vs 0.4 sensitivity


def test_equalized_odds_difference_at_least_tpr_gap():
    df = _predictions_df()
    gm = compute_group_metrics(df, "group")
    eo_gap = equal_opportunity_difference(gm)
    eod_gap = equalized_odds_difference(gm)
    assert eod_gap >= eo_gap - 1e-9


def test_demographic_parity_difference_is_descriptive_not_crashing():
    df = _predictions_df()
    gm = compute_group_metrics(df, "group")
    dpd = demographic_parity_difference(gm)
    assert dpd == dpd  # not NaN, both groups present


def test_max_min_gap_identifies_best_worst_group():
    df = _predictions_df()
    gm = compute_group_metrics(df, "group")
    result = max_min_gap(gm, "sensitivity", "group")
    assert result["best_group"] == "A"
    assert result["worst_group"] == "B"
    assert result["gap"] > 0


def test_max_min_gap_excludes_unstable_groups():
    df = _predictions_df(n_per_group=100)
    # inject a tiny, unstable third group
    tiny = pd.DataFrame(
        {
            "group": ["C"] * 3,
            "y_true": [1, 1, 0],
            "y_pred": [1, 0, 0],
            "y_proba": [0.6, 0.4, 0.3],
        }
    )
    df_with_tiny = pd.concat([df, tiny], ignore_index=True)
    gm = compute_group_metrics(df_with_tiny, "group")
    assert not gm.loc[gm["group"] == "C", "stable"].iloc[0]
    result = max_min_gap(gm, "sensitivity", "group")
    assert (
        result["worst_group"] != "C"
    )  # tiny unstable group must not drive the headline gap
    assert result["n_stable_groups"] == 2
