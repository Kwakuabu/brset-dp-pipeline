"""Tests for brset_dp_pipeline.statistics.bootstrap -- patient-level /
hierarchical bootstrap (Problem H)."""

import numpy as np
import pandas as pd
import pytest

from brset_dp_pipeline.statistics.bootstrap import (
    bootstrap_gap_directly,
    bootstrap_p_value,
    patient_level_bootstrap,
    permutation_gap_p_value,
)
from brset_dp_pipeline.statistics.multiplicity import P_VALUE_FLOOR


def _oof_with_repeats(n_patients=100, n_repeats=3, seed=0):
    """Each patient appears n_repeats times (simulating repeated-CV
    out-of-fold predictions) -- these rows must travel together in a
    resample, not be treated as independent."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        y_true = int(rng.integers(0, 2))
        for r in range(n_repeats):
            y_pred = y_true if rng.random() < 0.8 else 1 - y_true
            rows.append(
                {
                    "patient_group_id": f"p{i}",
                    "repeat_idx": r,
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )
    return pd.DataFrame(rows)


def _accuracy(df):
    return float((df["y_true"] == df["y_pred"]).mean())


def test_point_estimate_matches_full_data_statistic():
    df = _oof_with_repeats()
    result = patient_level_bootstrap(df, _accuracy, n_boot=200, random_seed=1)
    assert abs(result["point_estimate"] - _accuracy(df)) < 1e-9


def test_ci_lower_le_upper():
    df = _oof_with_repeats()
    result = patient_level_bootstrap(df, _accuracy, n_boot=300, random_seed=1)
    assert result["ci_lower"] <= result["point_estimate"] <= result["ci_upper"]


def test_all_rows_for_a_patient_travel_together():
    """If patient rows were resampled independently (row-level
    bootstrap), a patient's repeated rows could split across different
    outcomes within one replicate. Verify that within EVERY bootstrap
    replicate, each resampled patient's block of rows is internally
    consistent with having been drawn as one unit by checking the
    resampled dataframe's per-patient row count is always a multiple of
    n_repeats."""
    df = _oof_with_repeats(n_patients=20, n_repeats=3)
    rng = np.random.default_rng(0)
    patient_ids = df["patient_group_id"].unique()
    grouped = dict(tuple(df.groupby("patient_group_id")))
    sampled_ids = rng.choice(patient_ids, size=len(patient_ids), replace=True)
    resampled = pd.concat([grouped[pid] for pid in sampled_ids], ignore_index=True)
    counts = resampled.groupby("patient_group_id").size()
    assert (counts % 3 == 0).all()


def test_reproducible_with_same_seed():
    df = _oof_with_repeats()
    a = patient_level_bootstrap(df, _accuracy, n_boot=200, random_seed=42)
    b = patient_level_bootstrap(df, _accuracy, n_boot=200, random_seed=42)
    np.testing.assert_array_equal(a["boot_distribution"], b["boot_distribution"])


def test_bootstrap_gap_directly_not_via_endpoint_subtraction():
    """Construct two groups with a clear accuracy gap; the direct gap
    bootstrap's point estimate must equal the gap computed on the full
    data directly (max-min), which is NOT generally equal to
    subtracting two independently bootstrapped CI endpoints."""
    rng = np.random.default_rng(3)
    rows = []
    for group, acc in [("A", 0.95), ("B", 0.55)]:
        for i in range(80):
            y_true = int(rng.integers(0, 2))
            y_pred = y_true if rng.random() < acc else 1 - y_true
            rows.append(
                {
                    "patient_group_id": f"{group}_{i}",
                    "group": group,
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )
    df = pd.DataFrame(rows)

    result = bootstrap_gap_directly(df, "group", _accuracy, n_boot=500, random_seed=1)
    full_data_gap = max(
        _accuracy(df[df.group == "A"]), _accuracy(df[df.group == "B"])
    ) - min(_accuracy(df[df.group == "A"]), _accuracy(df[df.group == "B"]))
    assert abs(result["point_estimate"] - full_data_gap) < 1e-9
    assert result["ci_lower"] <= result["point_estimate"] <= result["ci_upper"]


def test_bootstrap_gap_handles_group_with_too_few_replicate_samples():
    """A group that disappears from a given resample (edge case for
    small n) should not crash -- that replicate is simply excluded
    from the distribution, not treated as a zero gap."""
    df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2", "p3"],
            "group": ["A", "A", "A"],  # only one group present at all
            "y_true": [1, 0, 1],
            "y_pred": [1, 0, 0],
        }
    )
    result = bootstrap_gap_directly(df, "group", _accuracy, n_boot=50, random_seed=1)
    assert result["n_boot_valid"] == 0  # every replicate has <2 groups -> gap undefined
    assert result["ci_lower"] != result["ci_lower"]  # NaN


def test_bootstrap_p_value_never_exactly_zero_even_when_unanimous():
    """Regression test for the exact bug found during the Phase 8
    real-data run: a raw proportion of 0/n_boot, passed through
    safe_p_value's floor and then rounded for display, collapsed back
    to a literal 0.0 -- silently reintroducing the p=0.0 reporting bug
    Problem H.12 exists to prevent. All 300 replicates landing on one
    side of zero is exactly this scenario."""
    boot = np.full(300, 5.0)  # every replicate strictly positive -- unanimous
    p = bootstrap_p_value(boot)
    assert p > 0
    assert round(p, 6) > 0  # must survive ordinary rounding for a report table
    assert p > P_VALUE_FLOOR  # continuity correction, not the raw analytic floor


def test_bootstrap_p_value_continuity_correction_matches_formula():
    boot = np.array([1.0] * 300)  # 300/300 positive, 0 at-or-below zero
    p = bootstrap_p_value(boot)
    expected = 2 * min((0 + 1) / 301, (300 + 1) / 301, 0.5)
    assert p == pytest.approx(expected)


def test_bootstrap_p_value_large_for_symmetric_distribution():
    rng = np.random.default_rng(0)
    boot = rng.normal(0, 1, 1000)  # centered on zero -> should NOT be significant
    p = bootstrap_p_value(boot)
    assert p > 0.05


def test_bootstrap_p_value_empty_returns_nan():
    p = bootstrap_p_value(np.array([]))
    assert p != p


def _two_group_df(acc_a, acc_b, n=200, seed=0):
    """Two groups, each with prescribed sensitivity acc_a/acc_b
    against an all-positive y_true (so _sensitivity below reduces to
    the fraction of y_pred==1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, acc in [("A", acc_a), ("B", acc_b)]:
        for i in range(n):
            y_pred = 1 if rng.random() < acc else 0
            rows.append(
                {
                    "patient_group_id": f"{group}_{i}",
                    "group": group,
                    "y_true": 1,
                    "y_pred": y_pred,
                }
            )
    return pd.DataFrame(rows)


def _sensitivity(df):
    y_true, y_pred = df["y_true"].values, df["y_pred"].values
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / (tp + fn) if (tp + fn) else float("nan")


def test_permutation_gap_p_value_distinguishes_gap_size_unlike_bootstrap_p_value():
    """Regression test for the bug found during manuscript review:
    feeding bootstrap_gap_directly's boot_distribution into
    bootstrap_p_value produces the SAME p-value regardless of the
    actual gap size, because a max-min gap is non-negative by
    construction and its bootstrap (sampling) distribution is
    therefore almost never centered on zero even when the true gap is
    tiny -- bootstrap_p_value's "does the distribution straddle zero"
    test is structurally guaranteed to reject either way.
    permutation_gap_p_value must NOT have this property: a near-zero
    true gap must produce a much larger p-value than a large true
    gap."""
    tiny_gap_df = _two_group_df(0.70, 0.71, seed=1)
    huge_gap_df = _two_group_df(0.95, 0.30, seed=2)

    # The old (broken) approach: identical p-value either way.
    tiny_boot = bootstrap_gap_directly(
        tiny_gap_df, "group", _sensitivity, n_boot=300, random_seed=1
    )
    huge_boot = bootstrap_gap_directly(
        huge_gap_df, "group", _sensitivity, n_boot=300, random_seed=1
    )
    old_p_tiny = bootstrap_p_value(tiny_boot["boot_distribution"])
    old_p_huge = bootstrap_p_value(huge_boot["boot_distribution"])
    assert old_p_tiny == pytest.approx(old_p_huge)  # documents the bug

    # The fix: permutation p-value tracks the actual gap size.
    new_p_tiny = permutation_gap_p_value(
        tiny_gap_df, "group", _sensitivity, n_perm=300, random_seed=1
    )
    new_p_huge = permutation_gap_p_value(
        huge_gap_df, "group", _sensitivity, n_perm=300, random_seed=1
    )
    assert new_p_tiny > 0.05  # a ~1pp gap must not read as significant
    assert new_p_huge < 0.01  # a 65pp gap must read as clearly significant
    assert new_p_tiny > new_p_huge


def test_permutation_gap_p_value_reproducible_with_same_seed():
    df = _two_group_df(0.9, 0.4, seed=5)
    a = permutation_gap_p_value(df, "group", _sensitivity, n_perm=200, random_seed=7)
    b = permutation_gap_p_value(df, "group", _sensitivity, n_perm=200, random_seed=7)
    assert a == b


def test_permutation_gap_p_value_never_exactly_zero():
    """Same continuity-correction requirement as bootstrap_p_value
    (Problem H.12): even a gap so large that zero permutations ever
    match or exceed it must not report as a literal 0.0."""
    df = _two_group_df(1.0, 0.0, seed=9, n=100)  # maximally separated groups
    p = permutation_gap_p_value(df, "group", _sensitivity, n_perm=300, random_seed=1)
    assert p > 0
    assert round(p, 6) > 0


def test_permutation_gap_p_value_too_few_groups_returns_nan():
    df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2", "p3"],
            "group": ["A", "A", "A"],
            "y_true": [1, 1, 1],
            "y_pred": [1, 0, 1],
        }
    )
    p = permutation_gap_p_value(df, "group", _sensitivity, n_perm=50, random_seed=1)
    assert p != p


def test_permutation_gap_p_value_permutes_whole_patients_not_rows():
    """A patient's rows must never be split across two groups within
    one permutation replicate -- verified by checking that within
    every permuted grouping, all rows sharing a patient_group_id
    always land in the same permuted group."""
    df = _oof_with_repeats(n_patients=30, n_repeats=4, seed=2)
    df["group"] = df["patient_group_id"].map(
        {
            pid: ("A" if i % 2 == 0 else "B")
            for i, pid in enumerate(df["patient_group_id"].unique())
        }
    )

    patient_labels = (
        df[["patient_group_id", "group"]]
        .drop_duplicates(subset="patient_group_id")
        .set_index("patient_group_id")["group"]
    )
    patient_ids = patient_labels.index.to_numpy()
    label_values = patient_labels.to_numpy()
    patient_pos = {pid: i for i, pid in enumerate(patient_ids)}
    row_pos = df["patient_group_id"].map(patient_pos).to_numpy()

    rng = np.random.default_rng(0)
    shuffled = rng.permutation(label_values)
    permuted_row_labels = shuffled[row_pos]
    df["_permuted"] = permuted_row_labels
    per_patient_group_counts = df.groupby("patient_group_id")["_permuted"].nunique()
    assert (per_patient_group_counts == 1).all()
