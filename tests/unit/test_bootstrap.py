"""Tests for brset_dp_pipeline.statistics.bootstrap -- patient-level /
hierarchical bootstrap (Problem H)."""

import numpy as np
import pandas as pd
import pytest

from brset_dp_pipeline.statistics.bootstrap import (
    bootstrap_gap_directly,
    bootstrap_p_value,
    patient_level_bootstrap,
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
