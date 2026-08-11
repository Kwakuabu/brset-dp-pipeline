"""Tests for brset_dp_pipeline.fairness.taxonomy -- exhaustive,
mutually exclusive subgroup schemes (Problem E)."""

import numpy as np
import pandas as pd
import pytest

from brset_dp_pipeline.fairness.taxonomy import (
    AGE_BAND_LABELS,
    MIN_CLASS_N,
    MIN_SUBGROUP_N,
    assign_age_band,
    assert_exhaustive_and_mutually_exclusive,
    build_fairness_groups,
    subgroup_stability,
)


def _synthetic_patient_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "patient_group_id": [f"p{i}" for i in range(n)],
            "patient_sex_binary": rng.integers(0, 2, n),
            "diabetes_int": rng.integers(0, 2, n),
            "patient_age_scaled": rng.uniform(0.1, 0.95, n),  # 10-95 years
        }
    ).set_index("patient_group_id", drop=False)


def test_age_band_50_59_is_not_omitted():
    ages = pd.Series([45.0, 50.0, 55.0, 59.9, 60.0, 70.0])
    bands = assign_age_band(ages)
    assert list(bands) == ["<50", "50-59", "50-59", "50-59", "60+", "60+"]
    assert "50-59" in AGE_BAND_LABELS


def test_age_bands_are_exhaustive_across_a_wide_range():
    ages = pd.Series(np.arange(0, 100, 0.5))
    bands = assign_age_band(ages)
    assert not bands.isna().any()


@pytest.mark.parametrize(
    "scheme_name",
    [
        "sex",
        "age_band",
        "diabetes_status",
        "sex_x_age",
        "sex_x_diabetes",
        "age_x_diabetes",
        "sex_x_age_x_diabetes",
    ],
)
def test_every_scheme_is_exhaustive_and_mutually_exclusive(scheme_name):
    df = _synthetic_patient_df()
    schemes = build_fairness_groups(df)
    scheme = schemes[scheme_name]
    assert_exhaustive_and_mutually_exclusive(scheme.labels, df["patient_group_id"])
    # mutual exclusivity: exactly one group per patient (a Series has
    # exactly one value per index entry by construction; verify no
    # duplicate index entries snuck in)
    assert not scheme.labels.index.duplicated().any()


def test_sex_x_age_partition_has_expected_number_of_groups():
    df = _synthetic_patient_df(n=500)
    schemes = build_fairness_groups(df)
    unique_groups = schemes["sex_x_age"].labels.unique()
    assert len(unique_groups) <= 2 * len(AGE_BAND_LABELS)  # 2 sexes x 3 age bands


def test_diabetes_status_scheme_flagged_as_clinical_stratifier_not_protected():
    df = _synthetic_patient_df()
    schemes = build_fairness_groups(df)
    assert schemes["diabetes_status"].is_protected_attribute_scheme is False
    assert schemes["sex"].is_protected_attribute_scheme is True


def test_missing_group_assignment_raises():
    labels = pd.Series(["Male", None, "Female"], index=["p1", "p2", "p3"])
    ids = pd.Series(["p1", "p2", "p3"], index=["p1", "p2", "p3"])
    with pytest.raises(ValueError):
        assert_exhaustive_and_mutually_exclusive(labels, ids)


def test_subgroup_stability_flags_small_groups_not_drops_them():
    counts = pd.DataFrame(
        {
            "n": [100, 10, 50],
            "n_positive": [20, 8, 2],
            "n_negative": [80, 2, 48],
        }
    )
    stable = subgroup_stability(counts)
    assert list(stable) == [
        True,
        False,
        False,
    ]  # row1: n too small; row2: n_positive too small
    assert len(stable) == 3  # nothing dropped, just flagged


def test_min_thresholds_are_prespecified_constants():
    assert MIN_SUBGROUP_N == 30
    assert MIN_CLASS_N == 5
