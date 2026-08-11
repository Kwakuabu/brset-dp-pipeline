"""Automated leakage tests (Problem C.5): fail the build if any
forbidden target-derived / grouping-only / stratification-only column
enters the primary feature set."""

import pytest

from brset_dp_pipeline.data.feature_provenance import (
    LeakageError,
    assert_no_leakage,
    get_feature_set,
    get_forbidden_columns,
    get_primary_feature_columns,
    load_registry,
)

FORBIDDEN_EXAMPLES = [
    "DR_SDRG",
    "DR_ICDR",
    "diabetic_retinopathy",
    "n_diagnoses",
    "patient_group_id",
    "patient_sex_binary",
    "diabetes_int",
    "DR_binary_patient",
    "exam_eye",
]


def test_registry_loads_and_has_expected_columns():
    registry = load_registry()
    assert {"feature_name", "status", "leakage_assessment", "reason"} <= set(
        registry.columns
    )
    assert len(registry) > 0


@pytest.mark.parametrize("forbidden_col", FORBIDDEN_EXAMPLES)
def test_primary_feature_columns_never_include_forbidden(forbidden_col):
    primary = get_primary_feature_columns()
    assert forbidden_col not in primary


def test_dr_sdrg_dr_icdr_diabetic_retinopathy_never_included_anywhere():
    registry = load_registry()
    for col in ["DR_SDRG", "DR_ICDR", "diabetic_retinopathy", "n_diagnoses"]:
        row = registry.loc[registry["feature_name"] == col]
        assert not row.empty, f"{col} must be registered (even if excluded)"
        assert row.iloc[0]["status"] == "EXCLUDED"


@pytest.mark.parametrize("forbidden_col", FORBIDDEN_EXAMPLES)
def test_assert_no_leakage_raises_for_each_forbidden_column(forbidden_col):
    feature_matrix_cols = get_primary_feature_columns() + [forbidden_col]
    with pytest.raises(LeakageError):
        assert_no_leakage(feature_matrix_cols)


def test_assert_no_leakage_passes_for_clean_feature_matrix():
    assert_no_leakage(get_primary_feature_columns())  # must not raise


def test_n_non_dr_diagnoses_is_included_and_not_forbidden():
    primary = get_primary_feature_columns()
    assert "n_non_dr_diagnoses" in primary
    forbidden = get_forbidden_columns()
    assert "n_non_dr_diagnoses" not in forbidden


def test_named_feature_sets_partition_correctly():
    demo = set(get_feature_set("demographic_clinical_history"))
    img = set(get_feature_set("image_quality_anatomical"))
    combined = set(get_feature_set("combined_leakage_free"))

    assert demo, "demographic_clinical_history set must not be empty"
    assert img, "image_quality_anatomical set must not be empty"
    assert demo.isdisjoint(img)
    assert demo | img == combined
    assert combined == set(get_primary_feature_columns())


def test_unknown_feature_set_name_raises():
    with pytest.raises(ValueError):
        get_feature_set("not_a_real_feature_set")
