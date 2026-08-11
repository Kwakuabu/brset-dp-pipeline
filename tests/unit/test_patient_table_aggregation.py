"""Tests for brset_dp_pipeline.data.patient_table -- the declared
aggregation rules in docs/methodology/patient_unit_definition.md."""

import numpy as np
import pandas as pd

from brset_dp_pipeline.data.patient_table import (
    NON_DR_DIAG_COLS,
    build_patient_level_table,
)
from brset_dp_pipeline.evaluation.patient_overlap import assert_one_row_per_patient
from tests.fixtures.synthetic_brset import make_synthetic_eye_level_df


def test_output_is_one_row_per_patient():
    df = make_synthetic_eye_level_df(n_patients=60, seed=1)
    patient_df, _log = build_patient_level_table(df)
    assert_one_row_per_patient(patient_df["patient_group_id"])
    assert len(patient_df) == df["patient_group_id"].nunique()


def test_target_is_any_positive_across_eyes():
    """Hand-constructed case: one eye DR-negative, one eye DR-positive
    for the same patient -> patient-level target must be positive."""
    df = pd.DataFrame(
        [
            {
                "patient_group_id": "p1",
                "DR_ICDR": 0,
                "DR_SDRG": 0,
                "patient_sex_binary": 1,
                "diabetes_int": 1,
                "patient_age_scaled": 0.5,
                "has_hypertension": 0,
                "has_hypothyroidism": 0,
                "has_hypercholesterolemia": 0,
                "insuline_binary": 0,
                "camera_binary": 1,
                "vessels": 1,
                "macula": 2,
                "focus": 1,
                "Illuminaton": 1,
                "image_field": 1,
                "artifacts": 1,
                "optic_disc_int": 0.3,
                **{c: 0 for c in NON_DR_DIAG_COLS},
                "diabetic_retinopathy": 0,
            },
            {
                "patient_group_id": "p1",
                "DR_ICDR": 2,
                "DR_SDRG": 1,
                "patient_sex_binary": 1,
                "diabetes_int": 1,
                "patient_age_scaled": 0.5,
                "has_hypertension": 0,
                "has_hypothyroidism": 0,
                "has_hypercholesterolemia": 0,
                "insuline_binary": 0,
                "camera_binary": 1,
                "vessels": 1,
                "macula": 2,
                "focus": 1,
                "Illuminaton": 1,
                "image_field": 1,
                "artifacts": 1,
                "optic_disc_int": 0.5,
                **{c: 0 for c in NON_DR_DIAG_COLS},
                "diabetic_retinopathy": 0,
            },
        ]
    )
    patient_df, _log = build_patient_level_table(df)
    assert len(patient_df) == 1
    assert patient_df.iloc[0]["DR_binary_patient"] == 1


def test_target_negative_when_both_eyes_negative():
    df = pd.DataFrame(
        [
            {
                "patient_group_id": "p2",
                "DR_ICDR": 0,
                "DR_SDRG": 0,
                "patient_sex_binary": 0,
                "diabetes_int": 0,
                "patient_age_scaled": 0.3,
                "has_hypertension": 0,
                "has_hypothyroidism": 0,
                "has_hypercholesterolemia": 0,
                "insuline_binary": 0,
                "camera_binary": 0,
                "vessels": 2,
                "macula": 1,
                "focus": 2,
                "Illuminaton": 2,
                "image_field": 2,
                "artifacts": 2,
                "optic_disc_int": 0.2,
                **{c: 0 for c in NON_DR_DIAG_COLS},
                "diabetic_retinopathy": 0,
            },
        ]
        * 1
    )
    patient_df, _log = build_patient_level_table(df)
    assert patient_df.iloc[0]["DR_binary_patient"] == 0


def test_image_quality_fields_are_mean_aggregated():
    df = pd.DataFrame(
        [
            {
                "patient_group_id": "p3",
                "DR_ICDR": 0,
                "DR_SDRG": 0,
                "patient_sex_binary": 1,
                "diabetes_int": 0,
                "patient_age_scaled": 0.4,
                "has_hypertension": 0,
                "has_hypothyroidism": 0,
                "has_hypercholesterolemia": 0,
                "insuline_binary": 0,
                "camera_binary": 1,
                "vessels": 1,
                "macula": 1,
                "focus": 1,
                "Illuminaton": 1,
                "image_field": 1,
                "artifacts": 1,
                "optic_disc_int": 0.2,
                **{c: 0 for c in NON_DR_DIAG_COLS},
                "diabetic_retinopathy": 0,
            },
            {
                "patient_group_id": "p3",
                "DR_ICDR": 0,
                "DR_SDRG": 0,
                "patient_sex_binary": 1,
                "diabetes_int": 0,
                "patient_age_scaled": 0.4,
                "has_hypertension": 0,
                "has_hypothyroidism": 0,
                "has_hypercholesterolemia": 0,
                "insuline_binary": 0,
                "camera_binary": 1,
                "vessels": 2,
                "macula": 2,
                "focus": 2,
                "Illuminaton": 2,
                "image_field": 2,
                "artifacts": 2,
                "optic_disc_int": 0.6,
                **{c: 0 for c in NON_DR_DIAG_COLS},
                "diabetic_retinopathy": 0,
            },
        ]
    )
    patient_df, _log = build_patient_level_table(df)
    row = patient_df.iloc[0]
    assert row["vessels"] == 1.5
    assert row["optic_disc_int"] == np.mean([0.2, 0.6])


def test_n_non_dr_diagnoses_is_per_code_any_positive_then_summed():
    """Two eyes: eye0 has code A positive, eye1 has code B positive
    (different codes). Expected n_non_dr_diagnoses = 2 (each code
    counted once via any-positive, not summed per-eye-occurrence)."""
    code_a, code_b = NON_DR_DIAG_COLS[0], NON_DR_DIAG_COLS[1]
    base = {
        "patient_group_id": "p4",
        "DR_ICDR": 0,
        "DR_SDRG": 0,
        "patient_sex_binary": 1,
        "diabetes_int": 0,
        "patient_age_scaled": 0.4,
        "has_hypertension": 0,
        "has_hypothyroidism": 0,
        "has_hypercholesterolemia": 0,
        "insuline_binary": 0,
        "camera_binary": 1,
        "vessels": 1,
        "macula": 1,
        "focus": 1,
        "Illuminaton": 1,
        "image_field": 1,
        "artifacts": 1,
        "optic_disc_int": 0.2,
        "diabetic_retinopathy": 0,
    }
    eye0 = {**base, **{c: 0 for c in NON_DR_DIAG_COLS}}
    eye0[code_a] = 1
    eye1 = {**base, **{c: 0 for c in NON_DR_DIAG_COLS}}
    eye1[code_b] = 1
    df = pd.DataFrame([eye0, eye1])

    patient_df, _log = build_patient_level_table(df)
    assert patient_df.iloc[0]["n_non_dr_diagnoses"] == 2


def test_diabetic_retinopathy_never_contributes_to_n_non_dr_diagnoses():
    base = {
        "patient_group_id": "p5",
        "DR_ICDR": 2,
        "DR_SDRG": 1,
        "patient_sex_binary": 1,
        "diabetes_int": 1,
        "patient_age_scaled": 0.6,
        "has_hypertension": 0,
        "has_hypothyroidism": 0,
        "has_hypercholesterolemia": 0,
        "insuline_binary": 0,
        "camera_binary": 1,
        "vessels": 1,
        "macula": 1,
        "focus": 1,
        "Illuminaton": 1,
        "image_field": 1,
        "artifacts": 1,
        "optic_disc_int": 0.2,
        **{c: 0 for c in NON_DR_DIAG_COLS},
        "diabetic_retinopathy": 1,  # positive, must not leak into n_non_dr_diagnoses
    }
    df = pd.DataFrame([base])
    patient_df, _log = build_patient_level_table(df)
    assert patient_df.iloc[0]["n_non_dr_diagnoses"] == 0


def test_inconsistent_demographics_are_logged_not_silently_resolved():
    df = make_synthetic_eye_level_df(
        n_patients=20, seed=2, inconsistent_patient_idx=[3, 7]
    )
    _patient_df, log = build_patient_level_table(df)
    assert log.n_patients_inconsistent_demographics >= 1
    assert "patient_sex_binary" in log.inconsistent_fields


def test_build_log_records_expected_counts():
    df = make_synthetic_eye_level_df(n_patients=30, seed=3)
    patient_df, log = build_patient_level_table(df)
    assert log.n_images == len(df)
    assert log.n_unique_patients == len(patient_df)
    assert log.records_per_patient_min >= 1
    assert log.records_per_patient_max <= 2
