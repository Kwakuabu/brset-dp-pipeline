"""Tests for the hard patient-overlap validation check
(docs/audit/remediation_plan.md item B)."""

import pytest

from brset_dp_pipeline.evaluation.patient_overlap import (
    PatientOverlapError,
    assert_one_row_per_patient,
    validate_no_patient_overlap,
)


def test_no_overlap_passes_silently():
    validate_no_patient_overlap(["p1", "p2", "p3"], ["p4", "p5"])  # must not raise


def test_overlap_raises():
    with pytest.raises(PatientOverlapError):
        validate_no_patient_overlap(["p1", "p2", "p3"], ["p3", "p4"])


def test_overlap_error_message_reports_count():
    with pytest.raises(PatientOverlapError, match="2 patient"):
        validate_no_patient_overlap(["p1", "p2"], ["p1", "p2", "p3"])


def test_assert_one_row_per_patient_passes_for_unique_ids():
    assert_one_row_per_patient(["p1", "p2", "p3"])  # must not raise


def test_assert_one_row_per_patient_raises_for_duplicates():
    with pytest.raises(PatientOverlapError):
        assert_one_row_per_patient(["p1", "p2", "p2"])


def test_no_overlap_with_empty_test_set():
    validate_no_patient_overlap(["p1", "p2"], [])  # must not raise
