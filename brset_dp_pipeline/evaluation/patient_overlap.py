"""Hard validation that no patient appears in both a training and a
test split. Required by docs/audit/remediation_plan.md item B: "Add a
hard validation check that aborts if any patient appears in both
training and testing data." This must be called before every fold is
used for fitting/evaluation in the corrected evaluation pipeline
(Phase 3).
"""


class PatientOverlapError(ValueError):
    """Raised when the same patient_group_id appears in both the train
    and test portion of a fold. This is an abort condition, not a
    warning -- the fold must not be used."""


def validate_no_patient_overlap(train_patient_ids, test_patient_ids) -> None:
    train_set = set(train_patient_ids)
    test_set = set(test_patient_ids)
    overlap = train_set & test_set
    if overlap:
        raise PatientOverlapError(
            f"{len(overlap)} patient(s) appear in both train and test: "
            f"{sorted(overlap)[:10]}{'...' if len(overlap) > 10 else ''}"
        )


def assert_one_row_per_patient(patient_ids) -> None:
    """Guards the one-row-per-patient invariant of the primary
    analytical table -- a duplicate patient_group_id here means the
    patient-table build produced more than one row for a patient,
    which would silently reintroduce the multi-image leakage risk this
    module exists to prevent."""
    ids = list(patient_ids)
    n = len(ids)
    n_unique = len(set(ids))
    if n != n_unique:
        raise PatientOverlapError(
            f"Expected one row per patient but found {n} rows for "
            f"{n_unique} unique patient_group_id values."
        )
