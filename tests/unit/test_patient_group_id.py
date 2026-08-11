"""Tests for brset_dp_pipeline.data.patient_group_id."""

from brset_dp_pipeline.data.patient_group_id import compute_patient_group_id


def test_deterministic_same_input_same_salt():
    a = compute_patient_group_id(1234, salt="salt-a")
    b = compute_patient_group_id(1234, salt="salt-a")
    assert a == b


def test_different_patient_ids_no_collisions_in_batch():
    ids = [compute_patient_group_id(pid, salt="salt-a") for pid in range(1, 5001)]
    assert len(set(ids)) == len(ids)


def test_different_salt_changes_output():
    a = compute_patient_group_id(1234, salt="salt-a")
    b = compute_patient_group_id(1234, salt="salt-b")
    assert a != b


def test_output_is_fixed_length_hex():
    out = compute_patient_group_id(42, salt="salt-a", length=16)
    assert len(out) == 16
    int(out, 16)  # raises ValueError if not valid hex


def test_raw_patient_id_not_substring_of_output():
    raw_id = 424242
    out = compute_patient_group_id(raw_id, salt="salt-a")
    assert str(raw_id) not in out
