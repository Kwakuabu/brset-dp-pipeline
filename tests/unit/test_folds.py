"""Tests for brset_dp_pipeline.evaluation.folds."""
import pytest

from brset_dp_pipeline.evaluation.folds import (Fold, FoldGenerationError,
                                                  generate_patient_folds,
                                                  load_folds, save_folds,
                                                  validate_folds)
from tests.fixtures.synthetic_brset import make_synthetic_patient_level_df


def _ids_and_y(n=200, seed=0):
    df = make_synthetic_patient_level_df(n_patients=n, seed=seed)
    return df["patient_group_id"].tolist(), df["DR_binary_patient"].tolist()


def test_generate_patient_folds_no_overlap_any_fold():
    ids, y = _ids_and_y()
    folds = generate_patient_folds(ids, y, n_splits=5, n_repeats=3, random_seed=42)
    for f in folds:
        assert set(f.train_patient_ids).isdisjoint(set(f.test_patient_ids))


def test_generate_patient_folds_covers_every_patient_per_repeat():
    ids, y = _ids_and_y()
    folds = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=42)
    for repeat_idx in (0, 1):
        repeat_folds = [f for f in folds if f.repeat_idx == repeat_idx]
        test_union = set()
        for f in repeat_folds:
            test_union |= set(f.test_patient_ids)
        assert test_union == set(ids)


def test_same_seed_gives_identical_folds():
    ids, y = _ids_and_y()
    folds_a = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=7)
    folds_b = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=7)
    assert [f.test_patient_ids for f in folds_a] == [f.test_patient_ids for f in folds_b]


def test_different_seed_gives_different_folds():
    ids, y = _ids_and_y()
    folds_a = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=1)
    folds_b = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=2)
    assert [f.test_patient_ids for f in folds_a] != [f.test_patient_ids for f in folds_b]


def test_different_repeats_within_one_run_are_not_identical_partitions():
    """Independent per-repeat seed derivation: repeat 0 and repeat 1
    must not produce the exact same partition of patients into folds."""
    ids, y = _ids_and_y()
    folds = generate_patient_folds(ids, y, n_splits=5, n_repeats=2, random_seed=42)
    repeat0 = sorted(f.test_patient_ids for f in folds if f.repeat_idx == 0)
    repeat1 = sorted(f.test_patient_ids for f in folds if f.repeat_idx == 1)
    assert repeat0 != repeat1


def test_duplicate_patient_ids_raise():
    ids, y = _ids_and_y(n=50)
    ids[1] = ids[0]  # inject a duplicate
    with pytest.raises(FoldGenerationError):
        generate_patient_folds(ids, y, n_splits=5, n_repeats=1, random_seed=1)


def test_validate_folds_raises_on_manually_injected_overlap():
    bad_fold = Fold(fold_id="bad", repeat_idx=0, split_idx=0,
                     train_patient_ids=["p1", "p2"], test_patient_ids=["p2", "p3"])
    with pytest.raises(FoldGenerationError):
        validate_folds([bad_fold])


def test_validate_folds_raises_on_empty_test_set():
    bad_fold = Fold(fold_id="bad", repeat_idx=0, split_idx=0,
                     train_patient_ids=["p1", "p2"], test_patient_ids=[])
    with pytest.raises(FoldGenerationError):
        validate_folds([bad_fold])


def test_save_and_load_folds_roundtrip(tmp_path):
    ids, y = _ids_and_y(n=100)
    folds = generate_patient_folds(ids, y, n_splits=5, n_repeats=1, random_seed=3)
    path = tmp_path / "folds.json"
    save_folds(folds, path, config={"run_id": "test_run", "n_splits": 5})

    loaded_folds, loaded_config, schema_version = load_folds(path)
    assert schema_version == "1.0"
    assert loaded_config == {"run_id": "test_run", "n_splits": 5}
    assert [f.test_patient_ids for f in loaded_folds] == [f.test_patient_ids for f in folds]
    assert [f.train_patient_ids for f in loaded_folds] == [f.train_patient_ids for f in folds]


def test_loaded_folds_are_reusable_identically_across_two_configs(tmp_path):
    """Problem G: same outer folds must be reusable, unmodified, across
    different architectures/configs -- simulated here by loading the
    same persisted fold file twice for two different config_ids."""
    ids, y = _ids_and_y(n=100)
    folds = generate_patient_folds(ids, y, n_splits=5, n_repeats=1, random_seed=5)
    path = tmp_path / "folds.json"
    save_folds(folds, path, config={"run_id": "shared"})

    folds_for_config_a, _, _ = load_folds(path)
    folds_for_config_b, _, _ = load_folds(path)
    assert [f.test_patient_ids for f in folds_for_config_a] == \
           [f.test_patient_ids for f in folds_for_config_b]
