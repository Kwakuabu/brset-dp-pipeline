"""Tests for brset_dp_pipeline.config.run_config."""

from brset_dp_pipeline.config.run_config import RunConfig, compute_run_id


def _cfg(**overrides):
    base = dict(
        privacy_track="none",
        feature_set="combined_leakage_free",
        model_architecture="LogisticRegression",
        n_splits=5,
        n_repeats=5,
        random_seed=42,
    )
    base.update(overrides)
    return RunConfig(**base)


def test_same_config_and_commit_give_same_run_id():
    a = compute_run_id(_cfg(), git_commit="abc123")
    b = compute_run_id(_cfg(), git_commit="abc123")
    assert a == b


def test_different_config_gives_different_run_id():
    a = compute_run_id(_cfg(random_seed=42), git_commit="abc123")
    b = compute_run_id(_cfg(random_seed=43), git_commit="abc123")
    assert a != b


def test_different_commit_gives_different_run_id():
    a = compute_run_id(_cfg(), git_commit="abc123")
    b = compute_run_id(_cfg(), git_commit="def456")
    assert a != b


def test_run_id_is_stable_length_hex():
    run_id = compute_run_id(_cfg(), git_commit="abc123")
    assert len(run_id) == 16
    int(run_id, 16)
