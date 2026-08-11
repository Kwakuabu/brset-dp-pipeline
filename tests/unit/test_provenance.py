"""Tests for brset_dp_pipeline.evaluation.provenance."""

import re

from brset_dp_pipeline.evaluation.provenance import capture_environment


def test_capture_environment_has_required_keys():
    env = capture_environment()
    assert set(env.keys()) == {
        "timestamp_utc",
        "git_commit",
        "python_version",
        "platform",
        "package_versions",
    }
    assert {"numpy", "pandas", "scikit_learn"} <= set(env["package_versions"].keys())


def test_git_commit_is_full_sha_when_available():
    env = capture_environment()
    if env["git_commit"] is not None:
        assert re.fullmatch(r"[0-9a-f]{40}", env["git_commit"])


def test_timestamp_is_iso_format_utc():
    env = capture_environment()
    assert "T" in env["timestamp_utc"]
    assert env["timestamp_utc"].endswith("+00:00") or env["timestamp_utc"].endswith("Z")
