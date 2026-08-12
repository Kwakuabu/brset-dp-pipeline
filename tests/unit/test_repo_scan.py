"""Tests for scripts/check_no_data_or_secrets.py's detection logic
(not its git-invoking parts, which need a real repo)."""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_no_data_or_secrets.py"


def _load_scanner_module():
    spec = importlib.util.spec_from_file_location(
        "check_no_data_or_secrets", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_data_directory_paths_are_flagged():
    module = _load_scanner_module()
    assert module.check_path("data/labels_brset.csv") is not None
    assert module.check_path("databases/brset_analytics.db") is not None
    assert module.check_path("backups/foo/bar.db") is not None


def test_key_and_db_extensions_are_flagged_anywhere():
    module = _load_scanner_module()
    assert module.check_path("some/nested/dir/secret.key") is not None
    assert module.check_path("random.sqlite3") is not None
    assert module.check_path("wal_state.db-wal") is not None


def test_ordinary_source_paths_are_not_flagged():
    module = _load_scanner_module()
    assert module.check_path("brset_dp_pipeline/data/patient_table.py") is None
    assert module.check_path("configs/feature_bounds.yaml") is None
    assert module.check_path("docs/audit/remediation_plan.md") is None


def test_private_key_content_is_flagged(tmp_path):
    # Built at runtime, not as a literal, so this test file's own
    # tracked source never contains the recognizable key-header
    # pattern -- otherwise scripts/check_no_data_or_secrets.py would
    # flag this very test file when scanning the repository (it did,
    # during Phase 8's repo-scan step: a real, correct true positive
    # against the literal form, fixed here rather than suppressed).
    header = "-" * 5 + "BEGIN PRIVATE KEY" + "-" * 5
    footer = "-" * 5 + "END PRIVATE KEY" + "-" * 5
    fake_key_content = f"{header}\nMIIBogIBAAJ...\n{footer}\n"

    module = _load_scanner_module()
    f = tmp_path / "innocuous_name.txt"
    f.write_text(fake_key_content)
    assert module.check_content(str(f)) is not None


def test_ordinary_content_is_not_flagged(tmp_path):
    module = _load_scanner_module()
    f = tmp_path / "readme.md"
    f.write_text("This is a perfectly ordinary documentation file.")
    assert module.check_content(str(f)) is None


def test_nonexistent_file_does_not_crash():
    module = _load_scanner_module()
    assert module.check_content("this/path/does/not/exist.txt") is None
