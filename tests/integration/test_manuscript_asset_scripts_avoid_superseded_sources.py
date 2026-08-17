"""Acceptance criterion (Part G item 10): the manuscript-generation
pipeline never loads superseded or legacy outputs. Covers the concise
draft's asset-generation scripts (manuscript/v2/build_manuscript_v2.py
already has its own runtime check, tested in
test_manuscript_v2_consistency.py -- this file covers the newer
draft_for_human_review pipeline, which has no equivalent runtime
guard since it never takes an outputs_dir argument, so the check here
is static: scan each script's own source for a reference to either
superseded output directory)."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPTS_TO_CHECK = [
    "scripts/generate_concise_manuscript_assets.py",
    "scripts/generate_concise_fairness_assets.py",
    "scripts/generate_manuscript_draft_docx.py",
    "scripts/generate_manuscript_tables_docx.py",
    "scripts/generate_supplementary_tables_xlsx.py",
    "scripts/generate_manuscript_manifest.py",
]

FORBIDDEN_SUBSTRINGS = [
    "superseded_threshold_mismatch",
    "legacy_pre_methodology_v2",
]


@pytest.mark.parametrize("rel_path", SCRIPTS_TO_CHECK)
def test_script_never_references_a_superseded_output_directory(rel_path):
    """Checks for the forbidden path as a quoted string-literal token
    (an actual path reference), not merely anywhere in the file --
    generate_supplementary_tables_xlsx.py's own module docstring
    legitimately explains, in prose, that superseded material is
    excluded, which would otherwise false-positive a plain substring
    scan."""
    source = (REPO_ROOT / rel_path).read_text()
    for forbidden in FORBIDDEN_SUBSTRINGS:
        quoted_forms = (f'"{forbidden}', f"'{forbidden}")
        found = any(form in source for form in quoted_forms)
        assert not found, (
            f"{rel_path} references superseded/legacy output path "
            f"{forbidden!r} as a string literal -- the manuscript "
            "pipeline must never read from a superseded output directory"
        )


def test_supplementary_tables_manifest_excludes_superseded_sheets():
    import scripts.generate_supplementary_tables_xlsx as gst

    for _sheet_name, rel_path in gst.SHEETS:
        assert "superseded" not in rel_path
        assert "legacy" not in rel_path
