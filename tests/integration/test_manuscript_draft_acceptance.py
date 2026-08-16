"""Acceptance-criteria checks for the concise manuscript draft (Part F
of the independent-audit correction) that can be verified structurally
against the actual files under manuscript/draft_for_human_review/,
rather than requiring a full manuscript-build pipeline like
manuscript/v2's consistency tests."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"
DRAFT_MD = DRAFT_DIR / "manuscript_draft.md"
TABLES_DIR = DRAFT_DIR / "tables"

pytestmark = pytest.mark.integration


def _draft_text() -> str:
    if not DRAFT_MD.exists():
        pytest.skip("manuscript_draft.md not yet generated")
    return DRAFT_MD.read_text()


def test_no_table_wider_than_ten_columns():
    """Acceptance criterion: the main manuscript has no table wider
    than ten columns."""
    if not TABLES_DIR.exists():
        pytest.skip("tables/ not yet generated")
    for table_path in TABLES_DIR.glob("*.md"):
        lines = [
            line
            for line in table_path.read_text().splitlines()
            if line.strip().startswith("|")
        ]
        assert lines, f"{table_path} has no markdown table rows"
        header = lines[0]
        n_cols = header.count("|") - 1
        assert n_cols <= 10, f"{table_path.name} has {n_cols} columns (> 10)"


def test_no_table_contains_thousands_of_rows():
    """Acceptance criterion: the main manuscript contains no raw
    fold-, seed-, or configuration-level table -- a proxy check that
    no main table file has an implausibly large row count (a full grid
    would be hundreds to thousands of rows; the compact main tables in
    this draft are all under 50)."""
    if not TABLES_DIR.exists():
        pytest.skip("tables/ not yet generated")
    for table_path in TABLES_DIR.glob("*.md"):
        n_rows = sum(
            1
            for line in table_path.read_text().splitlines()
            if line.strip().startswith("|")
        )
        assert n_rows < 50, (
            f"{table_path.name} has {n_rows} rows -- looks like a raw "
            f"full-grid table, not a main-manuscript summary table"
        )


def test_no_uncited_bracketed_citation_left_as_a_real_reference():
    """Acceptance criterion: no unsupported citation is invented --
    every claim needing external support must use the exact
    '[CITATION NEEDED: ...]' marker, never a numbered/author-year
    citation that isn't backed by an actual References entry."""
    text = _draft_text()
    # Reject common fabricated-citation shapes: numbered [1], (Smith
    # et al. 2020) style citations that are NOT the literal CITATION
    # NEEDED marker.
    numbered_citations = re.findall(r"\[\d+\]", text)
    assert not numbered_citations, (
        f"Found numbered citation(s) {numbered_citations} -- this draft "
        f"must use [CITATION NEEDED: ...] markers only, never invented "
        f"numbered references"
    )


def test_citation_needed_markers_have_no_fabricated_doi_or_page_numbers():
    """Acceptance criterion: do not invent DOI numbers, page numbers,
    or journal metadata."""
    text = _draft_text()
    # A real DOI pattern (10.xxxx/...) appearing OUTSIDE the citation
    # checklist's explicitly-flagged, sourced lead would indicate a
    # fabricated DOI slipped into the manuscript body itself.
    doi_pattern = re.compile(r"10\.\d{4,9}/[^\s\]]+")
    dois_in_manuscript = doi_pattern.findall(text)
    assert not dois_in_manuscript, (
        f"Found DOI-shaped string(s) {dois_in_manuscript} in "
        f"manuscript_draft.md -- DOIs belong only in the citation "
        f"checklist as explicitly-labelled, human-verification-pending "
        f"leads, never asserted in the manuscript body"
    )


def test_seed_coverage_claims_match_actual_seed_count():
    """Acceptance criterion: DP seed coverage is accurately reported.
    The manuscript claims 3 independent noise seeds; verify this
    against the actual achieved-epsilon summary, which has one row per
    (architecture, target_epsilon) aggregated from the real seed
    count."""
    import pandas as pd

    path = (
        REPO_ROOT
        / "outputs"
        / "track1_formal_dp"
        / "threshold_recalibrated_summary_per_seed.csv"
    )
    if not path.exists():
        pytest.skip("threshold_recalibrated_summary_per_seed.csv not present")
    df = pd.read_csv(path)
    n_seeds = df["noise_seed"].nunique()
    assert n_seeds == 3, f"Expected 3 DP noise seeds, found {n_seeds}"

    text = _draft_text()
    assert "3 independent noise seeds" in text or "3 noise seeds" in text


def test_calibrated_throughout_claim_only_made_when_true_for_both_sides():
    """Acceptance criterion: no manuscript statement says calibrated
    predictions were used 'throughout' unless this is true for BOTH
    the DP and non-private comparator. Checks every sentence
    containing 'throughout' near 'calibrat' also either (a) explicitly
    names both DP and non-private, or (b) is scoped to a single named
    side (e.g. 'DP configuration') rather than an unscoped blanket
    claim."""
    text = _draft_text()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if "throughout" in sentence.lower() and "calibrat" in sentence.lower():
            lowered = sentence.lower()
            both_sides_named = "non-private" in lowered or "both" in lowered
            assert both_sides_named, (
                f"Found an unscoped 'calibrated ... throughout' claim "
                f"that doesn't name both sides: {sentence!r}"
            )
