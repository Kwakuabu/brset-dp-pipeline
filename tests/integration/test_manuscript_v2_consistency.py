"""Consistency tests for manuscript/v2/build_manuscript_v2.py.

Enforces two repository engineering requirements directly, not just by
convention: (1) the manuscript builder's own Python source contains no
hard-coded numeric RESULTS, and (2) every number that DOES appear in a
generated manuscript traces back to a loaded result-artifact file, not
to a value invented by the builder.
"""

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = REPO_ROOT / "manuscript" / "v2" / "build_manuscript_v2.py"

pytestmark = pytest.mark.integration


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("build_manuscript_v2", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DECIMAL_LITERAL_IN_STRING = re.compile(r'["\'][^"\']*\b\d+\.\d{2,}\b[^"\']*["\']')


def test_builder_source_has_no_hardcoded_decimal_results():
    """Scans every string literal in the builder's source for a
    decimal number with >=2 fractional digits (the shape of a metric
    like F1=0.7522 or epsilon=1.993) -- the exact pattern found in the
    legacy build_manuscript.py (audit Sec 3.11)."""
    source = BUILDER_PATH.read_text()
    matches = DECIMAL_LITERAL_IN_STRING.findall(source)
    assert (
        matches == []
    ), f"Hard-coded decimal literal(s) found in manuscript builder: {matches}"


def test_builder_refuses_to_read_legacy_output_path():
    module = _load_builder_module()
    with pytest.raises(ValueError):
        module.load_corrected_results(module.LEGACY_OUTPUTS_DIR)


def test_no_results_yields_pending_and_zero_numeric_result_tokens(tmp_path):
    """With no result artifacts present (the real current state, since
    Phase 8 has not run), the rendered Results section must say
    PENDING and must not contain any decimal-shaped result number."""
    module = _load_builder_module()
    empty_outputs_dir = tmp_path / "outputs_empty"
    empty_outputs_dir.mkdir()

    results = module.load_corrected_results(empty_outputs_dir)
    assert results == {}

    rendered = module.render_results_section(results)
    assert module.PENDING_NOTICE in rendered
    assert DECIMAL_LITERAL_IN_STRING.findall(f'"{rendered}"') == []


def test_present_results_are_loaded_and_every_number_traces_to_the_csv(tmp_path):
    """Fabricates a synthetic result artifact matching the manifest
    contract, runs the real loader + renderer against it, and verifies
    EVERY decimal number appearing in the rendered output is present
    in the source CSV -- i.e. the renderer only ever echoes loaded
    data, it does not compute or invent new numbers."""
    module = _load_builder_module()
    outputs_dir = tmp_path / "outputs_with_results"
    track1_dir = outputs_dir / "track1_formal_dp"
    track1_dir.mkdir(parents=True)

    df = pd.DataFrame(
        {
            "architecture": ["logistic", "mlp"],
            "target_epsilon": [2.0, 2.0],
            "achieved_epsilon": [1.9932, 1.9877],
            "sensitivity": [0.6123, 0.7011],
        }
    )
    df.to_csv(track1_dir / "summary.csv", index=False)

    results = module.load_corrected_results(outputs_dir)
    assert "track1_summary" in results

    rendered = module.render_results_section(results)
    assert module.PENDING_NOTICE not in rendered

    csv_numbers = set()
    for col in ("target_epsilon", "achieved_epsilon", "sensitivity"):
        csv_numbers.update(str(v) for v in df[col])

    rendered_numbers = set(re.findall(r"\d+\.\d+", rendered))
    unexplained = rendered_numbers - csv_numbers
    assert (
        unexplained == set()
    ), f"Manuscript contains numbers not present in the source CSV: {unexplained}"


def test_manuscript_build_renders_pending_when_no_results_exist(tmp_path):
    """The PENDING pathway, isolated from this repository's actual
    outputs/ state (which now has real Phase 8 results -- see the
    sibling test below) via an empty temp directory."""
    module = _load_builder_module()
    empty_outputs_dir = tmp_path / "outputs_empty"
    empty_outputs_dir.mkdir()
    text = module.build_manuscript(empty_outputs_dir)
    assert module.PENDING_NOTICE in text
    assert "## Results" in text
    assert "## Conclusion" in text
    conclusion_section = text.split("## Conclusion")[1]
    assert module.PENDING_NOTICE in conclusion_section


def test_full_manuscript_build_runs_against_real_outputs_dir_without_error():
    """End-to-end smoke test against the actual outputs/ directory as
    it exists in this repository right now. As of Phase 8, real
    (synthetic-validated-methodology, real-data) result artifacts exist
    for all four RESULTS_MANIFEST entries, so this must NOT render
    PENDING -- it must load and display them."""
    module = _load_builder_module()
    text = module.build_manuscript(REPO_ROOT / "outputs")
    assert "## Results" in text
    assert "## Conclusion" in text
    results_section = text.split("## Results")[1].split("## Conclusion")[0]
    assert module.PENDING_NOTICE not in results_section
    for expected in (
        "Track1 Summary",
        "Track2 Summary",
        "Fairness Fixed Threshold Summary",
        "Fairness Youden Calibrated Summary",
        "Dataset Characteristics",
    ):
        assert (
            expected in results_section
        ), f"missing expected results table: {expected}"
