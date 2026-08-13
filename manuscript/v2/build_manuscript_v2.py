#!/usr/bin/env python3
"""Builds manuscript/v2/manuscript_v2.md from static methods prose plus
corrected result artifacts loaded from `outputs/` (never from
outputs/legacy_pre_methodology_v2/, and never typed as literal numbers
in this file). Repository engineering requirement: "Remove hard-coded
results from manuscript-generation scripts" -- verified by
tests/integration/test_manuscript_v2_consistency.py, which scans this
file's source for decimal literals in string context and fails the
build if any are found outside the documented allowlist.

If no corrected result artifacts exist yet (true as of Phase 7 -- the
real-data run is Phase 8, gated), every Results/Conclusion subsection
renders "**PENDING CORRECTED ANALYSIS**" instead of inventing or
reusing legacy numbers. See docs/audit/remediation_plan.md Phase 8.
"""
import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT_DIR = Path(__file__).resolve().parent
SECTIONS_DIR = MANUSCRIPT_DIR / "sections"
LEGACY_OUTPUTS_DIR = REPO_ROOT / "outputs" / "legacy_pre_methodology_v2"

PENDING_NOTICE = "**PENDING CORRECTED ANALYSIS**"

# Expected corrected-result artifact paths (Phase 8 output contract).
# Each entry: {display_name: relative path under outputs/}. None of
# these exist yet; the loader below tolerates that and renders PENDING
# rather than falling back to the legacy path or a hardcoded number.
RESULTS_MANIFEST = {
    "dataset_characteristics": "dataset/table1_characteristics.csv",
    "track1_summary": "track1_formal_dp/summary.csv",
    "track1_nonprivate_summary": "track1_formal_dp/nonprivate_summary.csv",
    "track1_achieved_epsilon_summary": "track1_formal_dp/achieved_epsilon_summary.csv",
    "track1_threshold_recalibrated_summary": (
        "track1_formal_dp/threshold_recalibrated_summary.csv"
    ),
    "track1_threshold_recalibrated_thresholds": (
        "track1_formal_dp/threshold_recalibrated_thresholds.csv"
    ),
    "track2_summary": "track2_perturbation_robustness/summary.csv",
    "track2_composition_summary": (
        "track2_perturbation_robustness/composition_summary.csv"
    ),
    "fairness_summary": "fairness/subgroup_metrics_summary.csv",
    "fairness_gap_summary": "fairness/gap_summary.csv",
    "fairness_summary_expanded": "fairness/subgroup_metrics_summary_expanded.csv",
    "fairness_gap_summary_expanded": "fairness/gap_summary_expanded.csv",
}


def load_corrected_results(outputs_dir: Path = REPO_ROOT / "outputs") -> dict:
    """Returns {name: DataFrame} for every manifest entry that
    actually exists under outputs_dir. Never reads from
    outputs/legacy_pre_methodology_v2/ -- that path is not even
    consulted here."""
    if outputs_dir.resolve() == LEGACY_OUTPUTS_DIR.resolve():
        raise ValueError(
            "Refusing to load corrected results from the legacy output path."
        )
    results = {}
    for name, rel_path in RESULTS_MANIFEST.items():
        path = outputs_dir / rel_path
        if path.exists():
            results[name] = pd.read_csv(path)
    return results


def render_dataframe_as_markdown_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def render_results_section(results: dict) -> str:
    if not results:
        return (
            f"{PENDING_NOTICE}\n\n"
            "No corrected result artifacts were found under `outputs/` "
            "(excluding `outputs/legacy_pre_methodology_v2/`, which this "
            "builder never reads). The methodology described above "
            "(Sections 2-8) has been implemented and validated against "
            "synthetic fixtures (run `pytest tests/ -v` for the current "
            "pass count -- see `docs/audit/remediation_plan.md`), but "
            "no real BRSET data "
            "has been analysed under it. Phase 8 (`docs/audit/"
            "remediation_plan.md`) is gated behind explicit "
            "authorisation and a completed review of Phases 1-7."
        )
    parts = []
    for name, df in results.items():
        parts.append(
            f"### {name.replace('_', ' ').title()}\n\n"
            f"{render_dataframe_as_markdown_table(df)}\n"
        )
    return "\n".join(parts)


def render_conclusion_section(results: dict) -> str:
    if not results:
        return (
            f"{PENDING_NOTICE}\n\n"
            "No conclusions are drawn in this document. Drawing a "
            "conclusion before a corrected real-data result exists "
            "would repeat the exact defect this remediation program "
            "was created to fix (see `docs/audit/"
            "current_methodology_audit.md`). This section will be "
            "rewritten from the corrected Phase 8 results, and only "
            "from them."
        )
    # Even with results present, this function must not synthesize
    # prose beyond what a human author writes per-run -- placeholder
    # kept intentionally minimal.
    return (
        f"{len(results)} corrected result artifact(s) loaded. "
        "Conclusion prose must be authored by a human reviewer "
        "referencing the tables above; this builder does not "
        "auto-generate interpretive claims from numbers."
    )


def load_static_sections() -> dict:
    sections = {}
    for path in sorted(SECTIONS_DIR.glob("*.md")):
        sections[path.stem] = path.read_text()
    return sections


def build_manuscript(outputs_dir: Path = REPO_ROOT / "outputs") -> str:
    static = load_static_sections()
    results = load_corrected_results(outputs_dir)

    parts = [static["00_title_and_status"]]
    for key in sorted(k for k in static if k not in ("00_title_and_status",)):
        parts.append(static[key])

    parts.append("## Results\n\n" + render_results_section(results))
    parts.append("## Conclusion\n\n" + render_conclusion_section(results))
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"))
    parser.add_argument("--out", default=str(MANUSCRIPT_DIR / "manuscript_v2.md"))
    args = parser.parse_args()

    text = build_manuscript(Path(args.outputs_dir))
    Path(args.out).write_text(text)
    print(f"Wrote {args.out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
