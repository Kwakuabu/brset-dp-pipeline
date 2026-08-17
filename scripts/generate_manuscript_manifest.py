#!/usr/bin/env python3
"""Computes the manuscript draft's main-text word count directly from
manuscript_draft.md (never hand-typed), writes it into the draft's
Title Page placeholder, and emits
manuscript/draft_for_human_review/manuscript_generation_manifest.json
tracing every generated deliverable back to its source files and the
git commit that produced them.

Main-text word count = Introduction through Conclusion (Sections 1-6
inclusive), the conventional scope for a journal word-count limit --
excludes the Title Page, Structured Abstract, Declarations,
References, and Supplementary Material Index sections, and within
that range excludes markdown table rows, image embed lines, and
bracketed [CITATION NEEDED: ...] / [TO BE COMPLETED ...] placeholder
text (not prose contributed by this draft).
"""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"
DRAFT_MD = DRAFT_DIR / "manuscript_draft.md"
DOCX_PAGE_LIMIT = 45

WORD_COUNT_PLACEHOLDER_RE = re.compile(
    r"\*\*Word count:\*\* (?:\[TO BE COMPUTED.*?\]|\d+ \(main text.*?\))", re.DOTALL
)
BRACKET_PLACEHOLDER_RE = re.compile(r"\[(?:CITATION NEEDED|TO BE COMPLETED)[^\]]*\]")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def compute_main_text_word_count(text: str) -> int:
    start = text.index("# 1. Introduction")
    end = text.index("# 7. Declarations")
    body = text[start:end]
    body = BRACKET_PLACEHOLDER_RE.sub("", body)
    kept_lines = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            continue
        if stripped.startswith("!["):
            continue
        if stripped in ("---", ""):
            continue
        kept_lines.append(line)
    prose = "\n".join(kept_lines)
    return len(prose.split())


def inject_word_count(text: str, word_count: int) -> str:
    replacement = (
        f"**Word count:** {word_count} (main text, Sections 1-6: "
        "Introduction through Conclusion; excludes Title Page, "
        "Structured Abstract, Declarations, References, tables, "
        "figures, and Supplementary Material Index; computed by "
        "scripts/generate_manuscript_manifest.py directly from this "
        "file, not hand-counted)"
    )
    new_text, n = WORD_COUNT_PLACEHOLDER_RE.subn(replacement, text)
    if n != 1:
        raise ValueError(
            f"Expected exactly 1 word-count placeholder, found {n} replaced"
        )
    return new_text


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def render_docx_visual_qa_proxy() -> dict:
    """Renders a formatting-matched PDF (pandoc+xelatex, same margins/
    font/spacing as reference_style.docx) purely to measure page count
    for the DOCX page-count gate (Part G item 12). This is a proxy,
    not the actual DOCX renderer -- Word's own AppleScript "save as"
    PDF export was found non-functional in this repository's dev
    environment. The real DOCX's OOXML (margins, font, line spacing)
    was separately verified by direct XML inspection to match this
    proxy's settings; see docs/audit/final_manuscript_correction_log.md.
    Returns method="unavailable" if xelatex is not installed, rather
    than failing the whole manifest generation."""
    if shutil.which("pandoc") is None or shutil.which("xelatex") is None:
        return {"method": "unavailable", "reason": "pandoc or xelatex not installed"}
    proxy_pdf = DRAFT_DIR / ".manuscript_draft_visual_qa_proxy.pdf"
    try:
        subprocess.run(
            [
                "pandoc",
                str(DRAFT_MD),
                "--from=markdown+pipe_tables",
                "--pdf-engine=xelatex",
                "-V",
                "geometry:margin=1in",
                "-V",
                "fontsize=12pt",
                "-V",
                "linestretch=2",
                "-V",
                "mainfont=Times New Roman",
                "-o",
                str(proxy_pdf),
            ],
            check=True,
            cwd=DRAFT_DIR,
            capture_output=True,
        )
        pdfinfo = subprocess.run(
            ["pdfinfo", str(proxy_pdf)], capture_output=True, text=True, check=True
        ).stdout
        match = re.search(r"^Pages:\s+(\d+)", pdfinfo, re.MULTILINE)
        page_count = int(match.group(1)) if match else None
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return {"method": "unavailable", "reason": str(exc)}
    finally:
        proxy_pdf.unlink(missing_ok=True)
    return {
        "method": (
            "pandoc+xelatex formatting-matched proxy (12pt Times New "
            "Roman, double-spaced, 1in margins) -- real docx OOXML "
            "verified separately to match these settings by direct "
            "inspection of word/document.xml and word/styles.xml"
        ),
        "page_count": page_count,
        "page_limit": DOCX_PAGE_LIMIT,
        "within_limit": page_count is not None and page_count <= DOCX_PAGE_LIMIT,
    }


SOURCE_TABLES = {
    "table1_dataset_characteristics": "outputs/dataset/table1_characteristics.csv",
    "table2_track1_utility": (
        "outputs/track1_formal_dp/discrimination_calibration_summary.csv"
    ),
    "table3_primary_fairness_comparison": (
        "outputs/fairness_corrected/youden_calibrated/gap_summary.csv"
    ),
    "table4_intersectional_fairness": (
        "outputs/fairness_corrected/youden_calibrated/gap_summary.csv"
    ),
    "table5_track2_summary": (
        "outputs/track2_perturbation_robustness/full/"
        "discrimination_calibration_summary.csv"
    ),
}
SOURCE_FIGURES = {
    "figure1": "outputs/track1_formal_dp/discrimination_calibration_summary.csv",
    "figure2": "outputs/track1_formal_dp/threshold_recalibrated_summary.csv",
    "figure3": "outputs/track1_formal_dp/achieved_epsilon_summary.csv",
    "figure4": "outputs/fairness_corrected/youden_calibrated/gap_summary.csv",
    "figure5": (
        "outputs/fairness_corrected/youden_calibrated/subgroup_metrics_summary.csv"
    ),
    "figure6": (
        "outputs/track2_perturbation_robustness/full/"
        "discrimination_calibration_summary.csv"
    ),
}


def compute_source_file_hashes() -> dict:
    """Acceptance criterion (Part G item 15): the conclusion must be
    regenerated or flagged if a source result changes. Hashing every
    source CSV at manifest-generation time lets a later test detect
    drift: if a source file's sha256 no longer matches what's recorded
    here, the manuscript was written against data that has since
    changed and must be regenerated."""
    all_paths = sorted(set(SOURCE_TABLES.values()) | set(SOURCE_FIGURES.values()))
    hashes = {}
    for rel_path in all_paths:
        full_path = REPO_ROOT / rel_path
        if full_path.exists():
            hashes[rel_path] = sha256_of(full_path)
    return hashes


def build_manifest(word_count: int) -> dict:
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    docx_visual_qa = render_docx_visual_qa_proxy()
    return {
        "generated_at": subprocess.run(
            ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True
        ).stdout.strip(),
        "generation_commit": commit,
        "generation_branch": branch,
        "working_tree_dirty_at_generation_time": dirty,
        "main_text_word_count": word_count,
        "main_text_word_count_scope": (
            "Sections 1-6 (Introduction through Conclusion); excludes "
            "Title Page, Structured Abstract, Declarations, References, "
            "Supplementary Material Index, markdown tables, and image "
            "embed lines"
        ),
        "main_text_word_count_target": "6000-8000",
        "deliverables": {
            "manuscript_draft.md": {
                "generated_by": "hand-authored prose + embedded tables/"
                "figures generated by scripts/generate_concise_"
                "manuscript_assets.py and scripts/generate_concise_"
                "fairness_assets.py",
                "path": str(DRAFT_MD.relative_to(REPO_ROOT)),
            },
            "reference_style.docx": {
                "generated_by": "scripts/build_docx_reference_style.py "
                "(12pt Times New Roman, double-spaced, 1in margins, "
                "page-number footer field; overrides Normal, Body Text, "
                "First Paragraph, and Compact styles explicitly, since "
                "at least one docx renderer was observed not to honor "
                "Word's style-inheritance chain for line spacing)",
                "path": str(
                    (DRAFT_DIR / "reference_style.docx").relative_to(REPO_ROOT)
                ),
            },
            "manuscript_draft.docx": {
                "generated_by": "scripts/generate_manuscript_draft_docx.py "
                "(pandoc manuscript_draft.md --reference-doc=reference_style.docx)",
                "path": str(
                    (DRAFT_DIR / "manuscript_draft.docx").relative_to(REPO_ROOT)
                ),
            },
            "manuscript_tables.docx": {
                "generated_by": "scripts/generate_manuscript_tables_docx.py "
                "(pandoc concatenation of tables/table{1..5}_*.md, "
                "captions copied verbatim from manuscript_draft.md, "
                "same reference-doc styling)",
                "path": str(
                    (DRAFT_DIR / "manuscript_tables.docx").relative_to(REPO_ROOT)
                ),
            },
            "supplementary_tables.xlsx": {
                "generated_by": "scripts/generate_supplementary_tables_xlsx.py",
                "path": str(
                    (DRAFT_DIR / "supplementary_tables.xlsx").relative_to(REPO_ROOT)
                ),
                "source_manifest": (
                    "manuscript/draft_for_human_review/supplementary_index.md"
                ),
            },
        },
        "source_tables": SOURCE_TABLES,
        "source_figures": SOURCE_FIGURES,
        "source_file_hashes": compute_source_file_hashes(),
        "docx_visual_qa": docx_visual_qa,
        "acceptance_checks": {
            "main_text_word_count_within_target": 6000 <= word_count <= 8000,
            "max_main_tables": 5,
            "max_main_figures": 6,
            "max_table_columns": 10,
            "docx_page_limit": DOCX_PAGE_LIMIT,
            "min_font_size_pt": 9,
        },
        "known_open_items": [
            "Author/affiliation/funding/COI/data-availability declarations "
            "are placeholders pending human completion (see Declarations "
            "section).",
            "All [CITATION NEEDED: ...] markers require a human author to "
            "supply and verify a real source -- see citation_checklist.md. "
            "None were fabricated.",
            "claim_verification_checklist.md has open rows pending human "
            "sign-off, listed in that file's Outstanding Action section.",
        ],
    }


def main():
    text = DRAFT_MD.read_text()
    word_count = compute_main_text_word_count(text)
    updated_text = inject_word_count(text, word_count)
    if updated_text != text:
        DRAFT_MD.write_text(updated_text)
        print(f"Updated word count in manuscript_draft.md: {word_count}")
    else:
        print(f"Word count already up to date: {word_count}")

    manifest = build_manifest(word_count)
    manifest_path = DRAFT_DIR / "manuscript_generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
