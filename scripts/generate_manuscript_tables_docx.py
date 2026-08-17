#!/usr/bin/env python3
"""Builds manuscript_tables.md (the 5 main tables with their captions,
kept separate from prose for easy editing) and converts it to
manuscript_tables.docx via pandoc, using the same reference-doc
styling as manuscript_draft.docx. Captions are extracted directly from
manuscript_draft.md's bold "**Table N. ...**" lines -- never
retyped -- so the two documents can never drift out of sync.
"""
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"
DRAFT_MD = DRAFT_DIR / "manuscript_draft.md"
TABLES_DIR = DRAFT_DIR / "tables"
REFERENCE_DOCX = DRAFT_DIR / "reference_style.docx"

TABLE_FILES = [
    ("Table 1", "table1_dataset_characteristics.md"),
    ("Table 2", "table2_track1_utility.md"),
    ("Table 3", "table3_primary_fairness_comparison.md"),
    ("Table 4", "table4_intersectional_fairness.md"),
    ("Table 5", "table5_track2_summary.md"),
]


def extract_captions() -> dict:
    draft = DRAFT_MD.read_text()
    captions = {}
    for m in re.finditer(r"\*\*(Table \d)\. (.+?)\*\*(.+?)(?=\n\n)", draft, re.DOTALL):
        rest = re.sub(r"\s+", " ", (m.group(2) + m.group(3)).replace("\n", " ")).strip()
        captions[m.group(1)] = rest
    return captions


def main():
    captions = extract_captions()
    parts = [
        "# Manuscript Tables\n",
        "Tables 1-5 as they appear in `manuscript_draft.md`, "
        "extracted here for independent editing. Every caption below "
        "is copied verbatim from the main draft, not retyped.\n",
    ]
    for label, fname in TABLE_FILES:
        if label not in captions:
            raise ValueError(f"No caption found in manuscript_draft.md for {label}")
        table_md = (TABLES_DIR / fname).read_text()
        parts.append(f"**{label}. {captions[label]}**\n")
        parts.append(table_md)
    out_md = DRAFT_DIR / "manuscript_tables.md"
    out_md.write_text("\n".join(parts))
    print(f"Wrote {out_md}")

    out_docx = DRAFT_DIR / "manuscript_tables.docx"
    subprocess.run(
        [
            "pandoc",
            str(out_md),
            "--reference-doc",
            str(REFERENCE_DOCX),
            "--from=markdown+pipe_tables",
            "-o",
            str(out_docx),
            "--standalone",
        ],
        check=True,
        cwd=DRAFT_DIR,
    )
    print(f"Wrote {out_docx}")


if __name__ == "__main__":
    main()
