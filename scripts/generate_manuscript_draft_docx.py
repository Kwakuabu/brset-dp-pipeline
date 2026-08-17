#!/usr/bin/env python3
"""Converts manuscript_draft.md to manuscript_draft.docx via pandoc,
using the repository's own reference style
(manuscript/draft_for_human_review/reference_style.docx, built by
scripts/build_docx_reference_style.py). Run
build_docx_reference_style.py first if reference_style.docx does not
exist yet.
"""
import subprocess
from pathlib import Path

DRAFT_DIR = (
    Path(__file__).resolve().parents[1] / "manuscript" / "draft_for_human_review"
)
DRAFT_MD = DRAFT_DIR / "manuscript_draft.md"
REFERENCE_DOCX = DRAFT_DIR / "reference_style.docx"
OUT_DOCX = DRAFT_DIR / "manuscript_draft.docx"


def main():
    if not REFERENCE_DOCX.exists():
        raise FileNotFoundError(
            f"{REFERENCE_DOCX} not found -- run "
            "scripts/build_docx_reference_style.py first"
        )
    subprocess.run(
        [
            "pandoc",
            str(DRAFT_MD),
            "--reference-doc",
            str(REFERENCE_DOCX),
            "--from=markdown+pipe_tables",
            "-o",
            str(OUT_DOCX),
            "--standalone",
        ],
        check=True,
        cwd=DRAFT_DIR,
    )
    print(f"Wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
