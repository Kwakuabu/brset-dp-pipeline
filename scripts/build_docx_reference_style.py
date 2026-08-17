#!/usr/bin/env python3
"""Builds the pandoc reference-doc used to style manuscript_draft.docx
and manuscript_tables.docx: 12pt Times New Roman, double-spaced, 1in
margins, a page-number field in the footer. Starts from pandoc's own
default reference.docx (`pandoc --print-default-data-file
reference.docx`) and overrides every paragraph style pandoc actually
assigns to body content -- Normal, Body Text, First Paragraph, and
Compact (used for table-cell paragraphs) -- explicitly, rather than
relying on Word's style-inheritance chain, since at least one
rendering path (macOS QuickLook's docx previewer) was observed not to
honor inherited line-spacing correctly even though the underlying OOXML
was verified correct by direct XML inspection.
"""
import subprocess
from pathlib import Path

import docx
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "manuscript"
    / "draft_for_human_review"
    / "reference_style.docx"
)

BODY_STYLES = ["Normal", "Body Text", "First Paragraph", "Compact"]
HEADING_STYLES = [
    ("Title", 16),
    ("Heading 1", 14),
    ("Heading 2", 13),
    ("Heading 3", 12),
]


def add_page_number_field(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def main():
    base_bytes = subprocess.run(
        ["pandoc", "--print-default-data-file", "reference.docx"],
        capture_output=True,
        check=True,
    ).stdout
    tmp_base = OUT_PATH.with_suffix(".base.docx")
    tmp_base.write_bytes(base_bytes)
    d = docx.Document(tmp_base)

    for name in BODY_STYLES:
        st = d.styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12)
        pf = st.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        rpr = st.element.get_or_add_rPr()
        r_fonts = rpr.find(qn("w:rFonts"))
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            rpr.append(r_fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            r_fonts.set(qn(attr), "Times New Roman")

    for name, size in HEADING_STYLES:
        st = d.styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(6)

    for section in d.sections:
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)

    footer = d.sections[0].footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = 1
    add_page_number_field(p)

    d.save(OUT_PATH)
    tmp_base.unlink()
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
