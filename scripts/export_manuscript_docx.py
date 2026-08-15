#!/usr/bin/env python3
"""Converts manuscript/v2/manuscript_v2.md to a .docx file for
reading/editing outside a markdown viewer.

Deliberately does not use pandoc (not installed in this environment,
and not a declared project dependency) -- uses python-docx, which is
already pinned in requirements.txt. This is a rendering step only: it
reads the already-generated manuscript_v2.md verbatim and re-typesets
it as .docx. It does not recompute, alter, or invent any content --
run manuscript/v2/build_manuscript_v2.py first if the .md is stale.

    python3 scripts/export_manuscript_docx.py
"""
import re
import xml.sax.saxutils as sax
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.shared import Inches, Pt

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

REPO_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = Path(__file__).resolve().parents[1] / "manuscript" / "v2"
SOURCE_MD = MANUSCRIPT_DIR / "manuscript_v2.md"
OUT_DOCX = MANUSCRIPT_DIR / "manuscript_v2.docx"

INLINE_PATTERN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")


def _add_styled_run(paragraph, text: str, bold: bool, italic: bool, code: bool) -> None:
    if not text:
        return
    run = paragraph.add_run(text)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    if code:
        run.font.name = "Courier New"


def add_inline_runs(
    paragraph, text: str, bold: bool = False, italic: bool = False, code: bool = False
) -> None:
    """Splits text on **bold**, *italic*, and `code` spans and adds
    each as a separately-styled run, preserving plain text between
    them verbatim. Recurses into bold/italic matches so a nested span
    (e.g. **`code`**, bold containing inline code) is styled with
    both attributes rather than leaking its markers as literal text
    -- a flat single-pass split treats the whole bold match as one
    run and never re-examines its interior for the nested backticks."""
    pos = 0
    for match in INLINE_PATTERN.finditer(text):
        if match.start() > pos:
            _add_styled_run(paragraph, text[pos : match.start()], bold, italic, code)
        token = match.group(0)
        if token.startswith("**"):
            add_inline_runs(paragraph, token[2:-2], bold=True, italic=italic, code=code)
        elif token.startswith("`"):
            _add_styled_run(paragraph, token[1:-1], bold, italic, True)
        else:
            add_inline_runs(paragraph, token[1:-1], bold=bold, italic=True, code=code)
        pos = match.end()
    if pos < len(text):
        _add_styled_run(paragraph, text[pos:], bold, italic, code)


def split_blocks(lines: list) -> list:
    """Splits the document into blocks separated by one or more blank
    lines. Code fences (``` ... ```) are kept as single blocks even if
    they contain blank lines."""
    blocks = []
    current: list = []
    in_code_fence = False
    for line in lines:
        stripped = line.rstrip("\n")
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            current.append(stripped)
            if not in_code_fence:
                blocks.append(current)
                current = []
            continue
        if in_code_fence:
            current.append(stripped)
            continue
        if stripped.strip() == "":
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(stripped)
    if current:
        blocks.append(current)
    return blocks


def strip_inline_markup(text: str) -> str:
    """For table cells: drop **bold**/*italic*/`code` markers rather
    than rendering per-cell runs. Necessary for speed -- see
    _table_xml's docstring -- and reasonable here because manuscript
    table cells are numeric/CSV-derived data, never prose that
    depends on inline emphasis to be readable."""
    text = INLINE_PATTERN.sub(lambda m: m.group(0).strip("*`"), text)
    return text


def _table_cell_xml(text: str, cell_w: int, bold: bool) -> str:
    rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
    escaped = sax.escape(strip_inline_markup(text))
    return (
        f'<w:tc><w:tcPr><w:tcW w:w="{cell_w}" w:type="dxa"/></w:tcPr>'
        f'<w:p><w:r>{rpr}<w:t xml:space="preserve">{escaped}</w:t></w:r></w:p></w:tc>'
    )


def _table_xml(rows: list) -> str:
    """Builds a <w:tbl> XML string directly rather than going through
    python-docx's add_table()/table.cell() API, which has severe
    per-cell overhead that makes tables with a few hundred rows take
    minutes (measured: a 352x30 table did not finish add_table() alone
    in 2+ minutes). Direct XML construction + a single parse_xml() +
    single element insert renders the same table in well under a
    second. Verified round-trip readable by python-docx afterward."""
    n_cols = max(len(r) for r in rows)
    cell_w = max(int(9360 / n_cols), 200)
    grid = "".join(f'<w:gridCol w:w="{cell_w}"/>' for _ in range(n_cols))
    row_xmls = []
    for i, row in enumerate(rows):
        padded = list(row) + [""] * (n_cols - len(row))
        cells = "".join(_table_cell_xml(v, cell_w, bold=(i == 0)) for v in padded)
        row_xmls.append(f"<w:tr>{cells}</w:tr>")
    return (
        f'<w:tbl xmlns:w="{W_NS}">'
        '<w:tblPr><w:tblStyle w:val="TableGrid"/>'
        '<w:tblW w:w="0" w:type="auto"/></w:tblPr>'
        f"<w:tblGrid>{grid}</w:tblGrid>" + "".join(row_xmls) + "</w:tbl>"
    )


def render_table(doc: Document, lines: list) -> None:
    rows = [line for line in lines if not re.match(r"^\|[\s:|-]+\|$", line)]
    parsed = [
        [cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows
    ]
    if not parsed:
        return
    tbl_element = parse_xml(_table_xml(parsed))
    doc.element.body.append(tbl_element)
    doc.add_paragraph()


def render_image(doc: Document, line: str) -> None:
    match = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
    if not match:
        return
    _alt, rel_path = match.groups()
    img_path = (MANUSCRIPT_DIR / rel_path).resolve()
    if img_path.exists():
        doc.add_picture(str(img_path), width=Inches(6.0))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        p = doc.add_paragraph()
        p.add_run(f"[missing figure: {rel_path}]").italic = True


def render_code_block(doc: Document, lines: list) -> None:
    body = [line for line in lines if not line.startswith("```")]
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    run = p.add_run("\n".join(body))
    run.font.name = "Courier New"
    run.font.size = Pt(9)


def render_list(doc: Document, lines: list, ordered: bool) -> None:
    style = "List Number" if ordered else "List Bullet"
    item_re = re.compile(r"^(?:-\s+|\d+\.\s+)(.*)$")
    items: list = []
    for line in lines:
        m = item_re.match(line)
        if m:
            items.append(m.group(1))
        elif items:
            items[-1] += " " + line.strip()
        else:
            items.append(line)
    for item in items:
        p = doc.add_paragraph(style=style)
        add_inline_runs(p, item)


def render_paragraph(doc: Document, lines: list) -> None:
    text = " ".join(line.strip() for line in lines)
    p = doc.add_paragraph()
    add_inline_runs(p, text)


def render_heading(doc: Document, line: str) -> None:
    level = len(line) - len(line.lstrip("#"))
    text = line[level:].strip()
    if level == 1:
        heading = doc.add_heading(level=0)
        add_inline_runs(heading, text)
    else:
        heading = doc.add_heading(level=min(level - 1, 4))
        add_inline_runs(heading, text)


def build_docx(source_md: Path, out_docx: Path) -> None:
    lines = source_md.read_text().splitlines()
    blocks = split_blocks(lines)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for block in blocks:
        first = block[0]
        if first.startswith("#"):
            render_heading(doc, first)
        elif first.startswith("```"):
            render_code_block(doc, block)
        elif first.startswith("!["):
            render_image(doc, first)
        elif all(line.startswith("|") for line in block):
            render_table(doc, block)
        elif re.match(r"^-\s+", first):
            render_list(doc, block, ordered=False)
        elif re.match(r"^\d+\.\s+", first):
            render_list(doc, block, ordered=True)
        else:
            render_paragraph(doc, block)

    doc.save(str(out_docx))


def main():
    if not SOURCE_MD.exists():
        raise SystemExit(
            f"{SOURCE_MD} not found -- run "
            f"manuscript/v2/build_manuscript_v2.py first."
        )
    build_docx(SOURCE_MD, OUT_DOCX)
    print(f"Wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
