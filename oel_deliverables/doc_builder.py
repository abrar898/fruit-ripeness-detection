"""
doc_builder.py
--------------
Turns a simple list of "blocks" into a Word file (python-docx) and a PDF file
(reportlab), so the report's .docx and .pdf always contain the same text.

A block is a tuple:
  ("title_page", dict)            ("h1", text)        ("h2", text)
  ("p", text)                     ("bullets", [text, ...])
  ("numbered", [text, ...])       ("table", header, rows, widths)
  ("image", path, width_cm, caption)                  ("code", text)
  ("note", text)                  ("qa", number, question, answer)
  ("pagebreak",)

Inside text, **double stars** make words bold.
"""

import os
import re

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for readers)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FOREST = "1B4332"
LEAF = "2D6A4F"
MANGO = "F4A261"
CREAM = "FBF7F0"
GREY = "5F6B66"

BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")


def split_bold(text):
    """'a **b** c' -> [('a ', False), ('b', True), (' c', False)]"""
    parts, last = [], 0
    for match in BOLD_PATTERN.finditer(text):
        if match.start() > last:
            parts.append((text[last:match.start()], False))
        parts.append((match.group(1), True))
        last = match.end()
    if last < len(text):
        parts.append((text[last:], False))
    return parts


# =====================================================================
# WORD (.docx)
# =====================================================================
def _shade(cell, hex_color):
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_color)
    properties.append(shading)


def _paragraph_shading(paragraph, hex_color):
    properties = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_color)
    properties.append(shading)


def _left_border(paragraph, hex_color):
    properties = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "24")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), hex_color)
    borders.append(left)
    properties.append(borders)


def _add_runs(paragraph, text, size=None, color=None):
    for piece, bold in split_bold(text):
        run = paragraph.add_run(piece)
        run.bold = bold
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = RGBColor.from_string(color)


def _page_number_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)


def _setup_styles(document):
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, color, before, after in [("Heading 1", 16, FOREST, 18, 8),
                                             ("Heading 2", 13, LEAF, 12, 4),
                                             ("Title", 26, FOREST, 0, 6)]:
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        rfonts = style.element.rPr.rFonts
        for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attribute), "Calibri")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True


def build_docx(blocks, path, header_text="", watermark=""):
    document = Document()
    _setup_styles(document)

    section = document.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)   # A4
    for side in ("left_margin", "right_margin"):
        setattr(section, side, Cm(2.3))
    section.top_margin = section.bottom_margin = Cm(2.2)
    usable_cm = 21.0 - 2 * 2.3

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if watermark:
        _add_runs(header, f"**{watermark}**", size=9, color="C0392B")
    else:
        _add_runs(header, header_text, size=9, color=GREY)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Page ")
    run.font.size = Pt(9)
    _page_number_field(footer)

    for block in blocks:
        kind = block[0]

        if kind == "title_page":
            info = block[1]
            for _ in range(3):
                document.add_paragraph()
            if info.get("top"):
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_runs(p, info["top"], size=13, color=GREY)
            p = document.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(info["title"])
            if info.get("subtitle"):
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_runs(p, info["subtitle"], size=14, color=LEAF)
            document.add_paragraph()
            if watermark:
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_runs(p, f"**{watermark}**", size=12, color="C0392B")
            table = document.add_table(rows=0, cols=2)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for label, value in info.get("rows", []):
                cells = table.add_row().cells
                cells[0].width, cells[1].width = Cm(5), Cm(8)
                _add_runs(cells[0].paragraphs[0], f"**{label}**")
                _add_runs(cells[1].paragraphs[0], value)
            document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

        elif kind == "h1":
            document.add_heading(block[1], level=1)
        elif kind == "h2":
            document.add_heading(block[1], level=2)

        elif kind == "p":
            _add_runs(document.add_paragraph(), block[1])

        elif kind == "bullets":
            for item in block[1]:
                _add_runs(document.add_paragraph(style="List Bullet"), item)

        elif kind == "numbered":
            for number, item in enumerate(block[1], start=1):
                p = document.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.8)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                p.paragraph_format.space_after = Pt(3)
                _add_runs(p, f"{number}.  " + item)

        elif kind == "table":
            _, header_row, rows, widths = block
            table = document.add_table(rows=1, cols=len(header_row))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            total = sum(widths)
            column_cm = [usable_cm * w / total for w in widths]
            for i, text in enumerate(header_row):
                cell = table.rows[0].cells[i]
                cell.width = Cm(column_cm[i])
                _shade(cell, FOREST)
                _add_runs(cell.paragraphs[0], f"**{text}**", size=9.5, color="FFFFFF")
            for row_index, row in enumerate(rows):
                cells = table.add_row().cells
                for i, text in enumerate(row):
                    cells[i].width = Cm(column_cm[i])
                    if row_index % 2 == 1:
                        _shade(cells[i], CREAM)
                    _add_runs(cells[i].paragraphs[0], str(text), size=9.5)
            document.add_paragraph()

        elif kind == "image":
            _, image_path, width_cm, caption = block
            if os.path.exists(image_path):
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(image_path, width=Cm(min(width_cm, usable_cm)))
            if caption:
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_runs(p, caption, size=9.5, color=GREY)

        elif kind == "code":
            for line in block[1].split("\n"):
                p = document.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                _paragraph_shading(p, "F1EEE6")
                run = p.add_run(line if line else " ")
                run.font.name = "Consolas"
                run.font.size = Pt(8.5)
            document.add_paragraph()

        elif kind == "note":
            p = document.add_paragraph()
            _paragraph_shading(p, "FDF1E6")
            _left_border(p, MANGO)
            _add_runs(p, block[1])

        elif kind == "qa":
            _, number, question, answer = block
            p = document.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            _add_runs(p, f"**Q{number}. {question}**", color=FOREST)
            p = document.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            _add_runs(p, answer)

        elif kind == "pagebreak":
            document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

        else:
            raise ValueError(f"Unknown block type: {kind}")

    document.core_properties.title = header_text
    document.save(path)


# =====================================================================
# PDF (reportlab)
# =====================================================================
_FONTS_READY = False


def _register_fonts():
    global _FONTS_READY
    if _FONTS_READY:
        return
    fonts = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
    pdfmetrics.registerFont(TTFont("Calibri", os.path.join(fonts, "calibri.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-Bold", os.path.join(fonts, "calibrib.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-Italic", os.path.join(fonts, "calibrii.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-BoldItalic", os.path.join(fonts, "calibriz.ttf")))
    pdfmetrics.registerFont(TTFont("Consolas", os.path.join(fonts, "consola.ttf")))
    pdfmetrics.registerFontFamily("Calibri", normal="Calibri", bold="Calibri-Bold",
                                  italic="Calibri-Italic", boldItalic="Calibri-BoldItalic")
    _FONTS_READY = True


def _markup(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return BOLD_PATTERN.sub(r"<b>\1</b>", text)


def build_pdf(blocks, path, header_text="", watermark=""):
    _register_fonts()
    hex_color = lambda h: colors.HexColor("#" + h)  # noqa: E731

    body = ParagraphStyle("body", fontName="Calibri", fontSize=11, leading=14.5,
                          spaceAfter=6)
    small = ParagraphStyle("small", parent=body, fontSize=9.5, leading=12, spaceAfter=0)
    small_white = ParagraphStyle("smallw", parent=small, textColor=colors.white)
    caption = ParagraphStyle("caption", parent=small, alignment=TA_CENTER,
                             textColor=hex_color(GREY), spaceAfter=10)
    h1 = ParagraphStyle("h1", fontName="Calibri-Bold", fontSize=16, leading=20,
                        textColor=hex_color(FOREST), spaceBefore=16, spaceAfter=8,
                        keepWithNext=1)
    h2 = ParagraphStyle("h2", fontName="Calibri-Bold", fontSize=13, leading=16,
                        textColor=hex_color(LEAF), spaceBefore=10, spaceAfter=4,
                        keepWithNext=1)
    title = ParagraphStyle("title", fontName="Calibri-Bold", fontSize=26, leading=31,
                           textColor=hex_color(FOREST), alignment=TA_CENTER, spaceAfter=10)
    centre = ParagraphStyle("centre", parent=body, alignment=TA_CENTER, fontSize=13,
                            leading=17, textColor=hex_color(GREY))
    subtitle = ParagraphStyle("subtitle", parent=centre, textColor=hex_color(LEAF), fontSize=14)
    warning = ParagraphStyle("warning", parent=centre, textColor=hex_color("C0392B"))
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=16, bulletIndent=4, spaceAfter=3)
    numbered = ParagraphStyle("numbered", parent=body, leftIndent=18, bulletIndent=0,
                              spaceAfter=3)
    code = ParagraphStyle("code", fontName="Consolas", fontSize=8, leading=10,
                          backColor=hex_color("F1EEE6"), borderPadding=5, spaceAfter=10)
    note = ParagraphStyle("note", parent=body, backColor=hex_color("FDF1E6"),
                          borderColor=hex_color(MANGO), borderWidth=0, borderPadding=6,
                          leftIndent=6, spaceBefore=4, spaceAfter=10)
    question = ParagraphStyle("question", parent=body, fontName="Calibri-Bold",
                              textColor=hex_color(FOREST), spaceBefore=8, spaceAfter=2)
    answer = ParagraphStyle("answer", parent=body, leftIndent=14)

    page_width, page_height = A4
    margin = 2.3 * cm
    usable = page_width - 2 * margin

    def decorate(canvas, document):
        canvas.saveState()
        canvas.setFont("Calibri-Bold" if watermark else "Calibri", 9)
        canvas.setFillColor(hex_color("C0392B") if watermark else hex_color(GREY))
        canvas.drawRightString(page_width - margin, page_height - 1.3 * cm,
                               watermark or header_text)
        canvas.setFillColor(hex_color(GREY))
        canvas.setFont("Calibri", 9)
        canvas.drawCentredString(page_width / 2, 1.2 * cm, f"Page {document.page}")
        canvas.restoreState()

    story = []
    for block in blocks:
        kind = block[0]
        if kind == "title_page":
            info = block[1]
            story.append(Spacer(1, 3.5 * cm))
            if info.get("top"):
                story.append(Paragraph(_markup(info["top"]), centre))
                story.append(Spacer(1, 0.4 * cm))
            story.append(Paragraph(_markup(info["title"]), title))
            if info.get("subtitle"):
                story.append(Paragraph(_markup(info["subtitle"]), subtitle))
            story.append(Spacer(1, 1.2 * cm))
            if watermark:
                story.append(Paragraph(f"<b>{_markup(watermark)}</b>", warning))
                story.append(Spacer(1, 0.6 * cm))
            rows = [[Paragraph(f"<b>{_markup(a)}</b>", body), Paragraph(_markup(b), body)]
                    for a, b in info.get("rows", [])]
            if rows:
                table = Table(rows, colWidths=[5 * cm, 8.5 * cm])
                table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                           ("LINEBELOW", (0, 0), (-1, -1), 0.4,
                                            hex_color("E6DFD0"))]))
                story.append(table)
            story.append(PageBreak())
        elif kind == "h1":
            story.append(Paragraph(_markup(block[1]), h1))
        elif kind == "h2":
            story.append(Paragraph(_markup(block[1]), h2))
        elif kind == "p":
            story.append(Paragraph(_markup(block[1]), body))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(_markup(item), bullet, bulletText="•"))
        elif kind == "numbered":
            for number, item in enumerate(block[1], start=1):
                story.append(Paragraph(_markup(item), numbered, bulletText=f"{number}."))
        elif kind == "table":
            _, header_row, rows, widths = block
            total = sum(widths)
            column_widths = [usable * w / total for w in widths]
            data = [[Paragraph(f"<b>{_markup(str(t))}</b>", small_white) for t in header_row]]
            data += [[Paragraph(_markup(str(t)), small) for t in row] for row in rows]
            table = Table(data, colWidths=column_widths, repeatRows=1)
            style = [("BACKGROUND", (0, 0), (-1, 0), hex_color(FOREST)),
                     ("GRID", (0, 0), (-1, -1), 0.5, hex_color("CFC6B4")),
                     ("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("TOPPADDING", (0, 0), (-1, -1), 3),
                     ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
            for row_index in range(2, len(data), 2):
                style.append(("BACKGROUND", (0, row_index), (-1, row_index), hex_color(CREAM)))
            table.setStyle(TableStyle(style))
            story.append(table)
            story.append(Spacer(1, 0.35 * cm))
        elif kind == "image":
            _, image_path, width_cm, text = block
            parts = []
            if os.path.exists(image_path):
                picture = Image(image_path)
                width = min(width_cm * cm, usable)
                height = width * picture.imageHeight / picture.imageWidth
                if height > 17 * cm:                      # keep tall images on one page
                    height = 17 * cm
                    width = height * picture.imageWidth / picture.imageHeight
                picture.drawWidth, picture.drawHeight = width, height
                parts.append(picture)
            if text:
                parts.append(Paragraph(_markup(text), caption))
            story.append(KeepTogether(parts))
        elif kind == "code":
            story.append(Preformatted(block[1], code))
        elif kind == "note":
            story.append(Paragraph(_markup(block[1]), note))
        elif kind == "qa":
            _, number, q, a = block
            story.append(KeepTogether([Paragraph(_markup(f"Q{number}. {q}"), question),
                                       Paragraph(_markup(a), answer)]))
        elif kind == "pagebreak":
            story.append(PageBreak())
        else:
            raise ValueError(f"Unknown block type: {kind}")

    # Keep every heading on the same page as the block that follows it.
    grouped, waiting = [], []
    for flowable in story:
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            waiting.append(flowable)
            continue
        if waiting:
            grouped.append(KeepTogether(waiting + [flowable]))
            waiting = []
        else:
            grouped.append(flowable)
    story = grouped + waiting

    document = SimpleDocTemplate(path, pagesize=A4, leftMargin=margin, rightMargin=margin,
                                 topMargin=2.2 * cm, bottomMargin=2.2 * cm,
                                 title=header_text, author="")
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)
