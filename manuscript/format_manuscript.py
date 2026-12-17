"""Apply the journal layout to Pandoc's editable Word output."""

import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

doc = Document(sys.argv[1])
section = doc.sections[0]
section.page_width, section.page_height = Mm(210), Mm(297)
section.top_margin = section.bottom_margin = Mm(22)
section.left_margin = Mm(26)
section.right_margin = Mm(21)
width = section.page_width - section.left_margin - section.right_margin
column_widths = [
    (0.19, 0.19, 0.22, 0.19, 0.21),
    (0.26, 0.29, 0.31, 0.14),
    (0.105, 0.11, 0.075, 0.11, 0.29, 0.15, 0.16),
]
if len(doc.tables) != len(column_widths):
    raise ValueError("Update widths for the revised tables")


def element(tag, **attrs):
    node = OxmlElement("w:" + tag)
    for key, value in attrs.items():
        node.set(qn("w:" + key), str(value))
    return node


def rule(parent, name):
    parent.append(element(name, val="single", sz=5, space=0, color="000000"))


for table, fractions in zip(doc.tables, column_widths):
    table.autofit = False
    if len(table.columns) != len(fractions) or abs(sum(fractions) - 1) > 0.0001:
        raise ValueError("Invalid column width specification")
    props = table._tbl.tblPr
    for tag in ("tblStyle", "tblLook", "tblBorders"):
        for old in props.findall(qn("w:" + tag)):
            props.remove(old)
    borders = element("tblBorders")
    rule(borders, "top")
    rule(borders, "bottom")
    props.append(borders)
    for col, amount in zip(table.columns, fractions):
        col.width = round(width * amount)
    for i, row in enumerate(table.rows):
        rp = row._tr.get_or_add_trPr()
        rp.append(element("cantSplit"))
        if i == 0:
            rp.append(element("tblHeader"))
        for cell, amount in zip(row.cells, fractions):
            cell.width = round(width * amount)
            cp = cell._tc.get_or_add_tcPr()
            for old in cp.findall(qn("w:shd")):
                cp.remove(old)
            if i == 0:
                edge = element("tcBorders")
                rule(edge, "bottom")
                cp.append(edge)
            for p in cell.paragraphs:
                fmt = p.paragraph_format
                fmt.space_before = fmt.space_after = Pt(2)
                fmt.line_spacing = 2.0
                fmt.keep_with_next = True
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0, 0, 0)
                    if i == 0:
                        run.bold = True

for style in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if style in doc.styles:
        st = doc.styles[style]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12)
        st.paragraph_format.line_spacing = 2.0
for p in doc.paragraphs:
    fmt = p.paragraph_format
    fmt.line_spacing = 2.0
    fmt.widow_control = True
    fmt.space_after = Pt(0)
    if p.text.startswith("Table ") or p.style.name.startswith("Heading"):
        fmt.keep_with_next = True
        fmt.keep_together = True
    if p.text.startswith(
        ("Additional file 1 (", "Energy density", "The blocking buffer", "Glucose readings appear")
    ):
        fmt.keep_together = True
    if p.style.name == "Compact":
        fmt.keep_together = True
    if p.text.startswith(("¹ ", "² ", "³ ", "* Correspondence")):
        for run in p.runs:
            run.font.size = Pt(11)

# Keep each author's given and family names together on the title page.
byline = doc.paragraphs[1]
byline.paragraph_format.keep_together = True
for run in byline.runs:
    run.text = run.text.replace(" ", "\u00a0").replace(",\u00a0", ", ").replace(
        "\u00a0and\u00a0", " and "
    )

title = doc.paragraphs[0]
title.paragraph_format.space_after = Pt(6)
title.paragraph_format.space_before = Pt(0)
for run in title.runs:
    run.font.size = Pt(16)
    run.bold = True
footer = section.footer.paragraphs[0]
footer.clear()
footer.alignment = 2
footer._p.get_or_add_pPr().append(element("suppressLineNumbers"))
footer._p.append(element("fldSimple", instr="PAGE"))
doc.core_properties.title = title.text
doc.core_properties.author = "Matías A. Carrillo-Muñoz et al."
doc.core_properties.subject = "Research article for Biological Research"
doc.save(sys.argv[1])
