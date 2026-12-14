"""Keep the journal's Word styles and make both tables legible at print size."""

import sys
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

doc = Document(sys.argv[1])
assert len(doc.tables) == 2
section = doc.sections[0]
width = section.page_width - section.left_margin - section.right_margin
for table, fractions in zip(doc.tables, [[0.20, 0.20, 0.20, 0.20, 0.20], [0.26, 0.29, 0.31, 0.14]]):
    table.autofit = False
    for column, amount in zip(table.columns, fractions):
        column.width = round(width * amount)
    for i, row in enumerate(table.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, amount in zip(row.cells, fractions):
            cell.width = round(width * amount)
            fill = OxmlElement("w:shd")
            fill.set(qn("w:fill"), "244A61" if i == 0 else "EDF3F6" if i % 2 else "F9FAFC")
            cell._tc.get_or_add_tcPr().append(fill)
            for p in cell.paragraphs:
                fmt = p.paragraph_format
                fmt.space_before = fmt.space_after = Pt(4)
                fmt.line_spacing = 1.1
                fmt.keep_with_next = i < len(table.rows) - 1
                for run in p.runs:
                    run.font.size = Pt(10)
                    if not i:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
for p in doc.paragraphs:
    if p.text in {"References", "Tables", "Figure legends"}:
        p.paragraph_format.page_break_before = True
    if p.text.startswith(("Table 1.", "Table 2.")) or p.style.name.startswith("Heading"):
        p.paragraph_format.keep_with_next = True
    if p.style.name == "Compact":
        p.paragraph_format.keep_together = True
    if "[Author" in p.text or "[Verify" in p.text or "[Confirm" in p.text:
        p.paragraph_format.keep_together = True
    p.paragraph_format.widow_control = True
title = doc.paragraphs[0]
title.paragraph_format.line_spacing = 1.18
title.paragraph_format.space_after = Pt(12)
for run in title.runs:
    run.font.size = Pt(16)
    run.bold = True
footer = section.footer.paragraphs[0]
if not footer.text.strip() and "PAGE" not in footer._p.xml:
    footer.alignment = 2
    footer._p.get_or_add_pPr().append(OxmlElement("w:suppressLineNumbers"))
    prefix = footer.add_run("Author review draft     ")
    prefix.font.size = Pt(9)
    prefix.font.color.rgb = RGBColor(95, 107, 117)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
doc.save(sys.argv[1])
