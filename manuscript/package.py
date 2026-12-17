"""Prepare the journal supplement and collect the editable article and figures."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

from docx import Document
from docx.shared import Mm, Pt

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent if (HERE.parent / "Fig1").is_dir() else HERE.parent / "figures"
WORK = Path(sys.argv[1]).resolve()
sources = HERE.joinpath("manuscript_biolres.md").read_text(encoding="utf-8")
title, legend = sources.split("**Fig. S1. ", 1)[1].split("**", 1)
legend = legend.lstrip("\\").strip()
doc = Document()
section = doc.sections[0]
section.page_width = Mm(210)
section.page_height = Mm(297)
section.left_margin = section.right_margin = Mm(20)
section.top_margin = section.bottom_margin = Mm(21)
sty = doc.styles["Normal"]
sty.font.name = "Liberation Sans"
sty.font.size = Pt(10.5)
sty.paragraph_format.space_after = Pt(8)
sty.paragraph_format.line_spacing = 1.2
h = doc.add_paragraph().add_run("Additional file 1")
h.bold = True
h.font.size = Pt(14)
paper = doc.add_paragraph(sources.splitlines()[0].removeprefix("# "))
paper.paragraph_format.space_after = Pt(14)
doc.add_picture(str(FIGS / "FigS1/Figure_S1.png"), width=Mm(170))
doc.add_paragraph().add_run("Fig. S1. " + title).bold = True
doc.add_paragraph(legend)
doc.add_paragraph("Source data and scripts    https://doi.org/10.5281/zenodo.25198163")
doc.core_properties.title = "Additional file 1. " + title
doc.save(WORK / "Additional file 1.docx")
subprocess.run(
    [
        "libreoffice",
        f"-env:UserInstallation={(WORK/'office').as_uri()}",
        "--headless",
        "--convert-to",
        'pdf:writer_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
        "--outdir",
        str(WORK),
        str(WORK / "Additional file 1.docx"),
    ],
    check=True,
)
supplement = WORK / "Additional file 1.pdf"
pdftext = subprocess.check_output(["pdftotext", str(supplement), "-"]).decode("utf-8")
if pdftext.count("\f") != 1 or "zenodo.25198163" not in pdftext:
    raise ValueError("Check supplement pagination")
archive = WORK / "Biological_Research.zip"
inputs = [
    WORK / "Manuscript_BiolRes.docx",
    FIGS / "Fig1/Figure_1.pdf",
    FIGS / "Fig2/Figure_2.pdf",
    supplement,
]
with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as z:
    for path in inputs:
        if not (0 < path.stat().st_size <= 10_000_000):
            raise ValueError(f"Check file size for {path.name}")
        z.write(path, path.name)
with ZipFile(archive) as z:
    if z.testzip() is not None:
        raise ValueError("Invalid article archive")

# Supply a reading copy without changing the journal's separate files.
reading_copy = WORK / "Retina_complete.pdf"
inputs_pdf = [WORK / "Manuscript_BiolRes.pdf", *inputs[1:]]
subprocess.run(["pdfunite", *inputs_pdf, reading_copy], check=True)


def page_count(path):
    return subprocess.check_output(["pdftotext", str(path), "-"]).count(b"\f")


if page_count(reading_copy) != sum(page_count(p) for p in inputs_pdf):
    raise ValueError("Check page count of the complete reading copy")
