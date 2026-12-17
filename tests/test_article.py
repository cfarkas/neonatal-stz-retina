"""Offline checks for journal formatting, citations and the public data link."""

from pathlib import Path
import re
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ARTICLE = Path(__file__).resolve().parents[1] / "manuscript"
SOURCE = (ARTICLE / "manuscript_biolres.md").read_text(encoding="utf-8")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOI = "https://doi.org/10.5281/zenodo.25198163"


class ResearchArticle(unittest.TestCase):
    def test_abstract(self):
        abstract = SOURCE.split("## Abstract\n")[1].split("**Keywords**")[0]
        self.assertLessEqual(len(abstract.split()), 350)
        self.assertEqual(
            re.findall(r"\*\*(\w+)\*\*", abstract), ["Background", "Results", "Conclusions"]
        )
        self.assertNotIn("[", abstract)
        keywords = SOURCE.split("**Keywords**")[1].split("## Background")[0].split(",")
        self.assertIn(len(keywords), range(3, 11))

    def test_citations(self):
        text, rest = SOURCE.split("## References\n")
        refs = rest.split("## Tables\n")[0]
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", refs, re.M)]
        first = list(
            dict.fromkeys(
                int(n) for cite in re.findall(r"\[([0-9, ]+)\]", text) for n in cite.split(",")
            )
        )
        self.assertEqual(first, numbers)
        self.assertEqual(first, list(range(1, len(numbers) + 1)))
        self.assertIn(DOI, text)
        self.assertIn(DOI, refs)

    def test_legends(self):
        legends = re.findall(r"^\*\*Fig\. (?:S?1|2)\. (.+?)\*\*\\\n(.+)$", SOURCE, re.M)
        self.assertEqual(len(legends), 3)
        for title, caption in legends:
            self.assertLessEqual(len(title.split()), 15)
            self.assertLessEqual(len(caption.split()), 300)

    def test_word(self):
        with ZipFile(ARTICLE / "Manuscript_BiolRes.docx") as z:
            doc = ET.fromstring(z.read("word/document.xml"))
            self.assertIn(DOI, z.read("word/_rels/document.xml.rels").decode())
            self.assertIn(b"PAGE", z.read("word/footer1.xml"))
        self.assertIsNotNone(doc.find(".//" + W + "lnNumType"))
        self.assertEqual(len(doc.findall(".//" + W + "tbl")), 3)
        self.assertEqual(doc.findall(".//" + W + "shd"), [])
        self.assertFalse(any(x.get(W + "type") == "page" for x in doc.iter(W + "br")))
        self.assertFalse(
            any(
                x.get(W + "val", "true") not in ("false", "0")
                for x in doc.iter(W + "pageBreakBefore")
            )
        )
        spacing = [x.get(W + "line") for x in doc.iter(W + "spacing") if x.get(W + "line")]
        self.assertGreater(len(spacing), 100)
        self.assertEqual(set(spacing), {"480"})
