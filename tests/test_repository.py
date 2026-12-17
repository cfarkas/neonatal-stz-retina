"""Fast offline checks of the deposited inventory, inputs, and download safeguards."""

from __future__ import annotations
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import repository_tools as rt
import reproduce


class Stream(io.BytesIO):
    def __init__(self, data, status, offset):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {offset}-{offset+len(data)-1}/{offset+len(data)}"}


class ReleaseTests(unittest.TestCase):
    def test_release(self):
        with (rt.BASE / "analysis/scripts/setup/figure_inputs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 108)
        expected = {
            "microscopy_" + Path(r["path"]).stem + ".zip": int(r["bytes"])
            for r in rows
            if r["session_path"]
        }
        self.assertEqual(len(expected), 27)
        self.assertEqual(
            set(rt.FILES),
            set(expected)
            | {"README.txt", "SHA256SUMS", "retina_analysis.zip", "retina_inputs.zip"},
        )
        for key, size in expected.items():
            self.assertEqual(rt.FILES[key]["entries"], 1)
            self.assertEqual(rt.FILES[key]["unpacked_bytes"], size)
        self.assertEqual(sum(x["bytes"] for x in rt.FILES.values()), 22_335_327_354)
        for item in rt.FILES.values():
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")

    def test_inputs(self):
        self.assertEqual(len(reproduce.INPUTS), 22)
        for name, checksum in reproduce.INPUTS.items():
            self.assertEqual(rt.digest(reproduce.TABLES / name), checksum)
        self.assertEqual(len(list(reproduce.TABLES.glob("Fig*/source_data/*.csv"))), 40)
        for fig, n in {"Fig1": 12, "Fig2": 6, "FigS1": 8}.items():
            for ext in ("pdf", "png"):
                self.assertEqual(len(list((reproduce.TABLES / fig / "panels").glob("*." + ext))), n)
                self.assertEqual(len(list((reproduce.TABLES / fig).glob("Figure_*." + ext))), 2)

    def test_archive_path(self):
        for member in ("../file", "Paper/../file", "/Paper/file", "Paper/x\\y", "Elsewhere/file"):
            with self.subTest(member=member), ZipFile(io.BytesIO(), "w") as z:
                z.writestr(member, b"a")
                with self.assertRaises(ValueError):
                    rt.check_members(z, {"entries": 1, "unpacked_bytes": 1})

    def test_current_renderers_on_raw_and_repeat_builds(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            archive = Path(d) / "retina_analysis.zip"
            original = b"archived"
            metadata = {
                "entries": len(rt.RENDERERS) + 1,
                "unpacked_bytes": (len(rt.RENDERERS) + 1) * len(original),
            }
            with ZipFile(archive, "w") as z:
                for name in rt.RENDERERS:
                    z.writestr(name, original)
                z.writestr("Paper/Fig1/01_analyze_model.py", original)
            for _ in range(2):
                rt.unpack(archive, metadata, work)
                for name in rt.RENDERERS:
                    rel = Path(name).relative_to("Paper")
                    self.assertEqual(
                        (work / rel).read_bytes(), (reproduce.ANALYSIS / rel).read_bytes()
                    )
                self.assertEqual((work / "Fig1/01_analyze_model.py").read_bytes(), original)
            script = work / "Fig1/02_make_figure_1.py"
            script.write_bytes(original)
            rt.unpack(archive, metadata, work)
            self.assertEqual(
                script.read_bytes(), (reproduce.ANALYSIS / "Fig1" / script.name).read_bytes()
            )
            previous = b"previous published renderer"
            script.write_bytes(previous)
            with patch.dict(rt.PREVIOUS_RENDERERS, {
                str(script.relative_to(work)): hashlib.sha256(previous).hexdigest()
            }):
                rt.unpack(archive, metadata, work)
            self.assertEqual(script.read_bytes(), (reproduce.ANALYSIS / "Fig1" / script.name).read_bytes())
            script.write_bytes(b"unrelated local work")
            with self.assertRaises(ValueError):
                rt.unpack(archive, metadata, work)
            self.assertEqual(script.read_bytes(), b"unrelated local work")

    def test_download_restarts_or_resumes(self):
        target = b"abcdefghijk"
        metadata = {"bytes": len(target), "sha256": hashlib.sha256(target).hexdigest()}
        for status in (200, 206):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as d:
                dest = Path(d) / "output"
                (Path(d) / "output.partial").write_bytes(target[:3])
                offset = 0 if status == 200 else 3
                with patch.object(
                    rt, "request", return_value=Stream(target[offset:], status, offset)
                ) as mock:
                    rt.download(dest, metadata, "url")
                mock.assert_called_once_with("url", 3)
                self.assertEqual(dest.read_bytes(), target)

    def test_wrong_hash(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "out"
            with patch.object(rt, "request", return_value=Stream(b"x", 200, 0)), self.assertRaises(
                ValueError
            ):
                rt.download(dest, {"bytes": 1, "sha256": "0" * 64}, "url")
            self.assertFalse(dest.exists())

    def test_record_links(self):
        response = {
            "id": rt.RECORD,
            "doi": "10.5281/zenodo." + rt.RECORD,
            "files": [{"key": k, "size": v["bytes"]} for k, v in rt.FILES.items()],
        }
        with patch.object(rt, "request", return_value=io.BytesIO(json.dumps(response).encode())):
            self.assertTrue(rt.file_links()["README.txt"].endswith("/files/README.txt/content"))
        response["files"].pop()
        with patch.object(
            rt, "request", return_value=io.BytesIO(json.dumps(response).encode())
        ), self.assertRaises(ValueError):
            rt.file_links()

    def test_temporary_api_failure(self):
        response = {
            "id": rt.RECORD,
            "doi": "10.5281/zenodo." + rt.RECORD,
            "files": [{"key": k, "size": v["bytes"]} for k, v in rt.FILES.items()],
        }
        with patch.object(
            rt,
            "request",
            side_effect=[
                rt.HTTPError(rt.PUBLIC, 500, "", {}, None),
                io.BytesIO(json.dumps(response).encode()),
            ],
        ), patch.object(rt.time, "sleep"):
            self.assertEqual(set(rt.file_links()), set(rt.FILES))

    def test_unrelated_folder(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "research.txt"
            path.write_text("keep")
            with self.assertRaises(ValueError):
                rt.owned_directory(Path(d))
            self.assertEqual(path.read_text(), "keep")

    def test_other_hosts_rejected(self):
        with self.assertRaises(ValueError):
            rt.request("https://elsewhere.invalid/api/file")


if __name__ == "__main__":
    unittest.main()
