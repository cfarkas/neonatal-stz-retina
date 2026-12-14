#!/usr/bin/env python3
"""Validate the frozen inputs before any figure stage runs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "scripts/setup"
SNAPSHOT = Path(os.environ.get("PAPER_RAW_ROOT", ROOT / "raw_data")).expanduser().resolve()
REGISTRY = "supplementary_tables/Supplementary_Table_1_consolidated_imaging_registry.csv"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inputs():
    with (SETUP / "figure_inputs.csv").open() as f:
        return list(csv.DictReader(f))


def locate(row):
    name = row["path"]
    if name.startswith("raw_data/"):
        if name == "raw_data/REGISTRO_CMA.csv" and (SNAPSHOT / "CMA").is_dir():
            return SNAPSHOT / "CMA/REGISTRO_CMA.csv"
        return SNAPSHOT / name[len("raw_data/") :]
    if row["session_path"] and (SNAPSHOT / "CMA").is_dir():
        return SNAPSHOT / "CMA" / row["session_path"]
    return ROOT / name


def check_cache():
    paths = sorted((ROOT / "Fig2/provenance").glob("RECEIPT_00_quantify_laminar_*.json"))
    if not paths:
        raise ValueError("No imaging receipt. Run without --skip-imaging first.")
    receipt = json.loads(paths[-1].read_text())
    if receipt["script_sha256"] != sha256(ROOT / "Fig2/00_quantify_laminar.py"):
        raise ValueError("Image quantification code changed. Rebuild without --skip-imaging.")
    for name, digest in receipt["shared_code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Changed shared code {name}. Rebuild without --skip-imaging.")
    for module, version in receipt["packages"].items():
        if __import__(module).__version__ != version:
            raise ValueError(f"Changed package {module}. Rebuild without --skip-imaging.")
    outputs = receipt["outputs"]
    if sum(name.endswith(".npz") for name in outputs) != 25:
        raise ValueError("Expected 25 complete projections in the imaging receipt")
    for name, item in outputs.items():
        if sha256(ROOT / name) != item["sha256"]:
            raise ValueError(f"Modified imaging output {name}. Run without --skip-imaging.")


def preflight(args):
    if not shutil.which("pdftotext"):
        sys.exit("pdftotext is required for PDF validation. Install Poppler.")
    for module in [
        "numpy",
        "scipy",
        "skimage",
        "pandas",
        "matplotlib",
        "openpyxl",
        "statsmodels.api",
        "readlif.reader",
        "PIL",
    ]:
        try:
            __import__(module)
        except ImportError as exc:
            sys.exit(f"{module} failed to import: {exc}. See requirements.txt.")
    if not args.figures_only:
        for key in [
            "Fig2/raw_data/MICROSCOPY_INDEX.csv",
            "audit/2026-11-03/microscopy_checksums.csv",
        ]:
            if not (ROOT / key).is_file():
                sys.exit(
                    f"Full inventory unavailable ({key}). Use --figures-only with the paper dataset."
                )
        with (ROOT / "Fig2/raw_data/MICROSCOPY_INDEX.csv").open() as f:
            for x in csv.DictReader(f):
                path = ROOT / "Fig2/raw_data" / x["path"]
                if not path.is_file() or path.stat().st_size != int(x["bytes"]):
                    sys.exit(
                        f"Missing or truncated archive file {path}. For the paper subset use --figures-only."
                    )
    problems = []
    images = 0
    for r in inputs():
        if r["path"] == REGISTRY and not (args.figures_only or args.skip_imaging):
            continue  # Full workflow rebuilds the registry.
        p = locate(r)
        image = bool(r["session_path"])
        images += int(image)
        if not p.is_file() or p.stat().st_size != int(r["bytes"]):
            problems.append(f"Missing or wrong size: {p}")
        elif (not image or args.verify_images) and sha256(p) != r["sha256"]:
            problems.append(f"SHA-256 mismatch: {p}")
    if images != 27:
        problems.append(f"Expected 27 Leica acquisitions, got {images}")
    if args.skip_imaging:
        try:
            check_cache()
        except (ValueError, KeyError, OSError) as e:
            problems.append(str(e))
    if problems:
        sys.exit("\n".join(problems))
    print(
        f"Checked software and inputs. {images} Leica files ({'SHA-256' if args.verify_images else 'size'})."
    )
