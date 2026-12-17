#!/usr/bin/env python3
"""Recompute retinal figures using the Zenodo data or the included measurements."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile
from repository_tools import BASE, FILES, check_space, digest, owned_directory, prepare_raw

ANALYSIS = BASE / "analysis"
TABLES = BASE / "figures"
FIGS = ("Fig1", "Fig2", "FigS1")
LOCK = ANALYSIS / "scripts/setup/requirements-lock.txt"
INPUTS = json.loads((BASE / "table_inputs.json").read_text())


def run(cmd, log, cwd=BASE, env=None):
    print("Running", " ".join(str(x) for x in cmd), flush=True)
    with log.open("w") as f:
        result = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-25:]), file=sys.stderr)
        raise RuntimeError(f"See {log}")
    return log.read_text(errors="replace")


def requested_python(args):
    if args.python:
        candidate = shutil.which(args.python)
        if not candidate:
            raise ValueError("Interpreter supplied with --python was not found")
        return Path(candidate).absolute()
    return BASE / ".environment/bin/python"


def environment(args, logs):
    python = requested_python(args)
    prefix = python.parent.parent
    if not python.is_file():
        if args.offline:
            raise ValueError("Offline runs require a prepared environment or --python PATH")
        if (sys.version_info[:2] == (3, 10) or shutil.which("python3.10")) and (
            shutil.which("pdftotext") or not shutil.which("conda")
        ):
            py = sys.executable if sys.version_info[:2] == (3, 10) else "python3.10"
            run([py, "-m", "venv", prefix], logs / "create.log")
        elif shutil.which("conda"):
            run(
                [
                    "conda",
                    "create",
                    "--yes",
                    "--prefix",
                    prefix,
                    "-c",
                    "conda-forge",
                    "python=3.10",
                    "pip",
                    "poppler",
                ],
                logs / "create.log",
            )
        else:
            raise ValueError("Install Python 3.10 with venv or Conda. See SETUP.md")
    stamp = prefix / ".retina-lock"
    if not args.python and (not stamp.exists() or stamp.read_text() != digest(LOCK)):
        if args.offline:
            raise ValueError("Prepare the pinned environment before running offline")
        run([python, "-m", "pip", "install", "-r", LOCK], logs / "install.log")
        run([python, "-m", "pip", "check"], logs / "dependencies.log")
        stamp.write_text(digest(LOCK))
    env = os.environ.copy()
    for key in ("PAPER_RAW_ROOT", "ZENODO_TOKEN", "ZENODO_TOKEN_FILE", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(
        PATH=str(python.parent) + os.pathsep + env["PATH"],
        PAPER_PYTHON=str(python),
        PYTHONHASHSEED="0",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if not shutil.which("pdftotext", path=env["PATH"]):
        raise ValueError("Install Poppler (pdftotext). See SETUP.md")
    run(
        [
            python,
            "-c",
            "import numpy,scipy,skimage,pandas,matplotlib,openpyxl,statsmodels.api,readlif.reader,PIL",
        ],
        logs / "imports.log",
        env=env,
    )
    return python, env


def prepare_tables(work):
    owned_directory(work)
    shutil.copytree(ANALYSIS, work, dirs_exist_ok=True)
    for name, expected in INPUTS.items():
        src = TABLES / name
        if digest(src) != expected:
            raise ValueError(f"Changed reference input {src}")
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    reference = work / "reference_results"
    for name in FIGS:
        shutil.copytree(
            TABLES / name / "source_data", reference / name / "source_data", dirs_exist_ok=True
        )
    (reference / "supplementary_tables").mkdir(parents=True, exist_ok=True)
    (work / "supplementary_tables").mkdir(exist_ok=True)
    item = "supplementary_tables/Manuscript_checks.csv"
    shutil.copyfile(TABLES / item, reference / item)


def run_tables(work, python, env, logs):
    for name in FIGS:
        for number in ("01", "02"):
            (script,) = (work / name).glob(number + "_*.py")
            run([python, script], logs / (script.stem + ".log"), work, env)
    for num in ("11", "12", "03"):
        (script,) = (work / "scripts/utilities").glob(num + "_*.py")
        options = ["--figures-only"] if num == "03" else []
        out = run([python, script, *options], logs / (script.stem + ".log"), work, env)
    print(out)


def reports(work):
    counts = {}
    for name in FIGS:
        outputs = [
            *sorted((TABLES / name).glob("Figure_*.*")),
            *sorted((TABLES / name / "panels").glob("*")),
            *sorted((TABLES / name / "legends").glob("*")),
            *sorted((TABLES / name / "source_data").glob("*.csv")),
        ]
        different = []
        for ref in outputs:
            generated = work / ref.relative_to(TABLES)
            if not generated.is_file():
                raise ValueError(f"Missing output {generated}")
            if digest(ref) != digest(generated):
                different.append(ref.relative_to(TABLES).as_posix())
        counts[name] = {
            "expected": len(outputs),
            "byte_identical": len(outputs) - len(different),
            "different_files": different,
        }
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare-only", action="store_true", help="verify and prepare without rendering"
    )
    modes.add_argument(
        "--check-only",
        action="store_true",
        help="check prerequisites without installing or downloading",
    )
    p.add_argument(
        "--from-tables",
        action="store_true",
        help="start at the 16 supplied measurement tables and six projections",
    )
    p.add_argument("--archive-dir", type=Path, default=BASE / "downloads")
    p.add_argument(
        "--offline", action="store_true", help="use installed software and local inputs only"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--python", help="existing scientific interpreter, left unmodified")
    p.add_argument(
        "--with-manuscript",
        action="store_true",
        help="also export the included paper draft with Pandoc and LibreOffice",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    work = BASE / ("TableRun" if args.from_tables else "Paper")
    archives = args.archive_dir.expanduser().resolve()
    if args.check_only:
        if len(INPUTS) != 22 or len(FILES) != 31:
            raise ValueError("Incomplete release manifests")
        for name, h in INPUTS.items():
            if digest(TABLES / name) != h:
                raise ValueError(f"Invalid reference input {name}")
        py = requested_python(args)
        if not args.from_tables:
            remaining = check_space(archives, work)
            print(f"Remaining download {remaining/1e9:.2f} GB")
            if args.offline and remaining:
                raise ValueError("Incomplete offline archive set")
        elif shutil.disk_usage(BASE).free < 1_000_000_000:
            raise ValueError("Insufficient space for the table build")
        if not py.exists() and (
            args.offline
            or not (
                sys.version_info[:2] == (3, 10)
                or shutil.which("python3.10")
                or shutil.which("conda")
            )
        ):
            raise ValueError("Install Python 3.10 or Conda, or set --python. See SETUP.md")
        if not shutil.which(
            "pdftotext", path=str(py.parent) + os.pathsep + os.environ["PATH"]
        ) and (py.exists() or not shutil.which("conda")):
            raise ValueError("Install Poppler (pdftotext). See SETUP.md")
        if args.with_manuscript:
            for tool in ("pandoc", "libreoffice", "pdfunite"):
                if not shutil.which(tool):
                    raise ValueError(f"Missing manuscript dependency {tool}. See SETUP.md")
        print(
            "Local prerequisites and reference inputs checked. Zenodo availability was not tested."
        )
        return
    (BASE / "logs").mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(dir=BASE / "logs", prefix="build-"))
    print(f"Logs in {logs}", flush=True)
    if args.from_tables:
        prepare_tables(work)
    else:
        prepare_raw(archives, work, args.offline)
        # Check all installed scripts, including the three current plot renderers.
        for file in sorted(ANALYSIS.rglob("*")):
            if (
                not file.is_file()
                or "__pycache__" in file.parts
                or file.name.startswith(("05_", "06_"))
            ):
                continue
            if digest(work / file.relative_to(ANALYSIS)) != digest(file):
                raise ValueError(f"Git and Zenodo code differ for {file.name}")
    py, env = environment(args, logs)
    if not args.from_tables:
        launcher = [
            work / "reproduce_all_figures.sh",
            "--figures-only",
            "--verify-images",
            "--workers",
            str(args.workers),
        ]
        if args.prepare_only:
            launcher.append("--check")
        result = run(launcher, logs / "full.log", work, env)
        print(result)
    if args.prepare_only:
        print(f"Verified and prepared {work}")
        return
    if args.from_tables:
        run_tables(work, py, env, logs)
    else:
        for number in ["05", "06"]:
            (script,) = (ANALYSIS / "scripts/utilities").glob(number + "_*.py")
            dest = work / "scripts/utilities" / script.name
            shutil.copy2(script, dest)
            run([py, dest], logs / (script.stem + ".log"), work, env)
        supp = work / "supplementary_tables"
        for n in (2, 3, 4):
            for reference in (TABLES / "supplementary_tables").glob(
                f"Supplementary_Table_{n}_*.csv"
            ):
                if digest(reference) != digest(supp / reference.name):
                    raise ValueError(f"Check supplementary table {reference.name}")
        shutil.copy2(
            work / "scripts/setup/figure_inputs.csv",
            supp / "Supplementary_Table_5_paper_inputs.csv",
        )
        shutil.copy2(
            TABLES / "supplementary_tables/Supplementary_Table_6_source_data_conflicts.csv", supp
        )
    if args.with_manuscript:
        shutil.copytree(
            BASE / "manuscript",
            work / "manuscript",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "*.docx.bak", "Manuscript_BiolRes.*", "*.pdf", "*.zip", "__pycache__"
            ),
        )
        run([work / "manuscript/build.sh"], logs / "manuscript.log", work)
    report = {
        "mode": ("from measurements" if args.from_tables else "from raw data"),
        "figures": reports(work),
    }
    (logs / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"SUCCESS: All three figures reproduced and checked {report['mode']}. Output in {work}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, BadZipFile) as exc:
        sys.exit(f"Stopped. {exc}")
