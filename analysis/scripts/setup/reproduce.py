#!/usr/bin/env python3
"""Rebuild Figures 1, 2 and S1. Use --figures-only for the Zenodo download."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from figure_inputs import ROOT, preflight

IMAGING = "Fig2/00_quantify_laminar.py"
VALIDATOR = "scripts/utilities/03_validate_outputs.py"
STAGES = [
    "scripts/shared/registry_sanitize.py",
    "scripts/utilities/02_export_supplementary_tables.py",
    "Fig1/00_prepare_model.py",
    "Fig1/01_analyze_model.py",
    "Fig1/02_make_figure_1.py",
    IMAGING,
    "Fig2/01_analyze_stages.py",
    "Fig2/02_make_figure_2.py",
    "FigS1/00_prepare_lipids.py",
    "FigS1/01_analyze_lipids.py",
    "FigS1/02_make_figure_s1.py",
    "scripts/utilities/05_build_supplementary_tables_2_3.py",
    "scripts/utilities/06_build_experiment_inventory.py",
    "scripts/utilities/11_export_source_data.py",
    "scripts/utilities/12_paper_summary.py",
    "scripts/utilities/04_build_raw_link_manifest.py",
    "scripts/utilities/07_audit_raw_data.py",
    "scripts/utilities/01_build_metadata.py",
    "scripts/utilities/10_validate_data_integrity.py",
    VALIDATOR,
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="use the supplied registry and omit the archive-wide audits",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check requirements, inputs, and scripts without rebuilding",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel animal/panel groups during quantification (default 1)",
    )
    parser.add_argument(
        "--verify-images", action="store_true", help="preflight all 27 image SHA-256 checksums"
    )
    parser.add_argument(
        "--skip-imaging", action="store_true", help="reuse the verified local imaging stage"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    os.chdir(ROOT)
    steps = [
        name
        for name in STAGES
        if (
            not args.figures_only
            or name.startswith("Fig")
            or name == VALIDATOR
            or name.endswith(("11_export_source_data.py", "12_paper_summary.py"))
        )
        and not (args.skip_imaging and name == IMAGING)
    ]
    print("Python", sys.executable, flush=True)
    for name in steps:
        compile(Path(name).read_bytes(), name, "exec")
    preflight(args)
    if args.check:
        print(*steps, sep="\n")
        return
    Path(".run").mkdir(exist_ok=True)
    logdir = Path(tempfile.mkdtemp(prefix="figures-", dir=".run"))
    print("Logs", logdir)
    for i, name in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {name}", flush=True)
        log = logdir / f"{i:02}-{Path(name).stem}.log"
        cmd = [sys.executable, "-u", name]
        if name == IMAGING:
            cmd.extend(["--workers", str(args.workers)])
        if name == VALIDATOR and args.figures_only:
            cmd.append("--figures-only")
        start = time.monotonic()
        with log.open("w") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            print("\n".join(log.read_text().splitlines()[-35:]), file=sys.stderr)
            sys.exit(f"Stopped at {name}. Full log in {log}")
        print(f"  {time.monotonic()-start:.1f} s", flush=True)
    print(log.read_text().strip())
    print(f"All {len(steps)} stages completed.")


if __name__ == "__main__":
    main()
