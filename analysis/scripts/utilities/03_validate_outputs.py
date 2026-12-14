#!/usr/bin/env python3
"""Validate current masters, panels, legends, source workbooks and study results.

The portable dataset also includes reference tables. Compare all regenerated
CSVs with these references when available. Full archive runs additionally
require inventory and conflict reports.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper_common as pc  # noqa: E402

FIGURES = ["Fig1", "Fig2", "FigS1"]

#: Spanish words that cannot appear in English prose. Words spelled the same in
#: both languages are deliberately excluded -- "no", "media", "la" and "area"
#: all occur in correct English captions here, and including them produced
#: nothing but false alarms. Unaccented "si" is excluded for a different
#: reason: a rotated tick label is written to the PDF glyph by glyph, so the
#: extracted text layer reflows into fragments, and "density" reliably
#: produced the fragment "si". Only the accented "si" is matched; Spanish
#: prose carrying it carries a dozen other words on this list too.
SPANISH = re.compile(
    r"\b(?:los|las|unos|unas|del|para|por|sin|sobre|entre|cada|todos|todas|"
    r"este|esta|estos|estas|porque|donde|cuando|hembra|hembras|macho|machos|"
    r"rat[oó]n|ratones|jaula|jaulas|animales|semana|semanas|d[ií]as?|peso|"
    r"ganancia|glicemia|ingesta|alimento|agua|mediana|tejido|vasos?|umbral|"
    r"muestra|an[aá]lisis|tama[nñ]o|ojos?|sí|ni[nñ]|nivel|prueba|"
    r"valores|jaula|grasa|inducci[oó]n|conjunto)\b",
    re.IGNORECASE,
)

#: Acquisition identifiers that are Spanish words but are data, not prose.
IDENTIFIERS = re.compile(
    r"\b(?:HEMBRA\d*(?:_O[DI])?|MACHO(?:_MDA)?(?:_TTO)?|CTR_HEM(?:_O[DI])?|"
    r"CTR_M(?:_O[DI])?|MDA_[ABC](?:_O[DI])?(?:_\d+X)?|NEGATIVO)\b",
    re.IGNORECASE,
)


def pdf_text(path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", str(path), "-"], capture_output=True, text=True, timeout=120
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def check_paper_results():
    """Guard against unintended shifts of cohort, analysis unit or endpoint."""
    errors = []

    def read(fig, name):
        return pd.read_csv(pc.figure_dir("Fig" + fig) / "source_data" / f"Figure_{fig}_{name}.csv")

    cohort = read("1", "cohort")
    selected = cohort[pc.as_bool(cohort.in_figure_1)]
    if selected.groupby("stage").size().to_dict() != {"CONTROL": 16, "DM": 16, "DM1": 4}:
        errors.append("Wrong Figure 1 cohort")
    arm = cohort[cohort.animal_id.isin(set(selected.animal_id) | pc.INDUCTION_FAILURES)]
    crossing = arm.glycaemia_peak_mgdl.gt(250).groupby(arm.group).agg(["sum", "size"])
    if crossing.to_dict("index") != {
        "Control": {"sum": 2, "size": 16},
        "STZ": {"sum": 20, "size": 22},
    }:
        errors.append("Glucose threshold counts changed")
    cages = read("1", "intake_cages")
    if set(cages.loc[pc.as_bool(cages.in_contrast), "cage_id"]) != set(
        "1A 2B 3A 3C 5A 5B 1B 2A 3B 4B 6A".split()
    ):
        errors.append("Unexpected intake cages")
    exact = read("2", "stage_thickness")
    main = exact[(exact.endpoint == "retinal_thickness_um") & (exact.contrast == "omnibus")].iloc[0]
    if (
        main.n_partitions != 90
        or abs(main.p - 84 / 90) > 1e-6
        or abs(main.min_attainable_p - 6 / 90) > 1e-6
    ):
        errors.append("Incorrect exact GCL–ONL thickness test")
    prof = read("2", "stage_profiles")
    if not prof.groupby(["animal_id", "marker"]).share.sum().sub(1).abs().lt(1e-5).all():
        errors.append("Profiles must sum to one per mouse and marker")
    mice = set("2A1 2A2 3C2 4A1 4A3 5B2".split())
    for m, want in {
        "gfap": mice,
        "atpase": mice,
        "glut1": mice - {"4A3"},
        "glut8": mice - {"5B2"},
    }.items():
        if set(prof.loc[prof.marker == m, "animal_id"]) != want:
            errors.append(f"Unexpected {m} profile contributors")
    sections = read("2", "laminar_sections")
    if len(sections) != 27 or sections.idname.nunique() != 27:
        errors.append("Expected 27 distinct processed acquisitions")
    assays = read("S1", "statistics")
    tests = assays[assays.cohort.str.startswith("primary:")]
    if len(tests) != 7 or set(tests.loc[tests.p_holm < 0.05, "analyte"]) != {
        "glycosuria_mgdl",
        "triglycerides_mgdl",
    }:
        errors.append("Check the systemic assay cohort and Holm family")
    for fig, book in [("1", "Figure_1"), ("2", "Figure_2"), ("S1", "Supplementary_Figure_1")]:
        p = pc.PAPER_ROOT / "supplementary_tables" / f"Source_Data_{book}.xlsx"
        if not p.exists():
            errors.append(f"Missing source workbook {p}")
            continue
        index = pd.read_excel(p, sheet_name="index")
        expected = {
            str(f.relative_to(pc.PAPER_ROOT)): pc.sha256_file(f)
            for f in (pc.figure_dir("Fig" + fig) / "source_data").glob("*.csv")
        }
        if dict(zip(index.source_csv, index.sha256)) != expected:
            errors.append(f"Source workbook index out of date for {book}")
    return errors


def compare_references():
    reference = pc.PAPER_ROOT / "reference_results"
    if not reference.is_dir():
        return []
    files = {p.relative_to(reference) for p in reference.glob("Fig*/source_data/*.csv")}
    if len(files) != 40:
        return ["Expected 40 reference CSVs"]
    files.add(Path("supplementary_tables/Manuscript_checks.csv"))
    failures = []
    for name in sorted(files):
        try:
            pd.testing.assert_frame_equal(
                pd.read_csv(pc.PAPER_ROOT / name),
                pd.read_csv(reference / name),
                check_exact=False,
                rtol=1e-7,
                atol=1e-10,
            )
        except (OSError, AssertionError) as exc:
            failures.append(f"{name} differs from reference: {str(exc)[:250]}")
    if not failures:
        print(f"Matched {len(files)} regenerated tables to the reference data")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    failures, warnings, checked = [], [], 0

    for figure in FIGURES:
        base = pc.figure_dir(figure)
        stem = f"Figure_{figure.replace('Fig', '')}"
        if not base.is_dir():
            failures.append(f"{figure}: directory missing")
            continue

        # A companion figure in the same folder is held to the same checks. It
        # was missed before: the language scan read Figure_2_panel_*, which
        # Figure_2_supplement_panel_* does not match.
        stems = [stem] + sorted(
            {p.stem for p in base.glob(f"{stem}_*.pdf") if not p.stem.endswith("_spanish")}
        )
        english = []
        for name in stems:
            required = [
                base / f"{name}.pdf",
                base / f"{name}.png",
                base / f"{name}_spanish.pdf",
                base / f"{name}_spanish.png",
                base / "legends" / f"{name}_LEGEND.txt",
                base / "legends" / f"{name}_LEGEND_spanish.txt",
            ]
            for path in required:
                if not path.is_file() or not path.stat().st_size:
                    failures.append(f"{figure}: missing {path.name}")

            panels = sorted((base / "panels").glob(f"{name}_panel_*.pdf"))
            if not panels:
                failures.append(f"{figure}: no isolated panels for {name}")
            english += [base / f"{name}.pdf"] + panels
        spanish_panels = [p for p in (base / "panels").glob("*") if "_spanish" in p.name]
        if spanish_panels:
            failures.append(
                f"{figure}: {len(spanish_panels)} Spanish panel files; "
                "panels are English-only by instruction"
            )

        # A panel file left behind by an earlier layout is worse than a missing
        # one: it looks current and is silently stale. The receipt records what
        # the last render actually wrote, so anything not in it is orphaned.
        # Sort by modification time, not by name. After the figures were
        # renumbered, a Fig4-era receipt sorted after its Fig1-era replacement
        # and the check compared the current panels against a stale manifest.
        # Masters and legends are held to it too: a companion figure renamed
        # or split leaves its old masters and legends beside the new ones, and
        # the packager would ship them as current.
        receipts = sorted(
            (base / "provenance").glob("RECEIPT_02*.json"), key=lambda q: q.stat().st_mtime
        )
        # A companion figure rendered by its own stage records its outputs in
        # that stage's receipt (none since 2026-11-06; kept for the check).
        companions = sorted(
            (base / "provenance").glob("RECEIPT_04_make*.json"), key=lambda q: q.stat().st_mtime
        )
        if receipts:
            import json

            written = set(json.loads(receipts[-1].read_text())["outputs"])
            if companions:
                written |= set(json.loads(companions[-1].read_text())["outputs"])
            rendered = (
                sorted((base / "panels").glob("*"))
                + sorted(p for p in base.glob("Figure_*") if p.suffix in (".pdf", ".png"))
                + sorted((base / "legends").glob("*"))
            )
            orphans = [p.name for p in rendered if str(p.relative_to(pc.PAPER_ROOT)) not in written]
            if orphans:
                failures.append(
                    f"{figure}: {len(orphans)} stale file(s) from an "
                    f"earlier layout: {', '.join(orphans[:6])}"
                )

            for name, item in json.loads(receipts[-1].read_text())["outputs"].items():
                file = pc.PAPER_ROOT / name
                if not file.is_file() or pc.sha256_file(file) != item["sha256"]:
                    failures.append(f"Missing or changed render: {name}")
        if not receipts:
            failures.append(f"{figure}: no provenance receipt")
        if not any((base / "source_data").glob("*.csv")):
            warnings.append(
                f"{figure}: no source_data CSV "
                "(expected only for figures that reuse another's data)"
            )

        # --- language ------------------------------------------------------
        for path in english:
            text = pdf_text(path)
            if not text.strip():
                failures.append(f"{figure}: could not extract text from {path.name}")
                continue
            checked += 1
            cleaned = IDENTIFIERS.sub(" ", text)
            hits = sorted({m.group(0).lower() for m in SPANISH.finditer(cleaned)})
            if hits:
                failures.append(
                    f"{figure}: Spanish in English {path.name}: " f"{', '.join(hits[:8])}"
                )

        # --- statistics ----------------------------------------------------
        for path in (base / "source_data").glob("*statistic*.csv"):
            frame = pd.read_csv(path)
            if "p" not in frame.columns:
                continue
            adjusted = [c for c in frame.columns if c.startswith("p_holm") or c.startswith("p_bh")]
            if not adjusted:
                failures.append(
                    f"{figure}: {path.name} reports p with no " "multiplicity-adjusted column"
                )

    # Fig2 gained B, retinal thickness by stage, on 2026-12-11; the profiles
    # that were B-E are now C-F.
    for figure, letters in (
        ("Fig1", set("ABCDEFGHIJKL")),
        ("Fig2", set("ABCDEF")),
        ("FigS1", set("ABCDEFGH")),
    ):
        stem = f"Figure_{figure.replace('Fig','')}"
        for extension in ["pdf", "png"]:
            actual = {
                p.stem.split("_panel_")[1]
                for p in (pc.figure_dir(figure) / "panels").glob(f"{stem}_panel_*.{extension}")
                if p.stat().st_size
            }
            if actual != letters:
                failures.append(
                    f"{figure}: expected {extension} panels {sorted(letters)}, found {sorted(actual)}"
                )
    failures.extend(check_paper_results())
    failures.extend(compare_references())

    tables = pc.PAPER_ROOT / "supplementary_tables"
    if not (tables / "Manuscript_checks.csv").is_file():
        failures.append("Missing manuscript summary")
    for name in (
        "Supplementary_Table_1_consolidated_imaging_registry.csv",
        "Supplementary_Table_1_consolidated_imaging_registry.xlsx",
        "Supplementary_Table_1_sanitisation_log.csv",
        "Supplementary_Table_2_cohort_design_and_power.xlsx",
        "Supplementary_Table_2_statistical_power.csv",
        "Supplementary_Table_3_intake_record.xlsx",
        "Supplementary_Table_3_summary.csv",
        "Supplementary_Table_4_experiment_inventory.csv",
        "Supplementary_Table_4_experiment_inventory.xlsx",
        "Supplementary_Table_5_raw_data_inventory.csv",
        "Supplementary_Table_6_source_data_conflicts.csv",
        "Source_Data_Figure_1.xlsx",
        "Source_Data_Figure_2.xlsx",
        "Source_Data_Supplementary_Figure_1.xlsx",
    ):
        if args.figures_only and not name.startswith("Source_Data_"):
            continue
        if not (tables / name).exists():
            failures.append(f"supplementary_tables: missing {name}")
    if not args.figures_only and not (pc.PAPER_ROOT / "metadata.csv").exists():
        failures.append("metadata.csv missing")
    if not args.figures_only and not (pc.PAPER_ROOT / "RAW_DATA_AUDIT.txt").exists():
        failures.append("RAW_DATA_AUDIT.txt missing: run 07_audit_raw_data.py")

    # Any BLOCKING finding in the audit must have been resolved by a rule the
    # analysis applies, which is what the `resolution` column records. An empty
    # resolution on a blocking row means the conflict reached the figures.
    conflicts = tables / "Supplementary_Table_6_source_data_conflicts.csv"
    if not args.figures_only and conflicts.exists():
        frame = pd.read_csv(conflicts)
        unresolved = frame[
            (frame.get("severity") == "blocking")
            & frame.get("resolution", pd.Series(dtype=str)).isna()
        ]
        if len(unresolved):
            failures.append(
                f"audit: {len(unresolved)} blocking conflict(s) with " "no resolution rule"
            )

    print(f"figures checked      {len(FIGURES)}")
    print(f"PDFs language-scanned {checked}")
    for warning in warnings:
        print(f"  note    {warning}")
    if failures:
        print(f"\nFAILED ({len(failures)})")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
