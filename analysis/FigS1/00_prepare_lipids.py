#!/usr/bin/env python3
"""Build systemic chemistry, fat and insulin source data for Supplementary Figure 1.

The primary cohort is investigator-confirmed C57BL/6 Control versus DM2.
All original assay rows remain in the raw snapshot. Table-scoped ID aliases
and explicit exclusions are recorded without changing raw files. Availability
by sex uses the same eligible animals as the pooled primary comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import metabolic_data as md  # noqa: E402
import paper_common as pc  # noqa: E402

FIG = "FigS1"
OUT = pc.figure_dir(FIG) / "source_data"

ANALYTES = {
    "cholesterol_mgdl": "Total cholesterol (mg/dL)",
    "triglycerides_mgdl": "Triglycerides (mg/dL)",
    "ldl_mgdl": "LDL cholesterol (mg/dL)",
    "hdl_mgdl": "HDL cholesterol (mg/dL)",
    "glycosuria_mgdl": "Glycosuria (mg/dL)",
    "adipose_mass_g": "Visceral fat mass (g)",
    "insulin_ng_per_ml": "Serum insulin (ng/mL)",
}

#: The contrast the figure makes. Everything else is described, not tested.
CONTRAST = ["CONTROL", "DM"]
MIN_CELL = 3


def main() -> int:
    pc.ensure(OUT)
    lipids, qc = md.load_lipids()
    master, _ = md.build_animal_master()
    allocation, _ = md.load_animal_registry()
    tissue, _, tissue_qc = md.load_tissue_assays()
    systemic = tissue[["ANIMAL_ID", "adipose_mass_g", "insulin_ng_per_ml"]]
    systemic = systemic.dropna(subset=["adipose_mass_g", "insulin_ng_per_ml"], how="all")

    df = lipids.rename(
        columns={
            "ANIMAL_ID": "animal_id",
            "BOX": "box",
            "TREATMENT": "treatment",
            "SEX": "sex_code",
        }
    )
    df = df.merge(
        systemic.rename(columns={"ANIMAL_ID": "animal_id"}),
        on="animal_id",
        how="outer",
        validate="one_to_one",
    )
    indexed = master.set_index("ANIMAL_ID")
    for dest, source in (
        ("box", "BOX"),
        ("treatment", "TREATMENT"),
        ("sex_code", "SEX"),
        ("GENOTYPE", "GENOTYPE"),
    ):
        df[dest] = df[dest].fillna(df["animal_id"].map(indexed[source]))
    df["group"] = df["treatment"].map(pc.INDUCTION)
    df["sex"] = df["sex_code"].map(pc.SEX)
    df["group_sex"] = df["group"] + " " + df["sex"]
    df = df.merge(
        master[
            ["ANIMAL_ID", "glycaemia_peak_mgdl", "confirmed_hyperglycaemic", "failed_induction"]
        ].rename(columns={"ANIMAL_ID": "animal_id"}),
        on="animal_id",
        how="left",
    )
    df = df.merge(
        allocation[["ANIMAL_ID", "stage", "stage_label", "STRAIN"]].rename(
            columns={"ANIMAL_ID": "animal_id", "STRAIN": "strain"}
        ),
        on="animal_id",
        how="left",
    )
    df["strain"] = df["strain"].fillna(df["GENOTYPE"] if "GENOTYPE" in df else "")
    df["stage"] = df["stage"].fillna("UNALLOCATED")
    df["stage_label"] = df["stage_label"].fillna("Not in DATA_BASE.csv")
    df["in_contrast"] = df["stage"].isin(CONTRAST) & (df["strain"] == "C57BL6")
    df["set_aside_reason"] = ""
    df.loc[df["stage"].isin(pc.STAGE_EXCLUDED), "set_aside_reason"] = (
        "mixed type 2 model on a high-fat diet, not the same experiment"
    )
    df.loc[df["stage"] == "DM1", "set_aside_reason"] = "one animal per analyte: cannot form a group"
    df.loc[df["strain"] != "C57BL6", "set_aside_reason"] = (
        "historical control of a different strain"
    )
    df.loc[df["stage"] == "UNALLOCATED", "set_aside_reason"] = (
        "not in DATA_BASE.csv; no stage can be assigned"
    )
    # Apply the explicit investigator exclusions; glucose is diagnostic only.
    off = df["animal_id"].isin(pc.off_model_animals()["animal_id"]) & ~df["stage"].isin(
        pc.STAGE_EXCLUDED
    )
    df.loc[off, "in_contrast"] = False
    df.loc[off, "set_aside_reason"] = df.loc[off, "animal_id"].map(pc.ANIMAL_EXCLUSIONS)

    keep = [
        "animal_id",
        "box",
        "box_original",
        "group",
        "sex",
        "group_sex",
        "stage",
        "stage_label",
        "strain",
        "in_contrast",
        "set_aside_reason",
        "glycaemia_peak_mgdl",
        "confirmed_hyperglycaemic",
        "failed_induction",
    ] + list(ANALYTES)
    df = df[[c for c in keep if c in df.columns]]

    eligible = df[df["in_contrast"]].copy()
    eligible["stage_sex"] = eligible["stage"].map(pc.STAGE_TICKS) + " " + eligible["sex"]
    rows = []
    for analyte, label in ANALYTES.items():
        for grouping, column, levels in (
            (f"stage, Control vs {pc.STAGE_TICKS['DM']}", "stage", CONTRAST),
            ("stage x sex", "stage_sex", sorted(eligible["stage_sex"].dropna().unique())),
        ):
            sub = eligible
            per_cell = sub.groupby(column)[analyte].count()
            per_cell = per_cell.reindex(levels).fillna(0).astype(int)
            rows.append(
                {
                    "analyte": analyte,
                    "analyte_label": label,
                    "grouping": grouping,
                    "n_total": int(sub[analyte].notna().sum()),
                    "cells": ";".join(f"{k} {v}" for k, v in per_cell.items()),
                    "smallest_cell": int(per_cell.min()) if len(per_cell) else 0,
                    "interpretable": bool(len(per_cell) and per_cell.min() >= MIN_CELL),
                }
            )
    availability = pd.DataFrame(rows)

    written = [
        pc.save_table(df, OUT / "Figure_S1_animal_values.csv"),
        pc.save_table(availability, OUT / "Figure_S1_availability.csv"),
    ]
    pc.write_receipt(
        FIG,
        __file__,
        inputs={
            name: str(pc.RAW_TABLES / name)
            for name in ("LIPID_PROFILE.csv", "ADIPOSE_TISSUE.csv", "INSULIN1.csv", "DATA_BASE.csv")
        },
        outputs=written,
        notes={
            "lipid_qc": qc,
            "tissue_qc": tissue_qc,
            "moved_panels": "former S2A/B are now S1G/H",
        },
    )
    pd.set_option("display.width", 200)
    print(availability.to_string(index=False))
    print("\nanimals set aside from the contrast:")
    aside = df[~df["in_contrast"]]
    print(
        aside[["animal_id", "stage", "strain", "set_aside_reason"]].to_string(index=False)
        if len(aside)
        else "  none"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
