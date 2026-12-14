#!/usr/bin/env python3
"""Test seven systemic endpoints in C57BL/6 Control versus DM2 animals.

Holm correction is primary; BH is a secondary summary of the same family.
Sensitivity analyses restrict to the glucose-criterion subset or add only
identified historical BALB/c controls. Sex-specific results with fewer than
three animals per group are descriptive. Explicit animal exclusions persist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402

FIG = "FigS1"
SRC = pc.figure_dir(FIG) / "source_data"
ANALYTES = [
    "cholesterol_mgdl",
    "triglycerides_mgdl",
    "ldl_mgdl",
    "hdl_mgdl",
    "glycosuria_mgdl",
    "adipose_mass_g",
    "insulin_ng_per_ml",
]
CONTRAST = ["CONTROL", "DM"]
#: The cohort label the renderer selects on, in the paper's own stage names.
PRIMARY = f"primary: C57BL/6, Control vs {pc.STAGE_TICKS['DM']}"
MIN_CELL = 3


def contrast_rows(
    data: pd.DataFrame, cohort: str, column: str = "stage", levels=CONTRAST
) -> list[dict]:
    rows = []
    for analyte in ANALYTES:
        a = data.loc[data[column] == levels[0], analyte]
        b = data.loc[data[column] == levels[1], analyte]
        r = pc.mwu(a, b)
        r.update(
            {
                "analyte": analyte,
                "cohort": cohort,
                "grouping": column,
                "group1": levels[0],
                "group2": levels[1],
                "test": "Mann-Whitney U (two-sided)",
            }
        )
        rows.append(r)
    return rows


def main() -> int:
    df = pd.read_csv(SRC / "Figure_S1_animal_values.csv")
    availability = pd.read_csv(SRC / "Figure_S1_availability.csv")
    primary = df[pc.as_bool(df["in_contrast"])]

    descriptives = []
    for analyte in ANALYTES:
        d = pc.describe_groups(df.dropna(subset=[analyte]), analyte, "stage")
        d.insert(0, "analyte", analyte)
        d.insert(1, "grouping", "stage")
        descriptives.append(d)
        d = pc.describe_groups(df.dropna(subset=[analyte]), analyte, "group_sex")
        d.insert(0, "analyte", analyte)
        d.insert(1, "grouping", "stage x sex")
        descriptives.append(d)

    rows = contrast_rows(primary, PRIMARY)

    allocated = primary[pc.meets_stage_criterion(primary["stage"], primary["glycaemia_peak_mgdl"])]
    rows += contrast_rows(
        allocated, "sensitivity: glucose-criterion subset of the confirmed cohort"
    )

    # Change ONE inclusion decision: retain the primary C57BL/6 cohort and
    # add only identified BALB/c historical controls. The old code also put
    # off-criterion C57BL/6 mice back and treated any unallocated mouse as a
    # control, confounding two separate sensitivity analyses.
    historical = df[(df["strain"] == "BALBC") & (df["group"] == "Control")].copy()
    historical["stage"] = "CONTROL"
    if not historical.empty:
        with_balb = pd.concat([primary, historical], ignore_index=True)
        rows += contrast_rows(with_balb, "sensitivity: BALB/c historical controls added")

    sex_rows = []
    eligible = df[~df["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)]
    for stratum, sub in (
        ("Females", eligible[eligible["sex"] == "Female"]),
        ("Males", eligible[eligible["sex"] == "Male"]),
    ):
        for r in contrast_rows(sub[sub["stage"].isin(CONTRAST)], f"abandoned: {stratum}"):
            r["stratum"] = stratum
            sex_rows.append(r)

    stats = pd.DataFrame(rows + sex_rows)
    stats["smaller_group"] = stats[["n1", "n2"]].min(axis=1)
    stats["interpretable"] = stats["smaller_group"] >= MIN_CELL
    stats.loc[~stats["interpretable"], "p"] = np.nan
    stats.loc[~stats["interpretable"], "method"] = "not run: fewer than three animals in a group"
    # A contrast whose smaller group holds fewer than three animals is not
    # tested, so it does not enter the families the tested ones are adjusted in.
    is_primary = stats["cohort"] == PRIMARY
    tested = is_primary & stats["interpretable"]
    stats["p_holm"] = np.nan
    stats.loc[tested, "p_holm"] = pc.holm(stats.loc[tested, "p"].to_numpy())
    stats["p_bh_across_analytes"] = np.nan
    stats.loc[tested, "p_bh_across_analytes"] = pc.benjamini_hochberg(
        stats.loc[tested, "p"].to_numpy()
    )
    stats["multiplicity_family"] = np.select(
        [tested, is_primary],
        [
            f"Control vs {pc.STAGE_TICKS['DM']} across the tested analytes",
            "not tested: the smaller group holds fewer than three animals",
        ],
        "sensitivity or abandoned grouping, not in the Holm family",
    )
    stats = pc.with_p_columns(stats, adjusted="p_holm")

    set_aside = df.loc[
        ~pc.as_bool(df["in_contrast"]),
        ["animal_id", "stage", "strain", "set_aside_reason"] + ANALYTES,
    ].reset_index(drop=True)

    written = [
        pc.save_table(
            pd.concat(descriptives, ignore_index=True), SRC / "Figure_S1_descriptives.csv"
        ),
        pc.save_table(stats, SRC / "Figure_S1_statistics.csv"),
        pc.save_table(set_aside, SRC / "Figure_S1_set_aside.csv"),
    ]
    pc.write_receipt(FIG, __file__, inputs={"source_data": str(SRC)}, outputs=written)
    pd.set_option("display.width", 220)
    print(f"### {PRIMARY}")
    print(
        stats[is_primary][
            [
                "analyte",
                "n1",
                "n2",
                "median1",
                "median2",
                "raw_p",
                "adjusted_p",
                "p_bh_across_analytes",
                "cliffs_delta",
                "interpretable",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n### sensitivities")
    print(
        stats[~is_primary & ~stats["cohort"].str.startswith("abandoned")][
            ["cohort", "analyte", "n1", "n2", "median1", "median2", "p"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n### why the sex split was abandoned (smallest cell per analyte)")
    print(
        availability[availability["grouping"] == "stage x sex"][
            ["analyte", "cells", "smallest_cell", "interpretable"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
