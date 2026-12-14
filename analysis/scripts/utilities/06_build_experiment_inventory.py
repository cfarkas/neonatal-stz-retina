#!/usr/bin/env python3
"""Inventory candidate imaging designs after explicit animal exclusions.

Counts describe registered animals and paired-eye allocation. They do not
certify usable layer maps, acquisition matching, or adequate statistical power.
Preparation, magnification and antibody panel are kept separate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper_common as pc  # noqa: E402

TABLES = pc.PAPER_ROOT / "supplementary_tables"
REGISTRY = TABLES / "Supplementary_Table_1_consolidated_imaging_registry.csv"
GROUPS = ["Control", "Diabetic", "MDA"]


def wilcoxon_floor(n: int) -> float:
    """Smallest two-sided p an exact Wilcoxon signed-rank test can return."""
    return min(1.0, 2.0 / 2**n) if n >= 1 else float("nan")


def between_group(t: pd.DataFrame) -> pd.DataFrame:
    counts = (
        t.groupby(
            ["preparation", "magnification_class", "antibody_panel", "model_merged"], observed=True
        )
        .animal_uid.nunique()
        .unstack(fill_value=0)
    )
    for group in GROUPS:
        if group not in counts.columns:
            counts[group] = 0
    counts = counts[GROUPS].reset_index()
    counts["design"] = "between-group"
    counts["groups_with_n_ge_3"] = (counts[GROUPS] >= 3).sum(axis=1)
    counts["largest_group"] = counts[GROUPS].max(axis=1)

    floors, notes = [], []
    for _, r in counts.iterrows():
        sizes = sorted([r[g] for g in GROUPS if r[g] > 0], reverse=True)
        if len(sizes) < 2:
            floors.append(np.nan)
            notes.append("only one group present; no contrast exists")
            continue
        floor = pc.min_attainable_mwu_p(sizes[0], sizes[1])
        floors.append(floor)
        if r["groups_with_n_ge_3"] < 2:
            notes.append("fewer than two groups reach n = 3")
        elif floor > 0.05:
            notes.append("two groups reach n = 3 but the exact floor exceeds 0.05")
        elif r["Control"] < 3:
            # A Diabetic-vs-MDA contrast is arithmetically testable, but it
            # compares two disease models to each other with no healthy
            # reference, which answers a different question from the one this
            # study asks. That has to be on the face of the table.
            notes.append("testable, but no Control group: disease model vs " "disease model only")
        else:
            notes.append("testable")
    counts["smallest_attainable_p"] = np.round(floors, 5)
    counts["assessment"] = notes
    counts["n_for_test"] = counts[GROUPS].apply(
        lambda r: "/".join(f"{g} {int(r[g])}" for g in GROUPS), axis=1
    )
    return counts


def within_animal(t: pd.DataFrame) -> pd.DataFrame:
    """Animals imaged in both eyes under two different therapies.

    The agent each eye received comes from DATA_BASE.csv, not from the imaging
    registry. The two disagree on one eye -- the registry records M3's left eye
    as vehicle where the allocation gives it trehalose -- and an inventory of
    what the DESIGN supports has to follow the allocation.
    """
    eye = t.pivot_table(
        index=[
            "animal_uid",
            "model_merged",
            "preparation",
            "magnification_class",
            "antibody_panel",
        ],
        columns="eye_code",
        values="therapy_allocated",
        aggfunc=lambda s: "/".join(sorted(set(s))),
    ).reset_index()
    if not {"OD", "OI"}.issubset(eye.columns):
        return pd.DataFrame()
    paired = eye.dropna(subset=["OD", "OI"])
    paired = paired[paired["OD"] != paired["OI"]]
    if paired.empty:
        return pd.DataFrame()

    out = (
        paired.groupby(["preparation", "magnification_class", "antibody_panel"], observed=True)
        .agg(
            n_pairs=("animal_uid", "nunique"),
            animals=("animal_uid", lambda s: ",".join(sorted(set(s)))),
            models=("model_merged", lambda s: ",".join(sorted(set(s)))),
            right_eye=("OD", lambda s: sorted(set(s))[0]),
            left_eye=("OI", lambda s: sorted(set(s))[0]),
        )
        .reset_index()
    )
    out["design"] = "within-animal (contralateral)"
    out["smallest_attainable_p"] = [round(wilcoxon_floor(int(n)), 5) for n in out["n_pairs"]]
    out["assessment"] = np.where(
        out["n_pairs"] < 3,
        "fewer than three paired animals",
        np.where(
            out["smallest_attainable_p"] > 0.05,
            "three or more pairs but the exact floor exceeds 0.05",
            "testable",
        ),
    )
    out["n_for_test"] = out["n_pairs"].map(lambda n: f"{int(n)} paired animals")
    return out


def main() -> int:
    import metabolic_data as md

    t = pd.read_csv(REGISTRY)
    t = t[(~pc.as_bool(t["is_negative_control"])) & pc.as_bool(t["lif_readable"])]
    # Acquisitions that no registry names but that Figure 2 admits, because the
    # file name resolves the animal and the eye and the animal exists in
    # DATA_BASE.csv. The inventory has to count the experiments the figures
    # actually run, so it reads them from the figure's own analysed registry.
    analysed = pc.figure_dir("Fig2") / "source_data" / "Figure_2_analysed_registry.csv"
    if analysed.exists():
        extra = pd.read_csv(analysed)
        extra = extra[~extra["idname"].isin(t["idname"])]
        if len(extra):
            t = pd.concat(
                [t, extra[[c for c in extra.columns if c in t.columns]]], ignore_index=True
            )
            print(
                f"admitted {len(extra)} unregistered acquisition(s) that "
                f"Figure 2 analyses: {', '.join(extra['idname'])}"
            )
            # Those rows carry no model label, and `pivot_table` silently drops
            # a row whose index value is missing, so an unlabelled acquisition
            # would vanish from the inventory it was just added to.
            for column in ("animal_uid", "model_merged"):
                by_animal = (
                    t.dropna(subset=[column])
                    .drop_duplicates("animal_id")
                    .set_index("animal_id")[column]
                )
                t[column] = t[column].fillna(t["animal_id"].map(by_animal))
            t["model_merged"] = t["model_merged"].fillna("unlabelled")
            t["animal_uid"] = t["animal_uid"].fillna(t["animal_id"])
    allocation, _ = md.load_animal_registry()
    allocation = allocation.rename(columns={"ANIMAL_ID": "animal_id"})
    t = t.merge(allocation[["animal_id", "therapy_od", "therapy_oi"]], on="animal_id", how="left")
    agent = np.where(
        t["eye_code"] == "OD",
        t["therapy_od"],
        np.where(t["eye_code"] == "OI", t["therapy_oi"], None),
    )
    t["therapy_allocated"] = pd.Series(agent, index=t.index).map(
        {"TRE": "treated", "SF": "vehicle_saline", "NO": "untreated"}
    )
    t["therapy_allocated"] = t["therapy_allocated"].fillna(t["therapy"])
    # Inventory the eligible study material, not animals explicitly excluded
    # by the investigator. Counting 3C2 falsely raised the GLUT8 design to six
    # pairs and advertised an exact p < 0.05 that the eligible cohort cannot reach.
    t = t[~t["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)].copy()

    between = between_group(t)
    within = within_animal(t)

    columns = [
        "design",
        "preparation",
        "magnification_class",
        "antibody_panel",
        "n_for_test",
        "smallest_attainable_p",
        "assessment",
    ]
    combined = pd.concat(
        [
            between[columns + GROUPS],
            within[columns + ["animals", "models", "right_eye", "left_eye"]],
        ],
        ignore_index=True,
        sort=False,
    )
    combined = combined.sort_values(
        ["assessment", "smallest_attainable_p"],
        key=lambda s: s.map({"testable": 0}).fillna(1) if s.name == "assessment" else s,
    )

    pc.ensure(TABLES)
    pc.save_table(between, TABLES / "Supplementary_Table_4_between_group_designs.csv")
    pc.save_table(within, TABLES / "Supplementary_Table_4_within_animal_designs.csv")
    pc.save_table(combined, TABLES / "Supplementary_Table_4_experiment_inventory.csv")

    dictionary = pd.DataFrame(
        [
            (
                "design",
                "between-group compares different animals; within-animal compares the two eyes of one animal under two therapies.",
            ),
            (
                "preparation / magnification_class / antibody_panel",
                "The experiment is defined by all three. Comparing across magnifications would let field of view and resolution act as the group variable.",
            ),
            (
                "n_for_test",
                "Animals available, per group for a between-group design, or paired animals for a within-animal one.",
            ),
            (
                "smallest_attainable_p",
                "The smallest two-sided p the exact test can return at these sample sizes: 2/C(n1+n2,n1) for Mann-Whitney, 2/2^n for Wilcoxon signed-rank. Reached only under complete separation.",
            ),
            (
                "assessment",
                "'testable' means at least three animals per side AND a floor at or below 0.05. Anything else names which condition failed.",
            ),
            (
                "Control / Diabetic / MDA",
                "Animals per group, between-group designs only. DM, DM1 and DM2m are merged into Diabetic.",
            ),
            (
                "animals / models / right_eye / left_eye",
                "Within-animal designs only: which animals, which models they belong to, and the therapy ALLOCATED to each side in DATA_BASE.csv, which is the record the imaging registry is checked against.",
            ),
        ],
        columns=["field", "definition"],
    )

    with pd.ExcelWriter(
        TABLES / "Supplementary_Table_4_experiment_inventory.xlsx", engine="openpyxl"
    ) as writer:
        combined.to_excel(writer, sheet_name="Inventory", index=False)
        between.to_excel(writer, sheet_name="Between-group", index=False)
        within.to_excel(writer, sheet_name="Within-animal", index=False)
        dictionary.to_excel(writer, sheet_name="Data dictionary", index=False)
        for name, frame in (
            ("Inventory", combined),
            ("Between-group", between),
            ("Within-animal", within),
            ("Data dictionary", dictionary),
        ):
            sheet = writer.sheets[name]
            for i, column in enumerate(frame.columns, start=1):
                width = min(
                    max(
                        len(str(column)) + 2,
                        int(frame[column].astype(str).str.len().quantile(0.9)) + 2,
                    ),
                    70,
                )
                sheet.column_dimensions[sheet.cell(row=1, column=i).column_letter].width = width
            sheet.freeze_panes = "A2"

    pd.set_option("display.width", 240)
    print("### every candidate experiment, ranked")
    print(combined[columns].to_string(index=False))
    testable = combined[combined["assessment"] == "testable"]
    print(f"\n{len(combined)} candidate experiments; {len(testable)} testable")
    for _, r in testable.iterrows():
        print(
            f"  {r['design']:30s} {r['preparation']}/{r['magnification_class']}/"
            f"{r['antibody_panel']}  {r['n_for_test']}  floor {r['smallest_attainable_p']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
