#!/usr/bin/env python3
"""Export current cohort availability, exact-test limits and cage-record completeness.

Table 2 reads realised contrasts from the figure statistics. T-test detectable
effects are labelled as design references, never observed power or proof of
adequate power. Table 3 describes the original cage intake record.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import metabolic_data as md  # noqa: E402
import paper_common as pc  # noqa: E402

TABLES = pc.PAPER_ROOT / "supplementary_tables"
REGISTRY = TABLES / "Supplementary_Table_1_consolidated_imaging_registry.csv"
BASELINE_LAST_DAY = 14

ENDPOINTS = {
    "body_weight_gain_g": "weight_gain_g",
    "growth_rate_g_per_day": "growth_rate_g_per_day",
    "peak_fasting_glucose_mgdl": "glycaemia_peak_mgdl",
    "ipgtt_auc_0_60": "final_auc_0_60",
    "ipgtt_auc_0_120": "final_auc_0_120",
    "cholesterol_mgdl": "cholesterol_mgdl",
    "triglycerides_mgdl": "triglycerides_mgdl",
    "ldl_mgdl": "ldl_mgdl",
    "hdl_mgdl": "hdl_mgdl",
    "glycosuria_mgdl": "glycosuria_mgdl",
}


def table_two() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Describe the contrasts actually exported by the current analyses.

    The t-test effect-size calculation is a design reference, not observed
    power or a power calculation for the paper's rank tests.
    """
    sources = [
        ("Fig1", "Fig1/source_data/Figure_1_stage_statistics.csv"),
        ("FigS1", "FigS1/source_data/Figure_S1_statistics.csv"),
        ("Fig2", "Fig2/source_data/Figure_2_stage_statistics.csv"),
    ]
    contrasts = []
    for figure, name in sources:
        data = pd.read_csv(pc.PAPER_ROOT / name)
        if figure == "Fig1":
            data = data[data.cohort == pc.PRIMARY_COHORT]
        elif figure == "FigS1":
            data = data[data.cohort.str.startswith("primary")]
        elif figure == "Fig2" and "cohort" in data:
            data = data[data.cohort == "every mapped section"]
        for r in data.to_dict("records"):
            paired = "n_pairs" in r
            n1 = int(
                r.get("n_pairs", r.get("n1", r.get("n_control", r.get("n_control_animals", 0))))
            )
            n2 = (
                n1
                if paired
                else int(r.get("n2", r.get("n_diabetic", r.get("n_diabetic_animals", 0))))
            )
            floor = r.get("min_attainable_p", np.nan)
            if not paired and pd.isna(floor):
                floor = pc.min_attainable_mwu_p(n1, n2)
            contrasts.append(
                dict(
                    figure=figure,
                    source_table=name,
                    endpoint=r.get(
                        "endpoint", r.get("analyte", r.get("assay", r.get("marker", "")))
                    ),
                    cohort=r.get("cohort", r.get("feature_set", "primary")),
                    panel=r.get("panel", ""),
                    layer=r.get("layer", ""),
                    arm=r.get("arm", ""),
                    group_1=r.get("group1", "CONTROL"),
                    group_2=r.get("group2", "diabetic (DM1 + DM2)" if figure == "Fig2" else "DM"),
                    unit="animal pair" if paired else "animal",
                    n_1=n1,
                    n_2=n2,
                    n_independent_animals=n1 if paired else n1 + n2,
                    test_reported=pd.notna(r.get("p")),
                    raw_p=r.get("p", np.nan),
                    smallest_attainable_exact_p=floor,
                    detectable_cohens_d_at_80pct_power=(
                        np.nan
                        if paired or min(n1, n2) < 3
                        else round(pc.detectable_effect_size(n1, n2), 3)
                    ),
                    power_model=(
                        "not calculated for paired tests"
                        if paired
                        else "reference only: independent two-sided t-test, alpha .05, 80% power"
                    ),
                )
            )
    power = pd.DataFrame(contrasts)
    power["can_ever_reach_p_0.05"] = power.smallest_attainable_exact_p < 0.05
    power["verdict"] = np.where(
        ~power.test_reported,
        "descriptive; no test reported",
        np.where(
            power.smallest_attainable_exact_p >= 0.05,
            "exact test cannot reach nominal p < .05 at this sample size",
            "nominal p < .05 is attainable; this does not establish adequate power",
        ),
    )

    availability = []
    for figure, name, flag, fields in [
        ("Fig1", "Fig1/source_data/Figure_1_animal_values.csv", None, list(ENDPOINTS.values())[:5]),
        (
            "FigS1",
            "FigS1/source_data/Figure_S1_animal_values.csv",
            "in_contrast",
            [
                "cholesterol_mgdl",
                "triglycerides_mgdl",
                "ldl_mgdl",
                "hdl_mgdl",
                "glycosuria_mgdl",
                "adipose_mass_g",
                "insulin_ng_per_ml",
            ],
        ),
    ]:
        data = pd.read_csv(pc.PAPER_ROOT / name)
        if figure == "Fig1":
            cohort = pd.read_csv(pc.PAPER_ROOT / "Fig1/source_data/Figure_1_cohort.csv")
            data = data[
                data.animal_id.isin(cohort.loc[pc.as_bool(cohort.in_figure_1), "animal_id"])
            ]
        elif flag:
            data = data[pc.as_bool(data[flag])]
        else:
            data = data[(data.cohort == "C57BL/6 diabetes") & data.stage.isin(["CONTROL", "DM"])]
        for stage, chunk in data.groupby("stage"):
            for field in fields:
                availability.append(
                    dict(
                        figure=figure,
                        endpoint=field,
                        design_cell=stage,
                        animals_in_cell=len(chunk),
                        animals_with_endpoint=int(chunk[field].notna().sum()),
                        testable_cell=chunk[field].notna().sum() >= 3,
                    )
                )
    availability = pd.DataFrame(availability)
    availability["coverage_percent"] = (
        100 * availability.animals_with_endpoint / availability.animals_in_cell
    )
    registry = pd.read_csv(REGISTRY)
    eligible = registry[
        ~pc.as_bool(registry.is_negative_control) & ~registry.animal_id.isin(pc.ANIMAL_EXCLUSIONS)
    ]
    design = (
        eligible.groupby(
            ["preparation", "magnification_class", "antibody_panel", "model_merged"], observed=True
        )
        .agg(animals=("animal_uid", "nunique"), acquisitions=("idname", "size"))
        .reset_index()
    )
    design["note"] = (
        "registry availability only; readable files, usable maps and matched acquisition settings are additional requirements"
    )
    return availability, power, design


def table_three() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    long, qc = md.load_intake()
    long["group"] = long["induction"].map(pc.INDUCTION)
    long["sex"] = long["sex"].map(pc.SEX)
    long["window"] = np.where(
        long["is_hfd"],
        "high-fat diet",
        np.where(long["day"] > BASELINE_LAST_DAY, "late standard chow", "baseline"),
    )

    rows = []
    for (kind, cage), sub in long.groupby(["kind", "cage_id"], observed=True):
        base = sub[sub["window"] == "baseline"]
        hfd = sub[sub["window"] == "high-fat diet"]
        rows.append(
            {
                "kind": kind,
                "cage_id": cage,
                "model_code": sub["MODEL"].iloc[0],
                "group": sub["group"].dropna().iloc[0] if sub["group"].notna().any() else "",
                "sex": sub["sex"].dropna().iloc[0] if sub["sex"].notna().any() else "",
                "baseline_days_expected": int(base["day"].nunique()),
                "baseline_days_recorded": int(base["value"].notna().sum()),
                "baseline_complete": bool(
                    base["value"].notna().sum() == base["day"].nunique() and len(base)
                ),
                "baseline_mean": (
                    round(float(base["value"].mean()), 3) if base["value"].notna().any() else np.nan
                ),
                "hfd_days_recorded": int(hfd["value"].notna().sum()),
                "hfd_mean": (
                    round(float(hfd["value"].mean()), 3) if hfd["value"].notna().any() else np.nan
                ),
                "unit": sub["unit"].iloc[0],
            }
        )
    cages = pd.DataFrame(rows)
    cages["hfd_change_percent"] = (100 * (cages["hfd_mean"] / cages["baseline_mean"] - 1)).round(1)

    completeness = (
        long.groupby(["kind", "timepoint", "day", "window"], observed=True)
        .agg(cages_recorded=("value", "count"), cages_possible=("value", "size"))
        .reset_index()
    )
    completeness["percent_recorded"] = (
        100 * completeness["cages_recorded"] / completeness["cages_possible"].clip(lower=1)
    ).round(1)
    completeness["complete"] = completeness["cages_recorded"] == completeness["cages_possible"]

    summary = []
    for kind, sub in cages.groupby("kind"):
        hfd_cells = completeness[
            (completeness["kind"] == kind) & (completeness["window"] == "high-fat diet")
        ]
        summary.append(
            {
                "kind": kind,
                "unit": sub["unit"].iloc[0],
                "cages_with_any_record": int(len(sub)),
                "cages_with_complete_baseline": int(sub["baseline_complete"].sum()),
                "control_cages_complete": int(
                    ((sub["group"] == "Control") & sub["baseline_complete"]).sum()
                ),
                "stz_cages_complete": int(
                    ((sub["group"] == "STZ") & sub["baseline_complete"]).sum()
                ),
                "hfd_cells_filled": int(hfd_cells["cages_recorded"].sum()),
                "hfd_cells_possible": int(hfd_cells["cages_possible"].sum()),
                "hfd_timepoints_complete": int(hfd_cells["complete"].sum()),
                "cages_with_hfd_data": int(sub["hfd_mean"].notna().sum()),
                "control_cages_with_hfd_data": int(
                    ((sub["group"] == "Control") & sub["hfd_mean"].notna()).sum()
                ),
                "testable": False,
                "reason": "the high-fat-diet window has too few control cages for any test",
            }
        )
    return cages, completeness, pd.DataFrame(summary)


DICT_2 = [
    (
        "Availability.design_cell",
        "Curated primary diabetes stage; DM is labelled DM2 in the paper.",
    ),
    (
        "Availability.animals_with_endpoint",
        "Eligible animals with a value for this endpoint; n varies with assay availability.",
    ),
    (
        "Power.source_table",
        "Current analysis table from which this contrast and sample size were read.",
    ),
    (
        "Power.n_1 / n_2",
        "Group sizes, or equal paired-eye counts. In paired designs n independent animals is n_1, not n_1+n_2.",
    ),
    (
        "Power.detectable_cohens_d_at_80pct_power",
        "Design reference from a two-sample t-test at alpha .05, not observed power and not power for a rank test. No paired calculation is supplied.",
    ),
    (
        "Power.smallest_attainable_exact_p",
        "Unadjusted exact-test floor. Ties/zero differences can raise it. Missing where the source does not define one.",
    ),
    (
        "Power.can_ever_reach_p_0.05",
        "Attainability of nominal p < .05, not evidence of adequate power or equivalence.",
    ),
    (
        "Design",
        "Registry inventory after animal exclusions; acquisitions are not independent animals or proof of analysable tissue.",
    ),
]


DICT_3 = [
    (
        "Cages.baseline_complete",
        "True where the cage has a value on every day of the T1-T14 baseline window.",
    ),
    (
        "Cages.baseline_mean",
        "Mean daily intake per mouse over the baseline window; an intake summary; Figure 1 uses the age-aligned cage endpoints exported in its source data.",
    ),
    (
        "Cages.hfd_change_percent",
        "Percentage change from that cage's own baseline mean into the high-fat-diet window.",
    ),
    ("Completeness.percent_recorded", "Share of cages with a value at that timepoint."),
    ("Completeness.complete", "True only where every cage has a value."),
    (
        "Summary.hfd_cells_filled / hfd_cells_possible",
        "How much of the high-fat-diet block exists at all.",
    ),
    (
        "Summary.control_cages_with_hfd_data",
        "The number that makes the high-fat-diet comparison impossible.",
    ),
    (
        "Units",
        "Food in grams per mouse per day, water in millilitres per mouse per day. THE UNIT IS THE CAGE, NOT THE MOUSE.",
    ),
]


def write_workbook(path: Path, sheets: dict, dictionary: list) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        pd.DataFrame(dictionary, columns=["field", "definition"]).to_excel(
            writer, sheet_name="Data dictionary", index=False
        )
        for name in list(sheets) + ["Data dictionary"]:
            sheet = writer.sheets[name]
            frame = sheets.get(name, pd.DataFrame(dictionary, columns=["field", "definition"]))
            for i, column in enumerate(frame.columns, start=1):
                width = min(
                    max(
                        len(str(column)) + 2,
                        int(frame[column].astype(str).str.len().quantile(0.9)) + 2,
                    ),
                    72,
                )
                sheet.column_dimensions[sheet.cell(row=1, column=i).column_letter].width = width
            sheet.freeze_panes = "A2"


def main() -> int:
    pc.ensure(TABLES)
    availability, power, design = table_two()
    cages, completeness, summary = table_three()

    pc.save_table(availability, TABLES / "Supplementary_Table_2_endpoint_availability.csv")
    pc.save_table(power, TABLES / "Supplementary_Table_2_statistical_power.csv")
    pc.save_table(design, TABLES / "Supplementary_Table_2_imaging_design.csv")
    write_workbook(
        TABLES / "Supplementary_Table_2_cohort_design_and_power.xlsx",
        {"Availability": availability, "Power": power, "Design": design},
        DICT_2,
    )

    pc.save_table(cages, TABLES / "Supplementary_Table_3_cage_records.csv")
    pc.save_table(completeness, TABLES / "Supplementary_Table_3_completeness.csv")
    pc.save_table(summary, TABLES / "Supplementary_Table_3_summary.csv")
    write_workbook(
        TABLES / "Supplementary_Table_3_intake_record.xlsx",
        {"Summary": summary, "Cages": cages, "Completeness": completeness},
        DICT_3,
    )

    unreachable = power[~power["can_ever_reach_p_0.05"]]
    print("Supplementary Table 2")
    print(f"  design cells listed            {len(availability)}")
    print(f"  contrasts assessed             {len(power)}")
    print(f"  cannot reach p < 0.05 ever     {len(unreachable)}")
    print(f"  imaging design cells           {len(design)}")
    print("\nSupplementary Table 3")
    print(
        summary[
            [
                "kind",
                "cages_with_any_record",
                "cages_with_complete_baseline",
                "hfd_cells_filled",
                "hfd_cells_possible",
                "control_cages_with_hfd_data",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
