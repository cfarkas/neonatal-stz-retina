#!/usr/bin/env python3
"""Figure 1, stage 00: build the whole metabolic characterisation dataset.

Use the same identifiers for every time series and keep measurement dates,
follow-up and eligibility explicit.

  body mass      BODYWEIGHTS.csv
  glycaemia      GLUCOSE_BASELINE.csv and TTG.csv
  intake         AVG_INGEST_FOOD_STZ_NN.csv and AVG_INGEST_WATER_STZ_NN.csv

Two properties of the source drive everything downstream and are resolved here
rather than in any panel.

Assessment dates are not shared. The 41 animals were assessed across 18 separate
sessions, so a calendar date is not a study phase; the round T1/T2/T3 is the
rank of each animal's own assessment dates.

Two IPGTT protocols were run. 67 tests sample 0-60 min and 47 sample 0-120.
Integrating each over whatever window it happens to have would let the protocol
masquerade as biology, so the area is computed over 0-60, which every usable
test covers and which is the primary endpoint, and again over 0-120 for the
subset that reaches it.

The intake tables are the one place where the datum is a cage rather than an
animal. That is carried explicitly through every column name and stated on the
panels that use it.

Two further things this stage resolves
--------------------------------------
Intake is placed on a real age axis. The columns T1..T21 of the intake tables
are the ordinal of a measurement round, not a date: cages entered the study
nine months apart and the same T is 31 days of life in one cage and 53 in
another. AGE_INGEST.csv maps each cage's rounds to days of life and that is the
axis the intake panels use. One cage, `6`, has intake but no entry in
AGE_INGEST.csv and therefore cannot be placed on the axis at all.

Animals are grouped by DIABETES_STAGE, from DATA_BASE.csv, rather than only by
induction. The glossary in DOC_TESIS.xlsx records that DM and DM1 are type 1
diabetes from streptozotocin, while STZ2m is a MIXED type 2 model combining a
high-fat diet with low-dose streptozotocin. Those are two different
experiments, so STZ2m is excluded from the stage contrast and reported beside
it. The induction-by-sex grouping is retained in parallel, because sex
determines whether induction succeeds and that is a separate claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import metabolic_data as md  # noqa: E402
import paper_common as pc  # noqa: E402

FIG = "Fig1"
OUT = pc.figure_dir(FIG) / "source_data"
BASELINE_LAST_DAY = 14

#: Width of the age bin for the intake curves, in days of life. The cages were
#: measured on their own schedules, so at any single exact age only one or two
#: contribute and an unbinned mean jumps between subsets of cages rather than
#: tracking intake. Five days is the median spacing between a cage's own
#: consecutive rounds, so a bin holds about one round per cage.
AGE_BIN_DAYS = 5.0


def label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={
            "ANIMAL_ID": "animal_id",
            "BOX": "box",
            "TREATMENT": "treatment",
            "SEX": "sex_code",
        }
    )
    df["group"] = df["treatment"].map(pc.INDUCTION)
    df["sex"] = df["sex_code"].map(pc.SEX)
    df["group_sex"] = df["group"] + " " + df["sex"]
    return df


def main() -> int:
    pc.ensure(OUT)
    bw, qc_bw = md.load_bodyweights()
    baseline, qc_base = md.load_glucose_baseline()
    ipgtt_long, tests, qc_ipgtt = md.load_ipgtt()
    intake, qc_intake = md.load_intake()
    master, master_qc = md.build_animal_master()

    # --- animal-level master: the unit of every panel but the intake ones ---
    animals = master[
        [
            "ANIMAL_ID",
            "BOX",
            "group",
            "sex",
            "group_sex",
            "stage",
            "stage_label",
            "in_stage_contrast",
            "age_at_end_days",
            "n_weighings",
            "age_first_days",
            "age_last_days",
            "followup_days",
            "weight_first_g",
            "weight_last_g",
            "weight_gain_g",
            "growth_rate_g_per_day",
            "glycaemia_peak_mgdl",
            "glycaemia_sessions",
            "confirmed_hyperglycaemic",
            "failed_induction",
            "control_above_threshold",
            "n_ipgtt",
            "n_ipgtt_extended",
            "final_auc_0_60",
            "final_auci_0_60",
            "final_auc_0_120",
            "final_auci_0_120",
            "final_glucose_t0_mgdl",
            "final_glucose_peak_mgdl",
            "final_glucose_t120_mgdl",
        ]
    ].rename(columns={"ANIMAL_ID": "animal_id", "BOX": "box"})
    animals["usable_growth_curve"] = animals["n_weighings"] >= 5
    # Weight gain per day of follow-up. Raw gain confounds severity with how
    # long the animal lived, and the DM1 animals were killed around day 90
    # where the others reached day 133, so the raw difference would partly be
    # a difference in exposure time.
    animals["weight_gain_per_day_g"] = animals["weight_gain_g"] / animals["followup_days"].replace(
        0, np.nan
    )

    # Every long table carries the stage, so no downstream stage grouping has
    # to re-join DATA_BASE.csv and risk a different merge.
    stage_of = animals.set_index("animal_id")["stage"]

    def with_stage(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["stage"] = df["animal_id"].map(stage_of)
        df["in_stage_contrast"] = df["stage"].isin(pc.STAGE_ORDER)
        return df

    # --- body mass -------------------------------------------------------
    long = with_stage(label(bw))[
        [
            "animal_id",
            "box",
            "group",
            "sex",
            "group_sex",
            "stage",
            "in_stage_contrast",
            "date",
            "age_days",
            "week_on_study",
            "body_weight_g",
        ]
    ]
    long = long.sort_values(["animal_id", "age_days"])
    per_animal_week = (
        long.groupby(["group", "sex", "week_on_study", "animal_id"], observed=True)["body_weight_g"]
        .mean()
        .reset_index()
    )
    weekly = (
        per_animal_week.groupby(["group", "sex", "week_on_study"], observed=True)["body_weight_g"]
        .agg(n="count", mean="mean", sd="std", median="median")
        .reset_index()
    )
    weekly["sem"] = weekly["sd"] / np.sqrt(weekly["n"].clip(lower=1))

    # --- glycaemia --------------------------------------------------------
    baseline = with_stage(label(baseline))[
        [
            "animal_id",
            "box",
            "group",
            "sex",
            "group_sex",
            "stage",
            "in_stage_contrast",
            "date",
            "round",
            "round_label",
            "glucose_mgdl",
        ]
    ]
    ipgtt_long = with_stage(label(ipgtt_long))[
        [
            "animal_id",
            "group",
            "sex",
            "group_sex",
            "stage",
            "in_stage_contrast",
            "date",
            "time_min",
            "glucose_mgdl",
        ]
    ]

    # --- intake, cage level, on a real days-of-life axis -------------------
    intake["group"] = intake["induction"].map(pc.INDUCTION)
    intake["sex_label"] = intake["sex"].map(pc.SEX)
    intake["group_sex"] = intake["group"] + " " + intake["sex_label"]
    intake["window"] = np.where(
        intake["is_hfd"],
        "HFD",
        np.where(intake["day"] > BASELINE_LAST_DAY, "late standard chow", "baseline"),
    )
    # The high-fat rounds are a different diet, so they never enter a curve
    # that is read as the natural course of the model.
    intake["in_age_curve"] = intake["value"].notna() & intake["has_age"] & ~intake["is_hfd"]
    intake["stage_label"] = (
        intake["cage_stage"]
        .map(pc.STAGE_LABELS)
        .fillna(intake["cage_stage"].replace({"MIXED": "Mixed cage", "": "Unallocated cage"}))
    )
    # The calendar date of every round, so that the day a cage moved onto the
    # high-fat diet can be set beside the dates of its animals' weighings,
    # fasting glycaemia and IPGTT (stage 01).
    rounds, _ = md.load_intake_ages()
    intake["date"] = (
        rounds.set_index(["cage_id", "round"])["date"]
        .reindex(pd.MultiIndex.from_arrays([intake["cage_id"], intake["round"]]))
        .to_numpy()
    )

    cages = (
        intake.dropna(subset=["value"])
        .groupby(
            [
                "kind",
                "unit",
                "window",
                "cage_id",
                "MODEL",
                "group",
                "sex_label",
                "group_sex",
                "cage_stage",
                "cage_stage_detail",
            ],
            observed=True,
        )["value"]
        .agg(n_days="count", mean="mean", median="median", sd="std")
        .reset_index()
    )
    ages = (
        intake.dropna(subset=["value", "age_days"])
        .groupby(["kind", "window", "cage_id"], observed=True)["age_days"]
        .agg(age_first_days="min", age_last_days="max")
        .reset_index()
    )
    cages = cages.merge(ages, on=["kind", "window", "cage_id"], how="left")

    # Age-binned curve: average within a cage inside each bin first, then
    # across cages, so the band is always between cages and never between
    # repeated measurements of the same cage.
    curve = intake[intake["in_age_curve"]].copy()
    curve["age_bin"] = (curve["age_days"] // AGE_BIN_DAYS) * AGE_BIN_DAYS + AGE_BIN_DAYS / 2
    per_cage_bin = (
        curve.groupby(["kind", "unit", "cage_stage", "group", "cage_id", "age_bin"], observed=True)[
            "value"
        ]
        .mean()
        .reset_index()
    )
    age_curve = (
        per_cage_bin.groupby(["kind", "unit", "cage_stage", "group", "age_bin"], observed=True)[
            "value"
        ]
        .agg(n_cages="count", mean="mean", sd="std", median="median")
        .reset_index()
    )
    age_curve["sem"] = age_curve["sd"] / np.sqrt(age_curve["n_cages"].clip(lower=1))

    written = [
        pc.save_table(animals, OUT / "Figure_1_animal_values.csv"),
        pc.save_table(long, OUT / "Figure_1_bodyweight_long.csv"),
        pc.save_table(weekly, OUT / "Figure_1_bodyweight_weekly.csv"),
        pc.save_table(baseline, OUT / "Figure_1_glycaemia_long.csv"),
        pc.save_table(ipgtt_long, OUT / "Figure_1_ipgtt_long.csv"),
        pc.save_table(label(tests), OUT / "Figure_1_ipgtt_tests.csv"),
        pc.save_table(intake, OUT / "Figure_1_intake_long.csv"),
        pc.save_table(cages, OUT / "Figure_1_intake_cage_values.csv"),
        pc.save_table(per_cage_bin, OUT / "Figure_1_intake_cage_age_bins.csv"),
        pc.save_table(age_curve, OUT / "Figure_1_intake_age_curve.csv"),
    ]
    pc.write_receipt(
        FIG,
        __file__,
        inputs={"tables": str(pc.RAW_TABLES)},
        outputs=written,
        notes={
            "bodyweight": qc_bw,
            "glucose_baseline": qc_base,
            "ipgtt": qc_ipgtt,
            "intake": qc_intake,
            "failed_induction": master_qc["failed_induction"],
            "control_above_threshold": master_qc["control_above_threshold"],
        },
    )

    print(f"animals                   {len(animals)}")
    print(f"  confirmed hyperglycaemic {int(animals['confirmed_hyperglycaemic'].sum())}")
    print(f"  failed STZ induction     {master_qc['failed_induction']}")
    print(f"  controls above threshold {master_qc['control_above_threshold']}")
    print(f"weighings kept            {len(long)}")
    print(f"fasting measurements      {len(baseline)} over {baseline['date'].nunique()} sessions")
    print(
        f"IPGTT usable / 0-60 / 0-120 "
        f"{qc_ipgtt['tests_usable']} / {qc_ipgtt['tests_common_window_0_60']} / "
        f"{qc_ipgtt['tests_extended_window_0_120']}"
    )
    print(f"intake cages              {intake['cage_id'].nunique()}")
    print(animals.groupby("group_sex").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
