#!/usr/bin/env python3
"""Load, clean and QC the five physiology tables, once, for every figure.

The pendrive tables are semicolon-separated with a decimal comma and a Spanish
`DD-MM-YYYY` date. They are hand-maintained, so this module does the cleaning in
one place and every figure inherits the identical cohort:

  BODYWEIGHTS.csv       longitudinal mass, one row per weighing
  GLUCOSE_BASELINE.csv  fasting glycaemia, one row per session
  TTG.csv               IPGTT, one row per timepoint of one test
  LIPID_PROFILE.csv     terminal serum chemistry, one row per animal
  AVG_INGEST_*.csv       cage-level daily intake, wide across T1..T21
  ADIPOSE_TISSUE.csv    visceral fat mass, one row per animal
  INSULIN1.csv          serum insulin, one row per animal
  CATALASE.csv          retinal catalase activity, one row per EYE
  TBARS.csv             retinal lipid peroxidation, one row per EYE

Cohort rules applied here and nowhere else
------------------------------------------
* The biological unit is the animal, keyed on ANIMAL_ID.
* An STZ animal is `confirmed` when any fasting glycaemia exceeds 250 mg/dL.
  Five STZ animals never do; they are kept in the table, flagged, and each
  figure states whether it analyses by assignment or by confirmation.
* Two CONTROL animals exceed the same threshold by a few mg/dL. They are
  flagged as `control_above_threshold` rather than reassigned, because nothing
  in the source distinguishes a mislabelled cage from a genuine outlier.
* Rows whose date fails to parse are dropped from time-resolved analyses and
  counted in the QC report, never silently discarded.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_common as pc  # noqa: E402


DATE_FORMAT = "%d-%m-%Y"
IPGTT_TIMEPOINTS = (0, 15, 30, 45, 60, 90, 120)
MIN_IPGTT_POINTS = 5

# Investigator-confirmed transcription errors in the terminal systemic assays,
# 2026-10-30. Apply only in those two source tables, preserving raw CSV bytes.
TISSUE_ANIMAL_ALIASES = {"1A3": "11A1", "1A4": "11A2"}
SUPPLEMENTAL_CONTROL_IDS = {"CTRERM", "CTRERF1", "CTRERF2"}

#: Two IPGTT protocols were run. 67 tests sample 0-60 min and 47 sample 0-120 min,
#: so a single area statistic would compare a short curve with a long one and read
#: the protocol as biology. Every usable test covers 0-60, which is therefore the
#: common window and the primary endpoint; 0-120 is the extended secondary.
IPGTT_COMMON_WINDOW_MIN = 60
IPGTT_EXTENDED_WINDOW_MIN = 120


def _read(name: str) -> pd.DataFrame:
    df = pd.read_csv(pc.RAW_TABLES / name, sep=";", decimal=",", encoding="utf-8-sig")
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def _dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format=DATE_FORMAT, errors="coerce")


def _tidy_ids(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("ANIMAL_ID", "BOX", "TREATMENT", "SEX", "GENOTYPE"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


# --------------------------------------------------------------------------
# Individual tables
# --------------------------------------------------------------------------


def load_bodyweights() -> tuple[pd.DataFrame, dict]:
    df = _tidy_ids(_read("BODYWEIGHTS.csv"))
    qc = {"rows_read": len(df)}
    df["date"] = _dates(df["DATE"])
    df["body_weight_g"] = pd.to_numeric(df["BODYWEIGHT"], errors="coerce")
    df["age_days"] = pd.to_numeric(df["AGEINDAYS"], errors="coerce")
    qc["unparsed_dates"] = int(df["date"].isna().sum())
    qc["missing_weight"] = int(df["body_weight_g"].isna().sum())
    df = df.dropna(subset=["body_weight_g", "age_days"]).copy()
    dup = df.duplicated(["ANIMAL_ID", "age_days"], keep=False)
    qc["duplicate_animal_age_rows"] = int(dup.sum())
    df["week_on_study"] = (
        (df["age_days"] - df.groupby("ANIMAL_ID")["age_days"].transform("min")) // 7
    ).astype(int)
    qc["rows_kept"] = len(df)
    qc["animals"] = int(df["ANIMAL_ID"].nunique())
    return df, qc


def load_glucose_baseline() -> tuple[pd.DataFrame, dict]:
    df = _tidy_ids(_read("GLUCOSE_BASELINE.csv"))
    qc = {"rows_read": len(df)}
    df["date"] = _dates(df["DATE"])
    df["glucose_mgdl"] = pd.to_numeric(df["GLUCOSE"], errors="coerce")
    qc["unparsed_dates"] = int(df["date"].isna().sum())
    qc["missing_glucose"] = int(df["glucose_mgdl"].isna().sum())
    df = df.dropna(subset=["date", "glucose_mgdl"]).copy()
    df["at_meter_max"] = df["glucose_mgdl"] >= pc.GLUCOMETER_MAX_MGDL
    qc["readings_at_meter_max"] = int(df["at_meter_max"].sum())
    # Sessions are not calendar-aligned across animals, so the round is the rank
    # of that animal's own assessment dates: T1, T2, T3.
    df["round"] = (
        df.sort_values("date").groupby("ANIMAL_ID")["date"].rank(method="dense").astype(int)
    )
    df["round_label"] = "T" + df["round"].astype(str)
    qc["rows_kept"] = len(df)
    qc["animals"] = int(df["ANIMAL_ID"].nunique())
    qc["sessions"] = int(df["date"].nunique())
    return df, qc


def load_ipgtt() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (long timepoints, one row per usable test, QC)."""
    df = _tidy_ids(_read("TTG.csv"))
    qc = {"rows_read": len(df)}
    df["date"] = _dates(df["DATE"])
    df["glucose_mgdl"] = pd.to_numeric(df["GLUCOSE"], errors="coerce")
    df["time_min"] = pd.to_numeric(df["TIME_MIN"], errors="coerce")
    qc["missing_glucose"] = int(df["glucose_mgdl"].isna().sum())
    df = df.dropna(subset=["date", "glucose_mgdl", "time_min"]).copy()
    df["time_min"] = df["time_min"].astype(int)
    qc["rows_kept"] = len(df)

    tests = []
    for (animal, date), g in df.groupby(["ANIMAL_ID", "date"]):
        g = g.sort_values("time_min").drop_duplicates("time_min", keep="first")
        meta = g.iloc[0]
        total, incr = pc.auc_trapezoid(g["time_min"], g["glucose_mgdl"])
        windows = {}
        for tag, stop in (("0_60", IPGTT_COMMON_WINDOW_MIN), ("0_120", IPGTT_EXTENDED_WINDOW_MIN)):
            w = g[g["time_min"] <= stop]
            covered = bool((w["time_min"] == 0).any() and (w["time_min"] == stop).any())
            a, ai = pc.auc_trapezoid(w["time_min"], w["glucose_mgdl"])
            windows[f"auc_{tag}"] = a if covered else np.nan
            windows[f"auci_{tag}"] = ai if covered else np.nan
            windows[f"covers_{tag}"] = covered
        basal = g.loc[g["time_min"] == 0, "glucose_mgdl"]
        peak = g["glucose_mgdl"].max()
        capped = int((g["glucose_mgdl"] >= pc.GLUCOMETER_MAX_MGDL).sum())
        tests.append(
            {
                "ANIMAL_ID": animal,
                "date": date,
                "BOX": meta["BOX"],
                "TREATMENT": meta["TREATMENT"],
                "SEX": meta["SEX"],
                "GENOTYPE": meta.get("GENOTYPE", ""),
                "n_timepoints": int(g["time_min"].nunique()),
                "has_baseline": bool(len(basal)),
                "max_time_min": int(g["time_min"].max()),
                "glucose_t0_mgdl": float(basal.iloc[0]) if len(basal) else np.nan,
                "glucose_peak_mgdl": float(peak),
                "glucose_t120_mgdl": (
                    float(g.loc[g["time_min"] == 120, "glucose_mgdl"].iloc[0])
                    if (g["time_min"] == 120).any()
                    else np.nan
                ),
                "auc_total": total,
                "auc_incremental": incr,
                # Readings at the meter maximum are "HI": the true value is at
                # least that high, so AUC and peak of this test are lower bounds.
                "n_at_meter_max": capped,
                "meter_capped": capped > 0,
                **windows,
            }
        )
    tests = pd.DataFrame(tests)
    tests["usable"] = (tests["n_timepoints"] >= MIN_IPGTT_POINTS) & tests["has_baseline"]
    # An IPGTT is only comparable across animals when it spans the same window;
    # AUC over a shorter window is smaller for arithmetic, not biological, reasons.
    tests["full_window"] = tests["covers_0_120"]
    tests["diabetic_by_ipgtt_t0"] = tests["glucose_t0_mgdl"] > pc.DIABETES_THRESHOLD_MGDL
    tests["round"] = (
        tests.sort_values("date").groupby("ANIMAL_ID")["date"].rank(method="dense").astype(int)
    )
    qc["tests_total"] = len(tests)
    qc["tests_usable"] = int(tests["usable"].sum())
    qc["tests_common_window_0_60"] = int((tests["usable"] & tests["covers_0_60"]).sum())
    qc["tests_extended_window_0_120"] = int((tests["usable"] & tests["covers_0_120"]).sum())
    qc["animals"] = int(tests.loc[tests["usable"], "ANIMAL_ID"].nunique())
    qc["readings_at_meter_max"] = int((df["glucose_mgdl"] >= pc.GLUCOMETER_MAX_MGDL).sum())
    qc["animals_with_meter_max"] = int(
        df.loc[df["glucose_mgdl"] >= pc.GLUCOMETER_MAX_MGDL, "ANIMAL_ID"].nunique()
    )
    qc["tests_meter_capped"] = int((tests["usable"] & tests["meter_capped"]).sum())
    return df, tests, qc


def load_lipids() -> tuple[pd.DataFrame, dict]:
    # The investigator's updated CSV has trailing comma-only export fields.
    # Read as text so decimal commas and those empty suffixes remain distinct.
    df = pd.read_csv(
        pc.RAW_TABLES / "LIPID_PROFILE.csv",
        sep=";",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    df.columns = [c.strip().rstrip(",") for c in df.columns]
    df = _tidy_ids(df)
    qc = {"rows_read": len(df)}
    recovered = df["ANIMAL_ID"].eq("") & df["BOX"].isin(SUPPLEMENTAL_CONTROL_IDS)
    df["animal_id_recorded"] = df["ANIMAL_ID"]
    df.loc[recovered, "ANIMAL_ID"] = df.loc[recovered, "BOX"]
    qc["investigator_ids_recovered_from_BOX"] = df.loc[recovered, "ANIMAL_ID"].tolist()
    if df["ANIMAL_ID"].eq("").any() or df["ANIMAL_ID"].duplicated().any():
        raise ValueError("Lipid records require one identified row per animal")
    # The glossary records that some BOX cells hold the animal code ('1A1')
    # where the cage code ('1A') belongs. Repair the cage, keep the original.
    df["box_original"] = df["BOX"]
    fixed = df["BOX"].where(
        df["BOX"] != df["ANIMAL_ID"], df["ANIMAL_ID"].str.replace(r"\d+$", "", regex=True)
    )
    qc["box_cells_repaired"] = int((fixed != df["BOX"]).sum())
    df["BOX"] = fixed
    df.loc[df["ANIMAL_ID"].isin(SUPPLEMENTAL_CONTROL_IDS), "BOX"] = ""
    rename = {
        "COLESTEROL": "cholesterol_mgdl",
        "TAG": "triglycerides_mgdl",
        "LDL": "ldl_mgdl",
        "HDL": "hdl_mgdl",
        "GLYCOSURY": "glycosuria_mgdl",
    }
    for src, dst in rename.items():
        values = df[src].str.strip().str.rstrip(",").str.replace(",", ".", regex=False)
        parsed = pd.to_numeric(values.replace("", np.nan), errors="coerce")
        if (values.ne("") & parsed.isna()).any():
            raise ValueError(f"Unparsed numeric value in {src}")
        df[dst] = parsed
    qc["analyte_n"] = {dst: int(df[dst].notna().sum()) for dst in rename.values()}
    qc["animals"] = int(df["ANIMAL_ID"].nunique())
    return df, qc


def load_animal_registry() -> tuple[pd.DataFrame, dict]:
    """DATA_BASE.csv: the allocation record, one row per animal.

    This is the table that says what each animal WAS, as opposed to what was
    measured on it: its diabetes stage, which agent each eye received, what the
    tissue was processed for, and when it was born and killed. Where it
    disagrees with a measurement table it wins, because it is the allocation
    and the others are observations of it; every disagreement is listed by
    ``scripts/utilities/07_audit_raw_data.py`` and none is repaired silently.
    """
    df = _tidy_ids(_read("DATA_BASE.csv"))
    qc = {"rows_read": len(df)}
    df["allocation_present_in_DATA_BASE"] = True
    df["allocation_source"] = "DATA_BASE.csv"
    lipid, _ = load_lipids()
    supplemental = lipid[
        lipid.ANIMAL_ID.isin(SUPPLEMENTAL_CONTROL_IDS) & ~lipid.ANIMAL_ID.isin(df.ANIMAL_ID)
    ]
    extra = []
    for r in supplemental.itertuples():
        row = {column: np.nan for column in df.columns}
        row.update(
            ANIMAL_ID=r.ANIMAL_ID,
            BOX="",
            SEX=r.SEX,
            STRAIN=r.GENOTYPE,
            STZ_MODEL="CONTROL",
            MDA_MODEL="NO",
            DIABETES_STAGE="CONTROL",
            OD_THERAPY="",
            OI_THERAPY="",
            DESTINATION_EYES="",
            allocation_present_in_DATA_BASE=False,
            allocation_source="investigator-confirmed control; LIPID_PROFILE.csv, 2026-10-30",
        )
        extra.append(row)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    # Case is NOT normalised on DIABETES_STAGE: 'STZ2m' is the literal code in
    # the source and in the glossary, and upper-casing it would silently
    # create a stage that matches nothing downstream.
    for col in ("STZ_MODEL", "MDA_MODEL", "OD_THERAPY", "OI_THERAPY", "DESTINATION_EYES", "STRAIN"):
        df[col] = df[col].astype(str).str.strip().str.upper()
    df["DIABETES_STAGE"] = df["DIABETES_STAGE"].astype(str).str.strip()
    df["stage_recorded"] = df["DIABETES_STAGE"]
    df["strain_recorded"] = df["STRAIN"]
    df.loc[~df.allocation_present_in_DATA_BASE, "stage_recorded"] = ""
    assigned = df["ANIMAL_ID"].map(pc.CONFIRMED_STAGE_ASSIGNMENTS)
    df["DIABETES_STAGE"] = assigned.fillna(df["DIABETES_STAGE"])
    df.loc[df["ANIMAL_ID"].isin(pc.CONFIRMED_C57BL6), "STRAIN"] = "C57BL6"
    df["date_born"] = _dates(df["BORN"])
    df["date_end"] = _dates(df["END"])
    df["age_at_end_days"] = pd.to_numeric(df["AGE_IN_DAYS"], errors="coerce")
    df["stage"] = df["DIABETES_STAGE"]
    df["stage_label"] = df["stage"].map(pc.STAGE_LABELS).fillna(df["stage"])
    df["in_stage_contrast"] = df["stage"].isin(pc.STAGE_ORDER)
    df["in_diabetes_arm"] = df["STZ_MODEL"].isin(["CONTROL", "STZ"])
    df["therapy_od"] = df["OD_THERAPY"]
    df["therapy_oi"] = df["OI_THERAPY"]
    # A treated-versus-vehicle pair needs DIFFERENT agents in the two eyes.
    # Animals that got trehalose or saline on both sides are not contrasts;
    # they are the only measurement in this study of how large a left-right
    # difference is in the absence of a treatment difference, so they are kept
    # and labelled rather than discarded.
    df["eye_design"] = np.select(
        [
            (df["therapy_od"] == "TRE") & (df["therapy_oi"] == "SF"),
            (df["therapy_od"] == "SF") & (df["therapy_oi"] == "TRE"),
            df["therapy_od"] == df["therapy_oi"],
        ],
        ["treated_right", "treated_left", "same_both_eyes"],
        default="other",
    )
    df.loc[
        ~df.allocation_present_in_DATA_BASE | df["therapy_od"].eq("ND") | df["therapy_oi"].eq("ND"),
        "eye_design",
    ] = "unknown"
    df["is_contrast_pair"] = df["eye_design"].isin(["treated_right", "treated_left"])
    df["is_symmetry_control"] = (df["eye_design"] == "same_both_eyes") & df["therapy_od"].isin(
        ["TRE", "SF"]
    )
    qc["animals"] = int(df["ANIMAL_ID"].nunique())
    qc["stage_counts"] = df["stage"].value_counts().to_dict()
    qc["eye_design_counts"] = df["eye_design"].value_counts().to_dict()
    qc["in_diabetes_arm"] = int(df["in_diabetes_arm"].sum())
    return df, qc


def load_intake_ages() -> tuple[pd.DataFrame, dict]:
    """AGE_INGEST.csv: the real age in days of every cage at every intake round.

    The intake tables are indexed T1..T21, which is the ordinal of a weighing
    round and NOT a shared calendar day: cages entered the study months apart
    and were sampled on their own schedule. Plotting intake against T treats
    animals of 32 and 53 days of age as the same point. This table is the map
    from T to days of life, per cage, and every intake panel uses it.
    """
    df = _read("AGE_INGEST.csv")
    df["BOX"] = df["BOX"].astype(str).str.strip()
    df["date_born"] = _dates(df["DATE_BORN"])
    value_cols = [c for c in df.columns if re.fullmatch(r"T\d+", c)]
    long = df.melt(
        id_vars=["BOX", "DATE_BORN", "date_born"],
        value_vars=value_cols,
        var_name="timepoint",
        value_name="age_days",
    )
    long = long.rename(columns={"BOX": "cage_id"})
    long["age_days"] = pd.to_numeric(long["age_days"], errors="coerce")
    long["round"] = long["timepoint"].str.extract(r"T(\d+)").astype(int)
    long["date"] = long["date_born"] + pd.to_timedelta(long["age_days"], unit="D")
    long = long.dropna(subset=["age_days"])
    qc = {
        "cages": int(long["cage_id"].nunique()),
        "rounds": int(long["round"].nunique()),
        "age_range_days": [float(long["age_days"].min()), float(long["age_days"].max())],
    }
    return long, qc


#: Cages whose stage the investigator assigned where the allocation of their
#: animals does not give a single stage (2026-10-16, revised 2026-11-03):
#:   2B  CONTROL; 2B4 got STZ beside three controls, never became diabetic and
#:       is excluded, but its intake is part of the cage average
#:   3C  CONTROL; coded CTR_M_3 in the intake tables. 3C1 and 3C2 are
#:       controls; 3C3 is DM2 on HFD while its cagemates were on chow
#:   6B  MIXED; only M1 and M2 (DM2) got HFD, M3 and M4 (DM1) did not, so the
#:       cage average mixes two diets and two stages and stays out of every
#:       stage contrast
#: Every other cage takes its stage from its animals. A cage holding more
#: than one stage that is not listed here stays `MIXED` and out of every
#: stage contrast.
CAGE_STAGE_ASSIGNED = {"2B": "CONTROL", "3C": "CONTROL", "6B": "MIXED"}

#: Animals whose diet differed from the one their cage's intake record shows
#: (investigator, 2026-11-03). The value names the cage whose high-fat switch
#: date applies to the animal, or None for an animal never on the high-fat
#: diet although its cage was:
#:   3C3  DM2 fed HFD beside chow-fed cagemates; switched with cage 3B
#:   M3, M4  DM1 animals of 6B; only M1 and M2 received HFD
HFD_DIET_OVERRIDES = {"3C3": "3B", "M3": None, "M4": None}


def assign_cage_stages(long: pd.DataFrame) -> pd.DataFrame:
    """Apply CAGE_STAGE_ASSIGNED to an intake table, recording the source.

    Idempotent, so it can run on a table `load_intake` already built.
    """
    long = long.copy()
    assigned = long["cage_id"].map(CAGE_STAGE_ASSIGNED)
    long["cage_stage"] = assigned.fillna(long["cage_stage"])
    stage = long["cage_stage"].fillna("").astype(str)
    long["cage_stage_source"] = np.select(
        [assigned.notna(), stage == "MIXED", stage != ""],
        [
            "assigned by the investigator, 2026-11-03",
            "DATA_BASE.csv: its animals carry more than one stage",
            "DATA_BASE.csv: every animal in the cage",
        ],
        default="",
    )
    return long


def load_intake() -> tuple[pd.DataFrame, dict]:
    """Cage-level daily intake on a real days-of-life axis.

    The datum is a CAGE, never a mouse: the source values are already averages
    over the animals of a cage, so treating those animals as independent would
    be pseudo-replication. Three things are attached here and nowhere else:

      * the real age of the cage at each round, from AGE_INGEST.csv;
      * the diabetes stage of the cage, from DATA_BASE.csv, with cages that
        hold more than one stage marked `mixed` rather than given a majority
        label, unless the investigator assigned the cage a stage
        (CAGE_STAGE_ASSIGNED);
      * whether the round falls in the high-fat-diet window, which is a
        different diet and therefore not comparable with the rounds before it.
    """
    ages, qc_ages = load_intake_ages()
    age_map = ages.set_index(["cage_id", "round"])["age_days"]
    registry, _ = load_animal_registry()
    arm = registry[registry["in_diabetes_arm"]]

    stages = arm.groupby("BOX")["stage"].agg(lambda s: sorted(set(s))).to_dict()
    members = arm.groupby("BOX")["ANIMAL_ID"].agg(lambda s: ";".join(sorted(s))).to_dict()

    frames = []
    qc: dict = {"ages": qc_ages}
    for name, kind, unit in (
        ("AVG_INGEST_FOOD_STZ_NN.csv", "food", "g/mouse/day"),
        ("AVG_INGEST_WATER_STZ_NN.csv", "water", "mL/mouse/day"),
    ):
        df = _read(name)
        cage_col = df.columns[0]
        df = df.rename(columns={cage_col: "cage_id"})
        df["cage_id"] = df["cage_id"].astype(str).str.strip()
        value_cols = [c for c in df.columns if c.startswith("T") and c[1:2].isdigit()]
        long = df.melt(
            id_vars=["cage_id", "MODEL"],
            value_vars=value_cols,
            var_name="timepoint",
            value_name="value",
        )
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long["kind"] = kind
        long["unit"] = unit
        long["is_hfd"] = long["timepoint"].str.contains("HFD")
        long["day"] = long["timepoint"].str.extract(r"T(\d+)").astype(int)
        long["round"] = long["day"]
        # MODEL encodes induction, sex and cage number as e.g. DM_M_11 or DM_H45.
        parts = long["MODEL"].str.extract(r"^(CTR|DM)_?([HM])")
        long["induction"] = parts[0].map({"CTR": "CONTROL", "DM": "STZ"})
        long["sex"] = parts[1].map({"H": "FEMALE", "M": "MALE"})

        idx = pd.MultiIndex.from_arrays([long["cage_id"], long["round"]])
        long["age_days"] = age_map.reindex(idx).to_numpy()
        long["has_age"] = long["age_days"].notna()

        cage_stages = long["cage_id"].map(lambda c: stages.get(c, []))
        long["cage_animals"] = long["cage_id"].map(lambda c: members.get(c, ""))
        long["n_stages_in_cage"] = cage_stages.map(len)
        long["cage_stage"] = np.where(
            long["n_stages_in_cage"] == 1,
            cage_stages.map(lambda s: s[0] if len(s) == 1 else ""),
            np.where(long["n_stages_in_cage"] > 1, "MIXED", ""),
        )
        long["cage_stage_detail"] = cage_stages.map(lambda s: ";".join(s))
        frames.append(long)

        qc[f"{kind}_cages"] = int(df["cage_id"].nunique())
        qc[f"{kind}_observations"] = int(long["value"].notna().sum())
        qc[f"{kind}_hfd_observations"] = int(long.loc[long["is_hfd"], "value"].notna().sum())
        qc[f"{kind}_hfd_cells"] = int(long["is_hfd"].sum())
        qc[f"{kind}_observations_without_age"] = int(
            (long["value"].notna() & ~long["has_age"]).sum()
        )
        qc[f"{kind}_cages_without_age"] = sorted(
            long.loc[long["value"].notna() & ~long["has_age"], "cage_id"].unique()
        )
    qc["cage_stages_assigned"] = dict(CAGE_STAGE_ASSIGNED)
    return assign_cage_stages(pd.concat(frames, ignore_index=True)), qc


_ASSAY_KEYS = {
    "insulin_ng_per_ml": "insulin",
    "tbars_nmol_per_mg": "tbars",
    "catalase_activity": "catalase",
    "adipose_mass_g": "adipose",
}


def _drop_excluded_measurements(df: pd.DataFrame, label: str, qc: dict) -> pd.DataFrame:
    """Drop the single values listed in pc.MEASUREMENT_EXCLUSIONS for one assay."""
    assay = _ASSAY_KEYS[label]
    ids = {a for (k, a) in pc.MEASUREMENT_EXCLUSIONS if k == assay}
    hit = df["ANIMAL_ID"].isin(ids)
    qc[f"{label}_excluded_by_investigator"] = sorted(df.loc[hit, "ANIMAL_ID"].unique())
    # The dropped values travel in the QC so that figures can list them.
    for r in df[hit].itertuples():
        qc.setdefault("excluded_measurements", []).append(
            {
                "ANIMAL_ID": r.ANIMAL_ID,
                "EYE": getattr(r, "EYE", ""),
                "assay": label,
                "value": getattr(r, label),
                "reason": pc.MEASUREMENT_EXCLUSIONS[(assay, r.ANIMAL_ID)],
            }
        )
    return df[~hit]


def load_tissue_assays() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The four terminal tissue assays, as an animal table and an eye table.

    Two of them are measured per EYE and two per animal:

      ADIPOSE_TISSUE.csv    visceral fat mass, one row per animal
      INSULIN1.csv          serum insulin, one row per animal
      CATALASE.csv          retinal catalase activity, one row per EYE
      TBARS.csv             retinal lipid peroxidation, one row per EYE

    That the oxidative assays are per eye is the point. The animals carrying
    them are the EOX-destination animals, and in all but two of them the
    right eye received trehalose and the left vehicle saline, so catalase and
    TBARS give a treated-against-vehicle contrast within the animal at eleven
    and twelve pairs. That is twice the number of pairs the imaging reaches
    and it is the best-powered within-animal test in the study.

    Nothing is repaired here. One catalase row is duplicated on the same eye
    of the same animal with two different values and no value for the other
    eye; the two are averaged, the animal is flagged, and the collision is
    reported by the audit.
    """
    animals: dict[str, pd.Series] = {}
    eyes = []
    qc: dict = {}

    for name, column, label in (
        ("ADIPOSE_TISSUE.csv", "ADIPOSE__IN_GRAMS", "adipose_mass_g"),
        ("INSULIN1.csv", "INSULINE", "insulin_ng_per_ml"),
    ):
        df = _tidy_ids(_read(name))
        remapped = df["ANIMAL_ID"].isin(TISSUE_ANIMAL_ALIASES)
        qc[f"{label}_animal_id_corrections"] = {
            original: TISSUE_ANIMAL_ALIASES[original] for original in df.loc[remapped, "ANIMAL_ID"]
        }
        df["ANIMAL_ID"] = df["ANIMAL_ID"].replace(TISSUE_ANIMAL_ALIASES)
        df[label] = pd.to_numeric(df[column], errors="coerce")
        if df.dropna(subset=[label]).duplicated("ANIMAL_ID").any():
            raise ValueError(f"{name}: duplicate animal after confirmed ID correction")
        df = df.dropna(subset=[label]).drop_duplicates("ANIMAL_ID")
        df = _drop_excluded_measurements(df, label, qc)
        animals[label] = df.set_index("ANIMAL_ID")[label]
        qc[f"{label}_animals"] = int(df["ANIMAL_ID"].nunique())

    for name, column, label in (
        ("CATALASE.csv", "CATALASE_AVG", "catalase_activity"),
        ("TBARS.csv", "TBARS_NMOLES_MGPROT", "tbars_nmol_per_mg"),
    ):
        df = _tidy_ids(_read(name))
        df["EYE"] = df["EYE"].astype(str).str.strip().str.upper()
        df[label] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna(subset=[label])
        df = _drop_excluded_measurements(df, label, qc)
        duplicated = df.duplicated(["ANIMAL_ID", "EYE"], keep=False)
        qc[f"{label}_duplicate_rows"] = int(duplicated.sum())
        qc[f"{label}_duplicate_keys"] = sorted(
            {f"{a}/{e}" for a, e in zip(df.loc[duplicated, "ANIMAL_ID"], df.loc[duplicated, "EYE"])}
        )
        collapsed = df.groupby(["ANIMAL_ID", "EYE"], as_index=False)[label].mean()
        collapsed["assay"] = label
        collapsed["replicate_collision"] = collapsed.set_index(["ANIMAL_ID", "EYE"]).index.isin(
            df.loc[duplicated, ["ANIMAL_ID", "EYE"]].apply(tuple, axis=1)
        )
        eyes.append(collapsed.rename(columns={label: "value"}))
        animals[label] = (
            collapsed.groupby("ANIMAL_ID")[label].mean()
            if label in collapsed
            else collapsed.groupby("ANIMAL_ID")["value"].mean()
        )
        qc[f"{label}_eyes"] = int(len(collapsed))
        qc[f"{label}_animals"] = int(collapsed["ANIMAL_ID"].nunique())

    per_animal = pd.DataFrame(animals)
    per_animal.index.name = "ANIMAL_ID"
    per_eye = pd.concat(eyes, ignore_index=True)
    return per_animal.reset_index(), per_eye, qc


# --------------------------------------------------------------------------
# Animal master
# --------------------------------------------------------------------------


def build_animal_master() -> tuple[pd.DataFrame, dict]:
    """One row per animal, with the induction-confirmation flags every figure uses."""
    bw, qc_bw = load_bodyweights()
    gb, qc_gb = load_glucose_baseline()
    long, tests, qc_tt = load_ipgtt()
    lip, qc_lip = load_lipids()

    keys = ["ANIMAL_ID", "BOX", "TREATMENT", "SEX", "GENOTYPE"]
    master = (
        pd.concat([bw[keys], gb[keys], lip[keys]], ignore_index=True)
        .drop_duplicates("ANIMAL_ID")
        .set_index("ANIMAL_ID")
    )

    peak = gb.groupby("ANIMAL_ID")["glucose_mgdl"].max()
    master["glycaemia_peak_mgdl"] = peak
    master["glycaemia_sessions"] = (
        gb.groupby("ANIMAL_ID").size().reindex(master.index).fillna(0).astype(int)
    )
    # An animal with no fasting measurement is NOT confirmed, and that is a
    # different statement from "measured and below threshold". The flag is a
    # plain boolean so that it survives a CSV round trip, and
    # `has_fasting_glycaemia` carries the distinction the flag cannot.
    master["has_fasting_glycaemia"] = master["glycaemia_sessions"] > 0
    master["confirmed_hyperglycaemic"] = (
        (peak > pc.DIABETES_THRESHOLD_MGDL)
        .reindex(master.index)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )
    confirmed = master["confirmed_hyperglycaemic"]
    master["failed_induction"] = (
        (master["TREATMENT"] == "STZ") & ~confirmed & master["has_fasting_glycaemia"]
    )
    master["control_above_threshold"] = (master["TREATMENT"] == "CONTROL") & confirmed

    master["n_weighings"] = bw.groupby("ANIMAL_ID").size()
    first = bw.sort_values("age_days").groupby("ANIMAL_ID").first()
    last = bw.sort_values("age_days").groupby("ANIMAL_ID").last()
    master["weight_first_g"] = first["body_weight_g"]
    master["weight_last_g"] = last["body_weight_g"]
    master["age_first_days"] = first["age_days"]
    master["age_last_days"] = last["age_days"]
    master["followup_days"] = last["age_days"] - first["age_days"]
    master["weight_gain_g"] = master["weight_last_g"] - master["weight_first_g"]

    # Growth rate is the ordinary least-squares slope of mass on postnatal age,
    # which uses every weighing rather than only the two endpoints.
    slopes = {}
    for animal, g in bw.groupby("ANIMAL_ID"):
        if g["age_days"].nunique() >= 3:
            slopes[animal] = float(np.polyfit(g["age_days"], g["body_weight_g"], 1)[0])
    master["growth_rate_g_per_day"] = pd.Series(slopes)

    # The animal-level value is its LAST usable test: the most advanced disease
    # state each animal reached. Earlier rounds are kept in `tests` for the
    # longitudinal panel and are never averaged into the endpoint.
    usable = tests[tests["usable"] & tests["covers_0_60"]]
    last_test = usable.sort_values("date").groupby("ANIMAL_ID").last()
    master["n_ipgtt"] = usable.groupby("ANIMAL_ID").size()
    for col in ("auc_0_60", "auci_0_60", "glucose_t0_mgdl", "glucose_peak_mgdl"):
        master[f"final_{col}"] = last_test[col]
    master["final_ipgtt_date"] = last_test["date"]

    extended = tests[tests["usable"] & tests["covers_0_120"]]
    last_ext = extended.sort_values("date").groupby("ANIMAL_ID").last()
    master["n_ipgtt_extended"] = extended.groupby("ANIMAL_ID").size()
    for col in ("auc_0_120", "auci_0_120", "glucose_t120_mgdl"):
        master[f"final_{col}"] = last_ext[col]

    for col in (
        "cholesterol_mgdl",
        "triglycerides_mgdl",
        "ldl_mgdl",
        "hdl_mgdl",
        "glycosuria_mgdl",
    ):
        master[col] = lip.set_index("ANIMAL_ID")[col]

    master = master.reset_index()
    master["group"] = master["TREATMENT"].map(pc.INDUCTION)
    master["sex"] = master["SEX"].map(pc.SEX)
    master["group_sex"] = master["group"] + " " + master["sex"]

    # The diabetes stage comes from the allocation record, not from the
    # measurement tables, and is attached here so that no figure has to read
    # DATA_BASE.csv for itself and risk a different join.
    registry, qc_reg = load_animal_registry()
    stage_cols = [
        "ANIMAL_ID",
        "stage",
        "stage_label",
        "in_stage_contrast",
        "in_diabetes_arm",
        "therapy_od",
        "therapy_oi",
        "eye_design",
        "is_contrast_pair",
        "is_symmetry_control",
        "STRAIN",
        "DESTINATION_EYES",
        "date_born",
        "date_end",
        "age_at_end_days",
    ]
    master = master.merge(registry[stage_cols], on="ANIMAL_ID", how="left")
    master["stage"] = master["stage"].fillna("UNALLOCATED")
    master["stage_label"] = master["stage_label"].fillna("Not in DATA_BASE.csv")
    master["in_stage_contrast"] = (
        master["in_stage_contrast"].astype("boolean").fillna(False).astype(bool)
    )

    qc = {
        "bodyweights": qc_bw,
        "glucose_baseline": qc_gb,
        "ipgtt": qc_tt,
        "lipids": qc_lip,
        "registry": qc_reg,
        "animals_total": int(master["ANIMAL_ID"].nunique()),
        "failed_induction": master.loc[master["failed_induction"], "ANIMAL_ID"].tolist(),
        "control_above_threshold": master.loc[
            master["control_above_threshold"], "ANIMAL_ID"
        ].tolist(),
        "stage_counts": master["stage"].value_counts().to_dict(),
        "unallocated": master.loc[master["stage"] == "UNALLOCATED", "ANIMAL_ID"].tolist(),
        "allocated_without_physiology": sorted(
            set(registry.loc[registry["in_diabetes_arm"], "ANIMAL_ID"]) - set(master["ANIMAL_ID"])
        ),
    }
    return master, qc
