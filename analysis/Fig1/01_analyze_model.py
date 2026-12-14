#!/usr/bin/env python3
"""Analyse the investigator-defined metabolic cohort and sensitivity subsets.

DM is labelled DM2. Allocation, injection treatment and glucose criteria are
separate variables. Induction tests retain both unsuccessful inductions. Sensitivity
analyses use the glucose-criterion subset and measurements before high-fat diet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import metabolic_data as md  # noqa: E402
import paper_common as pc  # noqa: E402

FIG = "Fig1"
SRC = pc.figure_dir(FIG) / "source_data"

#: The cohort the figure draws, and the sensitivity cohorts beside it: every
#: allocated animal, and the animals drawn measured only up to their cage's
#: move onto the high-fat diet.
COHORT = pc.PRIMARY_COHORT
SENSITIVITY = "glucose-criterion sensitivity"
BEFORE_HIGH_FAT = "before the high-fat diet"
#: Induction success counts eligible STZ-stage animals, so its cohorts are named apart.
INDUCTION_COHORT = "STZ stage arm"

#: The two stages with enough cages to compare. DM1 has one cage.
INTAKE_CONTRAST = ["CONTROL", "DM"]

MASS = {
    "weight_gain_g": "Total body-weight gain (g)",
    "growth_rate_g_per_day": "Growth rate (g/day)",
}
GLYCAEMIA = {
    "glycaemia_peak_mgdl": "Peak fasting glucose (mg/dL)",
    "final_auc_0_60": "IPGTT AUC 0-60 min (mg/dL x min)",
    "final_auci_0_60": "IPGTT incremental AUC 0-60 min (mg/dL x min)",
}

#: Every endpoint compared across CONTROL / DM2 / DM1. The rate endpoints sit
#: beside the raw ones because the stages differ in how long the animals lived.
STAGE_ENDPOINTS = {
    "weight_gain_g": "Total body-weight gain (g)",
    "weight_gain_per_day_g": "Weight gain per day of follow-up (g/day)",
    "growth_rate_g_per_day": "Growth rate (g/day)",
    "glycaemia_peak_mgdl": "Peak fasting glucose (mg/dL)",
    "final_auc_0_60": "IPGTT AUC 0-60 min (mg/dL x min)",
    "final_auci_0_60": "IPGTT incremental AUC 0-60 min (mg/dL x min)",
    "followup_days": "Follow-up (days)",
    "age_at_end_days": "Age at termination (days)",
}


def family(
    data: pd.DataFrame,
    endpoints: dict,
    group: str,
    name: str,
    cohort: str = "as assigned",
    restrict: dict | None = None,
):
    """Descriptives, ANOVA and Holm/BH-adjusted contrasts for one family."""
    data = data[~data["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)]
    descriptives, anovas, pairwise = [], [], []
    for endpoint, label in endpoints.items():
        sub = data
        if restrict and endpoint in restrict:
            sub = data[restrict[endpoint](data)]
        d = pc.describe_groups(sub, endpoint, "group_sex")
        d.insert(0, "family", name)
        d.insert(1, "endpoint", endpoint)
        d.insert(2, "endpoint_label", label)
        d.insert(3, "cohort", cohort)
        descriptives.append(d)

        table = pc.two_way_anova(sub, endpoint, group, "sex")
        if not table.empty:
            table.insert(0, "family", name)
            table.insert(1, "endpoint", endpoint)
            table.insert(2, "cohort", cohort)
            anovas.append(table)

        for stratum, chunk in (
            ("Females", sub[sub["sex"] == "Female"]),
            ("Males", sub[sub["sex"] == "Male"]),
            ("Both sexes", sub),
        ):
            pw = pc.pairwise_table(
                chunk, endpoint, group, order=["Control", "STZ"], endpoint=endpoint, stratum=stratum
            )
            if not pw.empty:
                pw["family"] = name
                pw["endpoint_label"] = label
                pw["cohort"] = cohort
                pairwise.append(pw)

    pw = pd.concat(pairwise, ignore_index=True) if pairwise else pd.DataFrame()
    if not pw.empty:
        # Holm runs inside the two within-sex contrasts of one endpoint; the
        # pooled row re-uses the same animals and is a descriptive summary.
        pw["multiplicity_family"] = np.where(
            pw["stratum"] == "Both sexes",
            "pooled summary (not in Holm family)",
            "within-sex Control vs STZ",
        )
        pw["p_holm"] = np.nan
        pw["p_bh_within_family"] = np.nan
        inner = pw["stratum"] != "Both sexes"
        for key, idx in pw[inner].groupby(["cohort", "endpoint"]).groups.items():
            pw.loc[idx, "p_holm"] = pc.holm(pw.loc[idx, "p"].to_numpy())
        for key, idx in pw[inner].groupby("cohort").groups.items():
            pw.loc[idx, "p_bh_within_family"] = pc.benjamini_hochberg(pw.loc[idx, "p"].to_numpy())
        pw = pc.with_p_columns(pw, adjusted="p_holm")
    return (
        pd.concat(descriptives, ignore_index=True),
        pd.concat(anovas, ignore_index=True) if anovas else pd.DataFrame(),
        pw,
    )


def stage_family(
    animals: pd.DataFrame, endpoints: dict, *, restrict: dict | None = None, cohort: str = COHORT
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kruskal-Wallis omnibus and Holm-adjusted contrasts across the stages.

    The grouping is DIABETES_STAGE from DATA_BASE.csv, restricted to the three
    recorded stages. STZ2m is a high-fat mixed model and is described separately
    by `stage_descriptives`, never pooled in here. The caller decides which
    animals enter: the cohort the figure draws, or every allocated animal for
    the sensitivity analysis.
    """
    data = animals[
        animals["stage"].isin(pc.STAGE_ORDER) & ~animals["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)
    ]
    omnibus, pairwise = [], []
    for endpoint, label in endpoints.items():
        sub = data
        if restrict and endpoint in restrict:
            sub = data[restrict[endpoint](data)]
        groups = [sub.loc[sub["stage"] == s, endpoint].dropna().to_numpy() for s in pc.STAGE_ORDER]
        k = pc.kruskal(groups)
        omnibus.append(
            {
                "endpoint": endpoint,
                "endpoint_label": label,
                "cohort": cohort,
                "test": "Kruskal-Wallis",
                "method": "chi-square approximation",
                "H": k["H"],
                "p": k["p"],
                "k_groups": k["k"],
                "n_total": k["n_total"],
                **{f"n_{s}": int(np.isfinite(g).sum()) for s, g in zip(pc.STAGE_ORDER, groups)},
            }
        )
        pw = pc.pairwise_table(
            sub, endpoint, "stage", order=pc.STAGE_ORDER, endpoint=endpoint, stratum="all animals"
        )
        if not pw.empty:
            pw["endpoint_label"] = label
            pw["cohort"] = cohort
            pw["family"] = "stage"
            pairwise.append(pw)
    omnibus = pd.DataFrame(omnibus)
    if not omnibus.empty:
        omnibus["p_bh_across_endpoints"] = pc.benjamini_hochberg(omnibus["p"].to_numpy())
    pw = pd.concat(pairwise, ignore_index=True) if pairwise else pd.DataFrame()
    if not pw.empty:
        # Holm closes over the three pairwise contrasts of ONE endpoint;
        # Benjamini-Hochberg runs across the endpoints, which are correlated
        # measurements of the same animals.
        pw["multiplicity_family"] = "three stage contrasts of one endpoint"
        pw["p_bh_across_endpoints"] = pc.benjamini_hochberg(pw["p"].to_numpy())
        pw = pc.with_p_columns(pw, adjusted="p_holm")
    if not omnibus.empty:
        omnibus = pc.with_p_columns(omnibus, adjusted="p_bh_across_endpoints")
    return omnibus, pw


def figure_cohort(animals: pd.DataFrame) -> pd.DataFrame:
    """Every animal with physiology, whether Figure 1 draws it, and why not.

    An animal is drawn when it carries one of the three recorded stages and
    meets the 250 mg/dL criterion for that stage. The reason column names the
    rule that removed each of the others, so the exclusion can be audited one
    animal at a time.
    """
    out = animals[["animal_id", "box", "group", "sex", "stage", "glycaemia_peak_mgdl"]].copy()
    out["stage_label"] = out["stage"].map(pc.STAGE_LABELS).fillna(out["stage"])
    out["meets_stage_criterion"] = pc.meets_stage_criterion(
        out["stage"], out["glycaemia_peak_mgdl"]
    )
    measured = animals[["n_weighings", "glycaemia_sessions", "n_ipgtt"]].fillna(0).gt(0).any(axis=1)
    out["has_metabolic_measurements"] = measured
    out["in_figure_1"] = (
        out["stage"].isin(pc.STAGE_ORDER) & measured & ~out["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)
    )
    out["cohort_rule"] = pc.PRIMARY_COHORT

    def reason(r) -> str:
        if r["in_figure_1"]:
            return ""
        if r["animal_id"] in pc.ANIMAL_EXCLUSIONS:
            return pc.ANIMAL_EXCLUSIONS[r["animal_id"]]
        if r["stage"] in pc.STAGE_EXCLUDED:
            return "STZ2m, a high-fat mixed type 2 model"
        if r["stage"] not in pc.STAGE_ORDER:
            return "no diabetes stage in DATA_BASE.csv"
        if not r["has_metabolic_measurements"]:
            return "assay-only control; no weight, fasting-glucose or IPGTT measurements"
        if r["stage"] == "CONTROL":
            return "control above 250 mg/dL"
        return f"{r['stage_label']} animal never above 250 mg/dL"

    out["exclusion_reason"] = out.apply(reason, axis=1)
    return out


def stage_descriptives(
    animals: pd.DataFrame, cohort: pd.DataFrame, endpoints: dict
) -> pd.DataFrame:
    """n, centre and spread for every stage, drawn and excluded side by side.

    The excluded animals, STZ2m among them, are described so that a reader can
    see what was left out and judge the exclusion, which a figure that simply
    omits them cannot show. They are described in their own rows and never
    pooled with the animals the figure draws.
    """
    drawn = set(cohort.loc[cohort["in_figure_1"], "animal_id"])
    frames = []
    for endpoint, label in endpoints.items():
        for name, subset in (
            ("drawn in Figure 1", animals["animal_id"].isin(drawn)),
            (
                "excluded",
                ~animals["animal_id"].isin(drawn)
                & animals["stage"].isin(pc.STAGE_ORDER + pc.STAGE_EXCLUDED),
            ),
        ):
            d = pc.describe_groups(animals[subset], endpoint, "stage")
            if d.empty:
                continue
            d.insert(0, "family", "stage")
            d.insert(1, "endpoint", endpoint)
            d.insert(2, "endpoint_label", label)
            d.insert(3, "cohort", name)
            d.insert(5, "stage_label", d["stage"].map(pc.STAGE_LABELS))
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def high_fat_limits(intake: pd.DataFrame) -> pd.Series:
    """For every cage that moved onto the high-fat diet, the last day it is
    known to have been on standard chow.

    The record does not say on which day between two rounds the food changed,
    so the limit is the date of the cage's last intake round before high-fat
    food first appears in it. Food decides, as the record of what a cage ate:
    5B's two late high-fat water rounds have no high-fat food round beside
    them.
    """
    food = intake[intake["kind"] == "food"]
    first = (
        food[pc.as_bool(food["is_hfd"]) & food["value"].notna()].groupby("cage_id")["round"].min()
    )
    dated = food.dropna(subset=["date"])
    limits = {}
    for cage, first_round in first.items():
        before = dated[(dated["cage_id"] == cage) & (dated["round"] < first_round)]
        limits[cage] = pd.to_datetime(before["date"]).max() if len(before) else pd.NaT
    return pd.Series(limits, name="chow_until", dtype="datetime64[ns]")


def before_high_fat(
    animals: pd.DataFrame,
    weights: pd.DataFrame,
    glycaemia: pd.DataFrame,
    tests: pd.DataFrame,
    limits: pd.Series,
) -> pd.DataFrame:
    """Every animal's endpoints from what was measured before its cage moved
    onto the high-fat diet.

    Each is computed as stage 00 computes it from the whole record (the first
    and last weighing, the least-squares slope of mass on age, the peak
    fasting glucose, the last usable IPGTT over 0-60 min), so an animal whose
    cage never moved gets back exactly its value in Figure_1_animal_values.csv,
    and the function checks that it does.
    """
    out = animals[["animal_id", "box", "group", "sex", "stage", "age_at_end_days"]].copy()
    out["chow_until"] = out["box"].map(limits)
    for animal, cage in md.HFD_DIET_OVERRIDES.items():
        out.loc[out["animal_id"] == animal, "chow_until"] = (
            limits.get(cage, pd.NaT) if cage else pd.NaT
        )
    limit = dict(zip(out["animal_id"], out["chow_until"]))

    def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        lim = df["animal_id"].map(limit)
        keep = lim.isna() | (pd.to_datetime(df["date"]) <= lim)
        return df[keep], df[~keep].groupby("animal_id").size()

    w, w_after = split(weights)
    g, g_after = split(glycaemia)
    t, t_after = split(tests[pc.as_bool(tests["usable"]) & pc.as_bool(tests["covers_0_60"])])
    ids = out["animal_id"]
    for column, after in (
        ("weighings_after", w_after),
        ("glycaemia_after", g_after),
        ("ipgtt_after", t_after),
    ):
        out[column] = ids.map(after).fillna(0).astype(int)

    by_age = w.sort_values("age_days").groupby("animal_id")
    first, last = by_age.first(), by_age.last()
    # Empty, not zero, for an animal never weighed, as in stage 00.
    out["n_weighings"] = ids.map(w.groupby("animal_id").size())
    out["weight_first_g"] = ids.map(first["body_weight_g"])
    out["weight_last_g"] = ids.map(last["body_weight_g"])
    out["followup_days"] = ids.map(last["age_days"] - first["age_days"])
    out["weight_gain_g"] = out["weight_last_g"] - out["weight_first_g"]
    out["weight_gain_per_day_g"] = out["weight_gain_g"] / out["followup_days"].replace(0, np.nan)
    slopes = {
        animal: float(np.polyfit(sub["age_days"], sub["body_weight_g"], 1)[0])
        for animal, sub in w.groupby("animal_id")
        if sub["age_days"].nunique() >= 3
    }
    out["growth_rate_g_per_day"] = ids.map(slopes)
    out["usable_growth_curve"] = out["n_weighings"] >= 5

    out["glycaemia_peak_mgdl"] = ids.map(g.groupby("animal_id")["glucose_mgdl"].max())
    out["confirmed_hyperglycaemic"] = out["glycaemia_peak_mgdl"] > pc.DIABETES_THRESHOLD_MGDL
    out["meets_stage_criterion"] = pc.meets_stage_criterion(
        out["stage"], out["glycaemia_peak_mgdl"]
    )

    final = t.assign(date=pd.to_datetime(t["date"])).sort_values("date").groupby("animal_id").last()
    out["final_auc_0_60"] = ids.map(final["auc_0_60"])
    out["final_auci_0_60"] = ids.map(final["auci_0_60"])

    # An animal whose cage never moved keeps every measurement, so it must
    # come back with its stage-00 value; anything else is a definition that
    # has drifted from stage 00, not a diet effect.
    unmoved = out["chow_until"].isna().to_numpy()
    for column in (
        "n_weighings",
        "followup_days",
        "weight_gain_g",
        "weight_gain_per_day_g",
        "growth_rate_g_per_day",
        "glycaemia_peak_mgdl",
        "final_auc_0_60",
        "final_auci_0_60",
    ):
        mine = out.loc[unmoved, column].to_numpy(dtype=float)
        theirs = animals.loc[unmoved, column].to_numpy(dtype=float)
        if not np.allclose(mine, theirs, equal_nan=True):
            raise ValueError(
                f"before_high_fat: {column} differs from stage 00 "
                "for animals whose cage never moved"
            )
    return out


def intake_cages(intake: pd.DataFrame) -> pd.DataFrame:
    """One row per intake cage: its animals, its stage, and whether it is used.

    The value of a cage is its mean daily intake over the standard-chow rounds
    that can be placed on the age axis, which is exactly what the intake curves
    draw; the high-fat rounds are a different diet. Each cage that is left out
    carries the rule that removed it.
    """
    intake = md.assign_cage_stages(intake)
    curve = intake[pc.as_bool(intake["in_age_curve"])]
    first = (
        intake.sort_values("round")
        .groupby("cage_id")[
            ["MODEL", "cage_animals", "cage_stage_detail", "cage_stage", "cage_stage_source"]
        ]
        .first()
    )
    first["cage_stage"] = first["cage_stage"].fillna("")
    out = first.reset_index()
    for kind in ("food", "water"):
        sub = curve[curve["kind"] == kind].groupby("cage_id")["value"]
        out[f"{kind}_mean"] = out["cage_id"].map(sub.mean())
        out[f"{kind}_rounds"] = out["cage_id"].map(sub.count()).fillna(0).astype(int)
    ages = curve.groupby("cage_id")["age_days"]
    out["age_first_days"] = out["cage_id"].map(ages.min())
    out["age_last_days"] = out["cage_id"].map(ages.max())
    out["stage_label"] = (
        out["cage_stage"]
        .map(pc.STAGE_LABELS)
        .fillna(out["cage_stage"].replace({"MIXED": "Mixed cage", "": "Unallocated cage"}))
    )

    has_curve = (out["food_rounds"] + out["water_rounds"]) > 0
    out["drawn"] = out["cage_stage"].isin(pc.STAGE_ORDER) & has_curve
    n_cages = out[out["drawn"]].groupby("cage_stage").size()
    out["in_contrast"] = (
        out["drawn"]
        & out["cage_stage"].isin(INTAKE_CONTRAST)
        & out["cage_stage"].map(n_cages).ge(3)
    )

    def reason(r) -> str:
        if r["in_contrast"]:
            return ""
        if r["drawn"]:
            return (
                f"the only {r['stage_label']} cage: drawn, not tested"
                if n_cages.get(r["cage_stage"], 0) == 1
                else f"fewer than three {r['stage_label']} cages: drawn, not tested"
            )
        if r["cage_stage"] in pc.STAGE_EXCLUDED:
            return "STZ2m cage, a high-fat mixed type 2 model"
        if r["cage_stage"] == "MIXED":
            held = " and ".join(
                pc.STAGE_TICKS.get(x, x) for x in str(r["cage_stage_detail"]).split(";")
            )
            return f"holds {held} animals and was not assigned one stage"
        if r["cage_stage"] == "":
            return "no animal of this cage is allocated in DATA_BASE.csv"
        return "no standard-chow round on the age axis"

    out["reason"] = out.apply(reason, axis=1)
    return out.sort_values(
        ["in_contrast", "drawn", "cage_stage", "cage_id"], ascending=[False, False, True, True]
    )


def intake_contrast(cages: pd.DataFrame) -> pd.DataFrame:
    """Control against DM2, cage against cage, standard chow only.

    One value per cage: the mean of that cage's own rounds. Averaging the
    rounds first is what keeps the unit a cage; testing the rounds themselves
    would treat twenty measurements of one cage as twenty cages. Holm runs
    across food and water.
    """
    tested = cages[pc.as_bool(cages["in_contrast"])]
    rows = []
    for kind, unit in (("food", "g/mouse/day"), ("water", "mL/mouse/day")):
        pw = pc.pairwise_table(
            tested,
            f"{kind}_mean",
            "cage_stage",
            order=INTAKE_CONTRAST,
            endpoint=f"{kind}_intake",
            stratum="cage level, standard chow",
        )
        if pw.empty:
            continue
        pw["unit"] = unit
        pw["family"] = "intake by stage"
        pw["cages"] = ";".join(
            f"{pc.STAGE_TICKS[s]} "
            + ",".join(sorted(tested.loc[tested["cage_stage"] == s, "cage_id"]))
            for s in INTAKE_CONTRAST
        )
        rows.append(pw)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["p_holm"] = pc.holm(out["p"].to_numpy())
        out["family_size"] = len(out)
        out["multiplicity_family"] = "Holm across food and water"
        out = pc.with_p_columns(out, adjusted="p_holm")
    return out


def contingency(index: pd.Series, flag: pd.Series) -> np.ndarray:
    """2 x 2 counts. A list of booleans indexes a frame as a mask, not columns,
    so a crosstab of a boolean flag must be relabelled before use."""
    table = pd.crosstab(index, flag.astype(bool)).rename(columns={False: "below", True: "above"})
    for column in ("below", "above"):
        if column not in table.columns:
            table[column] = 0
    return table[["below", "above"]].to_numpy()


def induction_tests(animals: pd.DataFrame, cohort: str = INDUCTION_COHORT) -> pd.DataFrame:
    """Induction outcome, on the eligible STZ stage arm only.

    The STZ2m animals had another protocol, low-dose streptozotocin on a
    high-fat diet, and staying below the criterion is what that model does;
    counting them as failed inductions would compare two experiments. 2B4
    and 4B1 are excluded from every other analysis but enter here as the
    failed inductions they are (pc.INDUCTION_FAILURES). Holm runs within one
    cohort.
    """
    rows = []
    kept = ~animals["animal_id"].isin(pc.ANIMAL_EXCLUSIONS) | animals["animal_id"].isin(
        pc.INDUCTION_FAILURES
    )
    arm = animals[
        animals["stage"].isin(pc.STAGE_ORDER) & animals["glycaemia_peak_mgdl"].notna() & kept
    ]
    stz = arm[arm["group"] == "STZ"]
    counts = contingency(stz["sex"], stz["confirmed_hyperglycaemic"])
    odds, p = stats.fisher_exact(counts)
    rows.append(
        {
            "test": "Fisher exact, two-sided",
            "question": "STZ induction success differs between sexes "
            "(neonatal STZ protocol: STZ-treated, stage DM2 or DM1)",
            "group_a": f"STZ females {counts[0][1]}/{counts[0].sum()} confirmed",
            "group_b": f"STZ males {counts[1][1]}/{counts[1].sum()} confirmed",
            "odds_ratio": float(odds),
            "p": float(p),
        }
    )
    c = contingency(arm["group"], arm["confirmed_hyperglycaemic"])
    odds, p = stats.fisher_exact(c)
    rows.append(
        {
            "test": "Fisher exact, two-sided",
            "question": "Crossing 250 mg/dL is associated with STZ assignment "
            "(neonatal STZ protocol)",
            "group_a": f"Control {c[0][1]}/{c[0].sum()} above threshold",
            "group_b": f"STZ {c[1][1]}/{c[1].sum()} above threshold",
            "odds_ratio": float(odds),
            "p": float(p),
        }
    )
    out = pd.DataFrame(rows)
    out.insert(0, "cohort", cohort)
    out["p_holm"] = pc.holm(out["p"].to_numpy())
    return pc.with_p_columns(out, adjusted="p_holm")


def baseline_by_round(baseline: pd.DataFrame) -> pd.DataFrame:
    baseline = baseline[~baseline["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)]
    rows = [
        pc.pairwise_table(
            sub,
            "glucose_mgdl",
            "group",
            order=["Control", "STZ"],
            endpoint="fasting_glucose",
            stratum=rnd,
        )
        for rnd, sub in baseline.groupby("round_label")
    ]
    out = pd.concat(rows, ignore_index=True)
    out["p_holm"] = pc.holm(out["p"].to_numpy())
    out["multiplicity_family"] = "Control vs STZ across assessment rounds"
    return pc.with_p_columns(out, adjusted="p_holm")


def baseline_by_round_stage(
    baseline: pd.DataFrame, drawn: set, cohort: str = COHORT
) -> pd.DataFrame:
    """Fasting glycaemia across the stages, within each assessment round.

    `baseline` already carries the stage from stage 00, so nothing is re-joined
    here: a second merge against DATA_BASE.csv is exactly how two parts of a
    paper end up with different cohorts. Only the animals the figure draws
    enter.
    """
    merged = baseline[baseline["stage"].isin(pc.STAGE_ORDER) & baseline["animal_id"].isin(drawn)]
    rows = [
        pc.pairwise_table(
            sub,
            "glucose_mgdl",
            "stage",
            order=pc.STAGE_ORDER,
            endpoint="fasting_glucose_by_stage",
            stratum=rnd,
        )
        for rnd, sub in merged.groupby("round_label")
    ]
    out = pd.concat([r for r in rows if not r.empty], ignore_index=True)
    out.insert(0, "cohort", cohort)
    for rnd, idx in out.groupby("stratum").groups.items():
        out.loc[idx, "p_holm"] = pc.holm(out.loc[idx, "p"].to_numpy())
    out["multiplicity_family"] = "three stage contrasts within one round"
    return pc.with_p_columns(out, adjusted="p_holm")


def main() -> int:
    animals = pd.read_csv(SRC / "Figure_1_animal_values.csv")
    baseline = pd.read_csv(SRC / "Figure_1_glycaemia_long.csv")
    weights = pd.read_csv(SRC / "Figure_1_bodyweight_long.csv")
    ipgtt_tests = pd.read_csv(SRC / "Figure_1_ipgtt_tests.csv")
    cages = pd.read_csv(SRC / "Figure_1_intake_cage_values.csv")
    intake_long = pd.read_csv(SRC / "Figure_1_intake_long.csv")

    d_mass, a_mass, p_mass = family(
        animals,
        MASS,
        "group",
        "mass",
        restrict={"growth_rate_g_per_day": lambda d: d["usable_growth_curve"]},
    )

    d_gly, a_gly, p_gly = family(animals, GLYCAEMIA, "group", "glycaemia")
    confirmed = animals[
        ~pc.as_bool(animals["failed_induction"]) & ~pc.as_bool(animals["control_above_threshold"])
    ]
    _, _, p_gly_conf = family(confirmed, GLYCAEMIA, "group", "glycaemia", cohort="confirmed only")

    intake_rows, d_intake = [], []
    for kind, sub in cages[cages["window"] == "baseline"].groupby("kind"):
        d = pc.describe_groups(sub, "mean", "group_sex")
        d.insert(0, "family", "intake")
        d.insert(1, "endpoint", f"{kind}_baseline")
        d.insert(2, "cohort", "cage level")
        d_intake.append(d)
        for stratum, chunk in (
            ("Females", sub[sub["sex_label"] == "Female"]),
            ("Males", sub[sub["sex_label"] == "Male"]),
            ("Both sexes", sub),
        ):
            pw = pc.pairwise_table(
                chunk,
                "mean",
                "group",
                order=["Control", "STZ"],
                endpoint=f"{kind}_baseline",
                stratum=stratum,
            )
            if not pw.empty:
                pw["family"] = "intake"
                pw["kind"] = kind
                pw["unit"] = sub["unit"].iloc[0]
                pw["cohort"] = "cage level"
                intake_rows.append(pw)
    p_intake = pd.concat(intake_rows, ignore_index=True)
    inner = p_intake["stratum"] != "Both sexes"
    p_intake["p_holm"] = np.nan
    for endpoint, idx in p_intake[inner].groupby("endpoint").groups.items():
        p_intake.loc[idx, "p_holm"] = pc.holm(p_intake.loc[idx, "p"].to_numpy())
    p_intake["p_bh_within_family"] = np.nan
    p_intake.loc[inner, "p_bh_within_family"] = pc.benjamini_hochberg(
        p_intake.loc[inner, "p"].to_numpy()
    )
    p_intake["multiplicity_family"] = np.where(
        inner, "within-sex Control vs STZ per kind", "pooled summary (not in Holm family)"
    )
    p_intake = pc.with_p_columns(p_intake, adjusted="p_holm")

    descriptives = pd.concat([d_mass, d_gly] + d_intake, ignore_index=True)
    anova = pd.concat([t for t in (a_mass, a_gly) if not t.empty], ignore_index=True)
    statistics = pd.concat([p_mass, p_gly, p_gly_conf, p_intake], ignore_index=True)

    # --- the stage contrast: CONTROL vs DM2 vs DM1, on the animals drawn ---
    cohort = figure_cohort(animals)
    drawn_ids = set(cohort.loc[cohort["in_figure_1"], "animal_id"])
    drawn = animals[animals["animal_id"].isin(drawn_ids)]
    growth = {"growth_rate_g_per_day": lambda d: d["usable_growth_curve"]}
    stage_omnibus, stage_pairs = stage_family(
        drawn, STAGE_ENDPOINTS, restrict=growth, cohort=COHORT
    )
    criterion_subset = drawn[pc.meets_stage_criterion(drawn["stage"], drawn["glycaemia_peak_mgdl"])]
    sens_omnibus, sens_pairs = stage_family(
        criterion_subset, STAGE_ENDPOINTS, restrict=growth, cohort=SENSITIVITY
    )
    # The same animals, measured only up to their cage's move onto the
    # high-fat diet.
    limits = high_fat_limits(intake_long)
    before = before_high_fat(animals, weights, baseline, ipgtt_tests, limits)
    before.insert(5, "in_figure_1", before["animal_id"].isin(drawn_ids))
    before_omnibus, before_pairs = stage_family(
        before[before["in_figure_1"]], STAGE_ENDPOINTS, restrict=growth, cohort=BEFORE_HIGH_FAT
    )
    chow_until = dict(zip(before["animal_id"], before["chow_until"]))
    baseline_before = baseline[
        baseline["animal_id"].map(chow_until).isna()
        | (pd.to_datetime(baseline["date"]) <= baseline["animal_id"].map(chow_until))
    ]
    stage_desc = stage_descriptives(animals, cohort, STAGE_ENDPOINTS)
    cage_table = intake_cages(intake_long)
    intake_stats = intake_contrast(cage_table)

    out = cohort[~cohort["in_figure_1"]]
    exclusion = (
        out.groupby("exclusion_reason")["animal_id"]
        .agg(n_animals="size", animals=lambda s: ";".join(sorted(s)))
        .reset_index()
        .rename(columns={"exclusion_reason": "reason"})
    )
    exclusion["where_reported"] = (
        "Excluded from primary comparisons. See Figure_1_cohort.csv for eligibility."
    )
    failures = (
        exclusion["animals"]
        .str.split(";")
        .apply(lambda ids: bool(set(ids) & pc.INDUCTION_FAILURES))
    )
    exclusion.loc[failures, "where_reported"] = (
        "Included in Figure 1I and induction tests only. Cage averages retain all occupants."
    )

    written = [
        pc.save_table(descriptives, SRC / "Figure_1_descriptives.csv"),
        pc.save_table(statistics, SRC / "Figure_1_statistics.csv"),
        pc.save_table(
            pd.concat(
                [induction_tests(animals), induction_tests(before, BEFORE_HIGH_FAT)],
                ignore_index=True,
            ),
            SRC / "Figure_1_induction_tests.csv",
        ),
        pc.save_table(baseline_by_round(baseline), SRC / "Figure_1_baseline_by_round.csv"),
        pc.save_table(
            pd.concat(
                [
                    baseline_by_round_stage(baseline, drawn_ids),
                    baseline_by_round_stage(baseline_before, drawn_ids, BEFORE_HIGH_FAT),
                ],
                ignore_index=True,
            ),
            SRC / "Figure_1_baseline_by_round_stage.csv",
        ),
        pc.save_table(cohort, SRC / "Figure_1_cohort.csv"),
        pc.save_table(before, SRC / "Figure_1_before_high_fat.csv"),
        pc.save_table(stage_desc, SRC / "Figure_1_stage_descriptives.csv"),
        pc.save_table(
            pd.concat([stage_omnibus, sens_omnibus, before_omnibus], ignore_index=True),
            SRC / "Figure_1_stage_omnibus.csv",
        ),
        pc.save_table(
            pd.concat([stage_pairs, sens_pairs, before_pairs], ignore_index=True),
            SRC / "Figure_1_stage_statistics.csv",
        ),
        pc.save_table(cage_table, SRC / "Figure_1_intake_cages.csv"),
        pc.save_table(intake_stats, SRC / "Figure_1_intake_statistics.csv"),
        pc.save_table(exclusion, SRC / "Figure_1_stage_exclusion.csv"),
    ]
    if not anova.empty:
        written.append(pc.save_table(anova, SRC / "Figure_1_anova.csv"))
    pc.write_receipt(
        FIG,
        __file__,
        inputs={"source_data": str(SRC)},
        outputs=written,
        notes={
            "cohort": COHORT,
            "excluded_animals": exclusion.set_index("reason")["animals"].to_dict(),
            "cage_stages_assigned": md.CAGE_STAGE_ASSIGNED,
            "on_standard_chow_until": {
                cage: day.strftime("%Y-%m-%d") for cage, day in limits.dropna().items()
            },
        },
    )

    pd.set_option("display.width", 230)
    show = statistics[statistics["cohort"].isin(["as assigned", "cage level"])]
    print(
        show[
            [
                "family",
                "endpoint",
                "stratum",
                "n1",
                "n2",
                "median1",
                "median2",
                "raw_p",
                "adjusted_p",
                "p_bh_within_family",
                "cliffs_delta",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n### induction outcome, neonatal STZ protocol")
    print(induction_tests(animals).to_string(index=False))
    print("\n### excluded from the figure")
    print(exclusion[["reason", "n_animals", "animals"]].to_string(index=False))
    print(f"\n### stage omnibus, Control vs DM2 vs DM1, cohort '{COHORT}'")
    print(
        stage_omnibus[["endpoint", "n_CONTROL", "n_DM", "n_DM1", "H", "raw_p", "adjusted_p"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n### stage contrasts")
    print(
        stage_pairs[
            [
                "endpoint",
                "group1",
                "group2",
                "n1",
                "n2",
                "median1",
                "median2",
                "raw_p",
                "adjusted_p",
                "cliffs_delta",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n### intake cages")
    print(
        cage_table[
            [
                "cage_id",
                "MODEL",
                "cage_stage",
                "cage_stage_source",
                "food_mean",
                "water_mean",
                "in_contrast",
                "reason",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print("\n### intake, Control vs DM2, cage level")
    print(
        intake_stats[["endpoint", "n1", "n2", "median1", "median2", "raw_p", "adjusted_p", "cages"]]
        .round(4)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
