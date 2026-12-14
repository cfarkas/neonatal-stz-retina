#!/usr/bin/env python3
"""Figure 2, stage 01: the diabetic retina against the control retina, by layer.

Use the saline eye of each of six animals. Pool DM1 and DM2 for marker
comparisons, and retain separate groups for the thickness omnibus. Complete
maps are required for profiles and thickness. 4A3 has a partial reviewer
map for GLUT1. The reviewer excluded the GLUT8 section of 5B2. The GLUT8
section of 2A1 was acquired at a different laser setting. Report individual
animals and exact tests as descriptive summaries.

Outputs
-------
  source_data/Figure_2_stage_layer_values.csv     animal x endpoint x layer
  source_data/Figure_2_stage_section_values.csv   animal x whole-section endpoint
  source_data/Figure_2_stage_profiles.csv         animal x marker x laminar bin (share)
  source_data/Figure_2_stage_statistics.csv       Control vs diabetic, every endpoint
  source_data/Figure_2_stage_summary.csv          stage means and % of Control
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402

FIG = "Fig2"
DIR = pc.figure_dir(FIG)
SRC = DIR / "source_data"
STAGES = ["CONTROL", "DM1", "DM"]
DIABETIC = ["DM1", "DM"]
PANEL_TRANSPORTER = {"GLUT1_ATP_GFAP": "glut1", "GLUT8_ATP_GFAP": "glut8"}

#: Layer endpoints: (column in the stage 00 table, layers it is defined in).
LAYER_ENDPOINTS = {
    "thickness_um": pc.RETINAL_LAYERS,
    "nuclear_density_per_mm2": pc.NUCLEAR_LAYERS,
    "gfap_area_fraction": pc.RETINAL_LAYERS,
    "atpase_area_fraction": pc.RETINAL_LAYERS,
    "glut1_area_fraction": pc.RETINAL_LAYERS,
    "glut8_area_fraction": pc.RETINAL_LAYERS,
}

#: Whole-section endpoints. Only thickness requires a complete map.
SECTION_ENDPOINTS = {
    "retinal_thickness_um": "map_retinal_thickness_um",
    "gfap_area_fraction": "gfap_area_fraction_section",
    "gfap_mean_intensity": "gfap_mean_intensity_section",
    "atpase_area_fraction": "atpase_area_fraction_section",
    "atpase_mean_intensity": "atpase_mean_intensity_section",
}
PROFILE_MARKERS = {
    "gfap": "gfap_integrated",
    "atpase": "atpase_integrated",
    "transporter": "transporter_integrated",
    "dapi": "dapi_integrated",
}


def complete_maps() -> set:
    """Sections whose layer map covers all five layers; a partial map gives partial layers."""
    s = pd.read_csv(SRC / "Figure_2_laminar_sections.csv")
    return set(s.loc[pc.as_bool(s["map_complete"]), "idname"])


def vehicle(frame: pd.DataFrame) -> pd.DataFrame:
    keep = (frame["therapy"] == "vehicle_saline") & frame["stage"].isin(STAGES)
    keep &= ~frame["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)
    return frame[keep].copy()


def layer_values() -> pd.DataFrame:
    layers = vehicle(pd.read_csv(SRC / "Figure_2_layer_values.csv"))
    layers = layers[
        layers["layer_map_source"].isin(["reviewer", "machine"])
        & layers["idname"].isin(complete_maps())
    ]
    for panel, name in PANEL_TRANSPORTER.items():
        layers.loc[layers["panel"] == panel, f"{name}_area_fraction"] = layers.loc[
            layers["panel"] == panel, "transporter_area_fraction"
        ]
    keys = ["animal_id", "stage", "panel", "layer"]
    cols = list(LAYER_ENDPOINTS)
    per_panel = layers.groupby(keys)[cols].mean().reset_index()
    maps = layers.groupby(["animal_id", "panel"])["layer_map_source"].agg(
        lambda s: ";".join(sorted(set(s)))
    )
    rows = []
    for endpoint, valid in LAYER_ENDPOINTS.items():
        sub = per_panel[per_panel["layer"].isin(valid)].dropna(subset=[endpoint])
        # A shared marker averages the two panels; a transporter has only its own.
        agg = (
            sub.groupby(["animal_id", "stage", "layer"])
            .agg(value=(endpoint, "mean"), panels=("panel", lambda s: ";".join(sorted(s))))
            .reset_index()
        )
        agg["endpoint"] = endpoint
        agg["layer_maps"] = [
            ";".join(sorted({maps.get((a, p), "") for p in ps.split(";")}))
            for a, ps in zip(agg["animal_id"], agg["panels"])
        ]
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def section_values() -> pd.DataFrame:
    s = vehicle(pd.read_csv(SRC / "Figure_2_laminar_sections.csv"))
    rows = []
    for endpoint, column in SECTION_ENDPOINTS.items():
        sub = s.dropna(subset=[column])
        if endpoint == "retinal_thickness_um":
            sub = sub[pc.as_bool(sub["map_complete"])]
        agg = (
            sub.groupby(["animal_id", "stage"])
            .agg(value=(column, "mean"), sections=("idname", lambda x: ";".join(sorted(x))))
            .reset_index()
        )
        agg["endpoint"] = endpoint
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def profiles() -> pd.DataFrame:
    p = vehicle(pd.read_csv(SRC / "Figure_2_laminar_profiles.csv"))
    p = p[p["layer_map_source"].isin(["reviewer", "machine"]) & p["idname"].isin(complete_maps())]
    rows = []
    for marker, column in PROFILE_MARKERS.items():
        q = p[["idname", "animal_id", "stage", "panel", "laminar_position", "layer", column]].copy()
        q["share"] = q[column] / q.groupby("idname")[column].transform("sum")
        if marker == "transporter":
            q["marker"] = q["panel"].map(PANEL_TRANSPORTER)
        else:
            q["marker"] = marker
        rows.append(
            q.groupby(
                ["animal_id", "stage", "marker", "laminar_position", "layer"], as_index=False
            )["share"].mean()
        )
    out = pd.concat(rows, ignore_index=True)
    # Each section's shares sum to one; their mean does too unless a bin is
    # missing somewhere, so renormalise per animal and marker.
    out["share"] /= out.groupby(["animal_id", "marker"])["share"].transform("sum")
    return out


def outside_gcl(prof: pd.DataFrame) -> pd.DataFrame:
    """Share of each marker's signal beyond the GCL: GFAP there is Muller-cell GFAP."""
    out = (
        prof[prof["layer"] != "GCL"]
        .groupby(["animal_id", "stage", "marker"], as_index=False)["share"]
        .sum()
        .rename(columns={"share": "value"})
    )
    out["endpoint"] = out["marker"] + "_share_beyond_gcl"
    return out.drop(columns="marker")


def compare(frame: pd.DataFrame, family: str, by_layer: bool) -> pd.DataFrame:
    rows = []
    groups = ["endpoint", "layer"] if by_layer else ["endpoint"]
    for key, sub in frame.groupby(groups, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        ctrl = sub.loc[sub["stage"] == "CONTROL"].sort_values("animal_id")
        diab = sub.loc[sub["stage"].isin(DIABETIC)].sort_values("animal_id")
        r = pc.mwu(diab["value"].to_numpy(), ctrl["value"].to_numpy())
        row = dict(
            zip(groups, key),
            family=family,
            n_control=len(ctrl),
            n_diabetic=len(diab),
            animals_control=";".join(ctrl["animal_id"]),
            animals_diabetic=";".join(diab["animal_id"]),
            mean_control=ctrl["value"].mean(),
            mean_diabetic=diab["value"].mean(),
            percent_diabetic_vs_control=(
                100 * (diab["value"].mean() / ctrl["value"].mean() - 1) if len(ctrl) else np.nan
            ),
            U=r["U"],
            p=r["p"],
            method=r["method"],
            min_attainable_p=r["min_attainable_p"],
            cliffs_delta=r["cliffs_delta"],
        )
        for stage in DIABETIC:
            v = sub.loc[sub["stage"] == stage, "value"]
            row[f"mean_{stage}"] = v.mean()
            row[f"percent_{stage}_vs_control"] = (
                100 * (v.mean() / ctrl["value"].mean() - 1) if len(ctrl) and len(v) else np.nan
            )
        rows.append(row)
    out = pd.DataFrame(rows)
    if by_layer:
        out["p_holm"] = out.groupby("endpoint")["p"].transform(lambda p: pc.holm(p.to_numpy()))
        out["multiplicity_family"] = "layers of one endpoint"
    else:
        out["p_holm"] = pc.holm(out["p"].to_numpy())
        out["multiplicity_family"] = f"{family} endpoints"
    return out


def thickness_by_stage(layer: pd.DataFrame, section: pd.DataFrame) -> pd.DataFrame:
    """Retinal thickness across the three stages, in total and layer by layer.

    Control, DM1 and DM2 are held apart here rather than pooling the diabetic
    animals, because the two diabetic groups differ in diet and in age at death
    and there is no reason to assume they thin alike. With two animals in each
    group nothing in this table can reach 0.05: the exact Kruskal-Wallis floor
    at 2/2/2 is 0.067 and every pairwise floor is 0.33. Both floors are carried
    beside every observed p so that a large value reads as "the test could not
    have answered" rather than as "there is no difference".

    The minimum two-sided p for the pooled contrast is also above 0.05.
    """
    absolute = layer[layer["endpoint"] == "thickness_um"].assign(level="layer")
    # Shares use the sum of layer medians. The separately measured
    # GCL-to-ONL thickness can differ from this sum.
    relative = absolute.copy()
    relative["value"] = relative["value"] / relative.groupby("animal_id")["value"].transform("sum")
    relative["endpoint"] = "thickness_share_of_retina"
    frames = [
        section[section["endpoint"] == "retinal_thickness_um"].assign(layer="", level="section"),
        absolute,
        relative,
    ]
    values = pd.concat(
        [f[["animal_id", "stage", "layer", "endpoint", "level", "value"]] for f in frames],
        ignore_index=True,
    )
    rows = []
    for frame in frames:
        for lay, sub in frame.groupby("layer", sort=False):
            per = {s: sub.loc[sub["stage"] == s, "value"].to_numpy(float) for s in STAGES}
            who = {s: ";".join(sorted(sub.loc[sub["stage"] == s, "animal_id"])) for s in STAGES}
            base = {
                "endpoint": sub["endpoint"].iloc[0],
                "layer": lay,
                "level": sub["level"].iloc[0],
            }
            for s in STAGES:
                base[f"n_{s}"] = int(per[s].size)
                base[f"mean_{s}"] = float(np.mean(per[s])) if per[s].size else np.nan
                base[f"sd_{s}"] = float(np.std(per[s], ddof=1)) if per[s].size > 1 else np.nan
                base[f"animals_{s}"] = who[s]
            ctrl = per["CONTROL"]
            for s in DIABETIC:
                base[f"percent_{s}_vs_control"] = (
                    100 * (np.mean(per[s]) / np.mean(ctrl) - 1)
                    if ctrl.size and per[s].size
                    else np.nan
                )
            k = pc.kruskal_exact([per[s] for s in STAGES])
            rows.append(
                {
                    **base,
                    "contrast": "omnibus",
                    "test": "Kruskal-Wallis",
                    "method": k["method"],
                    "statistic": k["H"],
                    "p": k["p"],
                    "p_asymptotic": k["p_asymptotic"],
                    "min_attainable_p": k["min_attainable_p"],
                    "n_partitions": k["n_partitions"],
                    "cliffs_delta": np.nan,
                }
            )
            pairs = []
            for g1, g2 in combinations(STAGES, 2):
                r = pc.mwu(per[g2], per[g1])
                pairs.append(
                    {
                        **base,
                        "contrast": f"{pc.STAGE_TICKS[g1]} vs {pc.STAGE_TICKS[g2]}",
                        "test": "Mann-Whitney U (two-sided)",
                        "method": r["method"],
                        "statistic": r["U"],
                        "p": r["p"],
                        "p_asymptotic": np.nan,
                        "min_attainable_p": r["min_attainable_p"],
                        "n_partitions": np.nan,
                        "cliffs_delta": r["cliffs_delta"],
                    }
                )
            holm = pc.holm([q["p"] for q in pairs])
            for q, h in zip(pairs, holm):
                q["p_holm"] = h
            rows.extend(pairs)
            pooled = np.concatenate([per[s] for s in DIABETIC])
            r = pc.mwu(pooled, ctrl)
            rows.append(
                {
                    **base,
                    "contrast": "Control vs diabetic pooled",
                    "test": "Mann-Whitney U (two-sided)",
                    "method": r["method"],
                    "statistic": r["U"],
                    "p": r["p"],
                    "p_asymptotic": np.nan,
                    "min_attainable_p": r["min_attainable_p"],
                    "n_partitions": np.nan,
                    "cliffs_delta": r["cliffs_delta"],
                }
            )
    out = pd.DataFrame(rows)
    out["multiplicity_family"] = np.where(
        out["contrast"].str.contains(" vs ") & (out["contrast"] != "Control vs diabetic pooled"),
        "the three pairwise contrasts of one endpoint",
        "",
    )
    # BH across the omnibus tests of one scale (total retina and its five layers
    # in micrometres; the five shares separately), which are nested slices of the
    # same six animals and are exploratory.
    omni = out["contrast"] == "omnibus"
    scale = np.where(out["endpoint"] == "thickness_share_of_retina", "share", "um")
    for s in ("um", "share"):
        m = omni & (scale == s)
        out.loc[m, "multiplicity_family"] = f"BH across {int(m.sum())} {s} omnibus tests"
        out.loc[m, "p_bh_across_endpoints"] = pc.benjamini_hochberg(out.loc[m, "p"].to_numpy())
    return out, values.sort_values(["endpoint", "layer", "stage", "animal_id"])


def summary(layer: pd.DataFrame, section: pd.DataFrame, beyond: pd.DataFrame) -> pd.DataFrame:
    frames = [
        layer.assign(level="layer"),
        section.assign(level="section", layer=""),
        beyond.assign(level="profile", layer=""),
    ]
    allv = pd.concat(frames, ignore_index=True)
    s = (
        allv.groupby(["level", "endpoint", "layer", "stage"])["value"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    ctrl = s[s["stage"] == "CONTROL"].set_index(["level", "endpoint", "layer"])["mean"]
    s["percent_of_control"] = [
        100 * m / ctrl.get((lv, e, la), np.nan)
        for lv, e, la, m in zip(s["level"], s["endpoint"], s["layer"], s["mean"])
    ]
    return s


def main() -> int:
    layer = layer_values()
    section = section_values()
    prof = profiles()
    beyond = outside_gcl(prof)
    stats = pd.concat(
        [
            compare(layer, "layer", True),
            compare(section, "whole section", False).assign(layer=""),
            compare(beyond, "laminar share", False).assign(layer=""),
        ],
        ignore_index=True,
    )
    thickness, thickness_values = thickness_by_stage(layer, section)
    written = [
        pc.save_table(layer, SRC / "Figure_2_stage_layer_values.csv"),
        pc.save_table(section, SRC / "Figure_2_stage_section_values.csv"),
        pc.save_table(prof, SRC / "Figure_2_stage_profiles.csv"),
        pc.save_table(stats, SRC / "Figure_2_stage_statistics.csv"),
        pc.save_table(thickness, SRC / "Figure_2_stage_thickness.csv"),
        pc.save_table(thickness_values, SRC / "Figure_2_stage_thickness_values.csv"),
        pc.save_table(summary(layer, section, beyond), SRC / "Figure_2_stage_summary.csv"),
    ]
    inputs = {
        str(p.relative_to(pc.PAPER_ROOT)): pc.sha256_file(p)
        for p in [
            SRC / "Figure_2_layer_values.csv",
            SRC / "Figure_2_laminar_sections.csv",
            SRC / "Figure_2_laminar_profiles.csv",
        ]
    }
    pc.write_receipt(
        FIG,
        __file__,
        inputs=inputs,
        outputs=written,
        notes={
            "eyes": "vehicle (saline) eye of each animal",
            "test": "exact two-sided Mann-Whitney U, Control vs DM1+DM2",
            "multiplicity": "Holm across layers of an endpoint / across section endpoints",
            "thickness": "Control vs DM1 vs DM2 held apart: exact permutation "
            "Kruskal-Wallis omnibus (floor 0.067 at 2/2/2) with the "
            "three pairwise exact Mann-Whitney U (floor 0.33), Holm "
            "within an endpoint and BH within six absolute and five relative thickness tests",
        },
    )
    show = stats[
        [
            "endpoint",
            "layer",
            "n_control",
            "n_diabetic",
            "mean_control",
            "mean_DM1",
            "mean_DM",
            "percent_diabetic_vs_control",
            "p",
            "p_holm",
        ]
    ]
    print(show.round(3).to_string(index=False))
    print("\nRetinal thickness, Control vs DM1 vs DM2 (um):")
    t = thickness[
        [
            "endpoint",
            "layer",
            "contrast",
            "mean_CONTROL",
            "mean_DM1",
            "mean_DM",
            "statistic",
            "p",
            "min_attainable_p",
            "cliffs_delta",
        ]
    ]
    print(t.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
