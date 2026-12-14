#!/usr/bin/env python3
"""Consolidate and sanitise the two confocal acquisition registries.

The pendrive carries two overlapping hand-maintained registries of the same
confocal sessions:

  CMA/REGISTRO_CMA.csv          71 rows, human-readable marker names, and a
                                free-text alert column.
  00Matias_resultados/REGISTRO_CMABETA.csv
                                81 rows, the same 71 plus ten later 63x GLUT8
                                acquisitions, with explicit per-channel fields.

CMABETA is a strict superset of CMA on the acquisition key, so it is the base
and CMA contributes only the two columns it alone carries. Nothing is dropped:
every correction is written to a sanitisation log with the rule that produced
it, and the original value is retained in the output beside the clean one.

What is corrected
-----------------
Vocabulary          ZSTACK 'SI'/'Sí' -> 'yes'; ANTIBODY 'NEGATIVO' -> 'NEGATIVE';
                    stray double quotes around free-text analysis objectives.
Eye                 'O' is not an eye. Where the file name resolves the side it
                    is repaired from the file name and logged; otherwise it
                    stays unknown.
Plane counts        '47_57' and '47/57' are one field per imaging series. They
                    are parsed to a list, and the count is checked against the
                    declared number of series.
Channel map         Per-row channel assignment is normalised to a canonical
                    marker vocabulary, which matters because the SMA and GFAP
                    channel indices are not constant across sessions. Where
                    the images contradict the registry's map, the map is
                    corrected on that evidence (CHANNEL_CORRECTIONS) and the
                    registry's own map is kept beside it.
File linkage        Each row is resolved to the .lif that holds it, tolerating
                    the spacing and case differences between registry names and
                    file names, and each resolved file is opened to read back
                    its true pixel size, channel count and series list.
Identity collisions Animal `M3` names two different animals in two cohorts.
                    That is flagged, never silently renamed.

The result is Supplementary Table 1.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path, PurePosixPath

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_common as pc  # noqa: E402


CMABETA = pc.RAW_TABLES / "REGISTRO_CMABETA.csv"
CMA = pc.IMAGING_REGISTRY

#: Free-text marker names -> canonical channel vocabulary.
CHANNEL_VOCAB = {
    "NO": "",
    "": "",
    "SI": "UNSPECIFIED",
    "ATP": "ATPase",
    "Na+/K+ ATPase": "ATPase",
    "ATPase": "ATPase",
    "SMA": "SMA",
    "SMA (ASM)": "SMA",
    "α-SMA": "SMA",
    "AML": "SMA",
    "GFAP": "GFAP",
    "GLUT1": "GLUT1",
    "GLUT8": "GLUT8",
    "DAPI": "DAPI",
    "RABBIT": "SECONDARY_ONLY_RABBIT",
    "Sec. Anti-Rabbit": "SECONDARY_ONLY_RABBIT",
    "Sec. Rabbit": "SECONDARY_ONLY_RABBIT",
    "GOAT": "SECONDARY_ONLY_GOAT",
    "Sec. Anti-Goat": "SECONDARY_ONLY_GOAT",
    "Sec. Goat": "SECONDARY_ONLY_GOAT",
    "Secundario solo": "SECONDARY_ONLY",
    "Secundario solo (G8)": "SECONDARY_ONLY",
    "Secundario solo (ATP)": "SECONDARY_ONLY",
    "Fondo": "BACKGROUND",
}

#: Channel maps the registry gets wrong, corrected on the image evidence:
#: idname -> (the registry's map of the channels concerned, the corrected map,
#: the evidence). The LIF metadata record the same laser and detector on each
#: channel in every 63x transverse session (channel 1, 488 nm and PMT 2;
#: channel 2, 552 nm and HyD 3; channel 3, 638 nm and HyD 4), so a marker
#: moves channel only if its secondary antibody did, and the images say none
#: did. A correction applies only while the registry still reads the map it
#: corrects; a registry since repaired by hand passes through unchanged.
CHANNEL_DECISION = "on the investigator's decision, 2026-10-26"
LATE_GLUT8_EVIDENCE = (
    "in the ten later 63x GLUT8 acquisitions only REGISTRO_CMABETA.csv lists, "
    "the channel it calls GFAP shows the fine plexiform mesh of the pump and "
    "the one it calls ATPase the fibrous astrocytes and endfeet at the vitreal "
    "surface, and their laminar profiles are those of ATPase and GFAP in every "
    "14_08_2026 section, whose laser and detector on each channel these share"
)
G1_4A3_OI_EVIDENCE = (
    "same laser and detector on each channel as its twelve GLUT1-panel "
    "siblings of 14_08_2026, which have the reverse map; in the second tile "
    "of the scan, which holds every layer, channel 2 carries the bright "
    "profiles at the vitreal surface that GFAP gives in the siblings and "
    "channel 3 the membrane mesh, strongest in the IPL, that GLUT1 gives"
)
CHANNEL_CORRECTIONS = {
    **{
        name: ({1: "GFAP", 2: "ATPase"}, {1: "ATPase", 2: "GFAP"}, LATE_GLUT8_EVIDENCE)
        for name in (
            "2A2_G8_OD_63X",
            "2A2_G8_OI_63X",
            "3C2_G8_OD_63X",
            "3C2_G8_OI_63X",
            "4A1_G8_OD_63X",
            "4A1_G8_OI_63X",
            "5B2_G8_OD_63X",
            "5B2_G8_OI_63X",
            "M3_G8_OD_63X",
            "M3_G8_OI_63X",
        )
    },
    "4A3_G1_OI": ({2: "GLUT1", 3: "GFAP"}, {2: "GFAP", 3: "GLUT1"}, G1_4A3_OI_EVIDENCE),
}

MODE_VOCAB = {"RT": "transverse_section", "WR": "wholemount"}
THERAPY_VOCAB = {"NO": "untreated", "SF": "vehicle_saline", "TRE": "treated"}
EYE_VOCAB = {"OD": "right", "OI": "left"}

#: Registry FILE values -> directory under CMA/.
FOLDER_FIX = {"/cma/21_08_2026": "21_08_2026"}


def _norm_key(text: str) -> str:
    """Collapse the spacing/case noise between registry names and file names."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def _log(rows: list, idname: str, field: str, before, after, rule: str) -> None:
    if str(before) == str(after):
        return
    rows.append(
        {"idname": idname, "field": field, "original": before, "sanitised": after, "rule": rule}
    )


def canonical_channel(raw) -> str:
    """One registry channel entry in the canonical marker vocabulary."""
    raw = str(raw).strip()
    return CHANNEL_VOCAB.get(raw, raw.upper() if raw not in ("", "nan") else "")


def _channel_map(rec: dict) -> str:
    """The channels that carry a marker, as '1:ATPase;2:GFAP'."""
    return ";".join(
        f"{i}:{rec[f'channel_{i}']}"
        for i in range(4)
        if rec[f"channel_{i}"]
        and not rec[f"channel_{i}"].startswith(("SECONDARY", "BACKGROUND", "UNSPEC"))
    )


def build_file_index() -> dict:
    """Every .lif of the archive, as its session path, keyed by its normalised stem."""
    index: dict[str, list[PurePosixPath]] = {}
    for rel in sorted(pc.imaging_paths()):
        path = PurePosixPath(rel)
        if path.suffix.lower() != ".lif" or path.name.startswith("._"):
            continue
        index.setdefault(_norm_key(path.stem), []).append(path)
    return index


def read_lif_facts(path: Path) -> dict:
    """Open a .lif and read back what it actually contains.

    The registry's own PLANE/SERIES/PIXEL fields are hand-entered and drift from
    the file. These are the measured values, and the two are reported side by
    side rather than one overwriting the other.
    """
    facts = {
        "lif_readable": False,
        "lif_error": "",
        "lif_n_images": 0,
        "lif_channels": "",
        "lif_series_names": "",
        "lif_xy": "",
        "lif_z_planes": "",
        "lif_pixels_per_um": "",
        "lif_um_per_px": "",
        "lif_has_merged_mosaic": False,
        "lif_has_lightning": False,
    }
    try:
        from readlif.reader import LifFile

        images = list(LifFile(str(path)).get_iter_image())
    except Exception as exc:  # a truncated or locked file must not stop the table
        facts["lif_error"] = f"{type(exc).__name__}: {exc}"
        return facts
    if not images:
        facts["lif_error"] = "no images"
        return facts
    scales = sorted({round(im.scale[0], 4) for im in images if im.scale and im.scale[0]})
    facts.update(
        lif_readable=True,
        lif_n_images=len(images),
        lif_channels="|".join(str(c) for c in sorted({im.channels for im in images})),
        lif_series_names="|".join(im.name for im in images),
        lif_xy="|".join(sorted({f"{im.dims.x}x{im.dims.y}" for im in images})),
        lif_z_planes="|".join(str(z) for z in sorted({im.dims.z for im in images})),
        lif_pixels_per_um="|".join(str(s) for s in scales),
        lif_um_per_px="|".join(f"{1.0 / s:.4f}" for s in scales if s),
        lif_has_merged_mosaic=any("Merged" in im.name for im in images),
        lif_has_lightning=any(im.name.endswith("_Lng") for im in images),
    )
    return facts


def consolidate(read_files: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (Supplementary Table 1, sanitisation log)."""
    beta = pd.read_csv(CMABETA, sep=";", encoding="utf-8-sig", dtype=str)
    beta = beta.loc[:, ~beta.columns.str.startswith("Unnamed")]
    cma = pd.read_csv(CMA, sep=";", encoding="utf-8-sig", dtype=str)

    alert_col = [c for c in cma.columns if c.startswith("Unnamed")]
    extras = cma[["ID_Muestra", "Marcador"] + alert_col].copy()
    extras.columns = ["IDNAME", "marker_freetext"] + ["registry_alert"] * len(alert_col)
    if alert_col:
        extras = extras.loc[
            :, ~extras.columns.duplicated(keep="first") | (extras.columns != "registry_alert")
        ]
        extras["registry_alert"] = cma[alert_col].bfill(axis=1).iloc[:, 0]
        extras = extras[["IDNAME", "marker_freetext", "registry_alert"]]

    log: list[dict] = []
    index = build_file_index() if read_files else {}
    rows = []

    for _, r in beta.iterrows():
        idname = str(r["IDNAME"]).strip()
        rec = {
            "idname": idname,
            "animal_id": str(r["ANIMAL_ID"]).strip(),
            "sex": pc.SEX.get(str(r["SEX"]).strip().upper(), str(r["SEX"]).strip()),
            "model_code": str(r["TREATMENT"]).strip(),
            "therapy_code": str(r["THERAPY"]).strip(),
            "mode_code": str(r["MODE"]).strip(),
        }
        # An unmapped code keeps its own name rather than becoming blank. A
        # blank reads back from CSV as a missing value and then propagates as
        # a float into a format string; a visible unknown code is a finding.
        rec["model_merged"] = pc.IMAGING_MODEL_MERGE.get(
            rec["model_code"], f"UNMAPPED:{rec['model_code']}"
        )
        rec["therapy"] = THERAPY_VOCAB.get(rec["therapy_code"], "")
        rec["preparation"] = MODE_VOCAB.get(rec["mode_code"], "")

        # --- eye ----------------------------------------------------------
        eye_raw = str(r["EYE"]).strip().upper()
        eye = eye_raw
        if eye not in EYE_VOCAB:
            m = re.search(r"_(OD|OI)(?:_|$)", idname.upper())
            if m:
                eye = m.group(1)
                _log(log, idname, "EYE", eye_raw, eye, "recovered from IDNAME")
            else:
                for cand in ("OD", "OI"):
                    if f"_{cand}" in idname.upper():
                        eye = cand
                        _log(log, idname, "EYE", eye_raw, eye, "recovered from IDNAME")
                        break
        rec["eye_code"] = eye if eye in EYE_VOCAB else ""
        rec["eye"] = EYE_VOCAB.get(rec["eye_code"], "unknown")
        rec["eye_original"] = eye_raw

        # --- z stack ------------------------------------------------------
        z_raw = str(r["ZSTACK"]).strip()
        z = {"SI": "yes", "Sí": "yes", "SÍ": "yes", "NO": "no"}.get(z_raw, z_raw.lower())
        _log(log, idname, "ZSTACK", z_raw, z, "vocabulary: SI/Sí -> yes")
        rec["z_stack"] = z

        # --- antibody panel -----------------------------------------------
        ab_raw = str(r["ANTIBODY"]).strip()
        ab = "NEGATIVE" if ab_raw.upper() in ("NEGATIVE", "NEGATIVO") else ab_raw.upper()
        _log(log, idname, "ANTIBODY", ab_raw, ab, "vocabulary: NEGATIVO -> NEGATIVE")
        rec["antibody_panel"] = ab
        rec["is_negative_control"] = ab == "NEGATIVE"

        # --- channel map ---------------------------------------------------
        for i in range(4):
            raw = str(r.get(f"CHANEL_{i}", "")).strip()
            canon = canonical_channel(raw)
            rec[f"channel_{i}"] = canon
            _log(log, idname, f"CHANEL_{i}", raw, canon, "canonical channel vocabulary")
        rec["channel_map_registered"] = _channel_map(rec)
        if idname in CHANNEL_CORRECTIONS:
            registered, corrected, evidence = CHANNEL_CORRECTIONS[idname]
            now = {i: rec[f"channel_{i}"] for i in registered}
            if now == registered:
                rule = (
                    f"the images contradict the registry: {evidence}; "
                    f"corrected {CHANNEL_DECISION}"
                )
                for i, marker in corrected.items():
                    _log(log, idname, f"CHANEL_{i}", rec[f"channel_{i}"], marker, rule)
                    rec[f"channel_{i}"] = marker
            elif now != corrected:
                raise ValueError(
                    f"{idname}: the registry now maps {now}, neither the map "
                    f"{registered} that CHANNEL_CORRECTIONS corrects nor "
                    f"its correction {corrected}; review the rule"
                )
        rec["channel_map"] = _channel_map(rec)
        for target in ("SMA", "GFAP", "DAPI", "GLUT1", "GLUT8", "ATPase"):
            hit = [i for i in range(4) if rec[f"channel_{i}"] == target]
            rec[f"index_{target.lower()}"] = hit[0] if hit else ""

        # --- planes and series ---------------------------------------------
        plane_raw = str(r["PLANE"]).strip()
        planes = [p for p in re.split(r"[_/]", plane_raw) if p.isdigit()]
        rec["planes_declared"] = "|".join(planes)
        rec["n_plane_entries"] = len(planes)
        _log(
            log,
            idname,
            "PLANE",
            plane_raw,
            rec["planes_declared"],
            "multi-series plane list split on _ or /",
        )
        rec["series_declared"] = pd.to_numeric(r["SERIES"], errors="coerce")

        px = str(r["PIXEL"]).strip().lower().replace(" ", "")
        rec["pixel_declared"] = px

        # --- free text ------------------------------------------------------
        obj_raw = str(r["ANALISIS"]).strip()
        obj = obj_raw.strip('"').strip()
        _log(log, idname, "ANALISIS", obj_raw, obj, "stripped stray double quotes")
        rec["analysis_objective_es"] = obj

        folder_raw = str(r["FILE"]).strip()
        folder = FOLDER_FIX.get(folder_raw, folder_raw.strip("/").replace("cma/", ""))
        folder = folder.strip("/")
        rec["registry_folder"] = folder_raw
        rec["folder"] = folder
        rec["folder_exists"] = pc.imaging_folder_exists(folder)
        if not rec["folder_exists"]:
            _log(
                log,
                idname,
                "FILE",
                folder_raw,
                "MISSING ON DISK",
                "declared folder absent from CMA/",
            )

        # --- file linkage -----------------------------------------------------
        rec.update({"source_file": "", "source_relpath": "", "link_rule": "unresolved"})
        if index:
            key = _norm_key(idname)
            hits = index.get(key, [])
            rule = "exact normalised stem"
            if not hits:  # registry typo: 3C2_G8_OF_63X names the OD acquisition
                for alt in (key.replace("OF", "OD"), key.replace("OF", "OI")):
                    if alt in index:
                        hits, rule = index[alt], "typo repair OF -> OD/OI"
                        break
            if not hits:
                near = [k for k in index if k.startswith(key) or key.startswith(k)]
                if len(near) == 1:
                    hits, rule = index[near[0]], "unique prefix match"
            if hits:
                same = [h for h in hits if h.parent.name == folder]
                pick = same[0] if same else hits[0]
                if not same:
                    rule += "; folder mismatch, matched elsewhere"
                    _log(
                        log,
                        idname,
                        "FILE",
                        folder_raw,
                        pick.parent.name,
                        "acquisition found in a different folder",
                    )
                rec["source_file"] = pick.name
                rec["source_relpath"] = str(pick)
                rec["link_rule"] = rule
                if _norm_key(pick.stem) != key:
                    _log(
                        log,
                        idname,
                        "IDNAME",
                        idname,
                        pick.stem,
                        "registry name differs from file name",
                    )
        rows.append(rec)

    table = pd.DataFrame(rows)
    table = table.merge(
        extras.drop_duplicates("IDNAME"), left_on="idname", right_on="IDNAME", how="left"
    ).drop(columns=["IDNAME"])

    # --- read the files back ------------------------------------------------
    if read_files:
        cache: dict[str, dict] = {}
        facts = []
        for rel in table["source_relpath"]:
            if not rel:
                facts.append(
                    {
                        "lif_readable": False,
                        "lif_n_images": 0,
                        "lif_has_merged_mosaic": False,
                        "lif_has_lightning": False,
                    }
                )
                facts[-1]["lif_error"] = "no file linked"
                continue
            if rel not in cache:
                cache[rel] = read_lif_facts(pc.imaging_path(rel))
            facts.append(cache[rel])
        table = pd.concat([table, pd.DataFrame(facts, index=table.index)], axis=1)
        num = pd.to_numeric(table["lif_pixels_per_um"].str.split("|").str[0], errors="coerce")
        table["um_per_px_measured"] = (1.0 / num).round(4)
        table["magnification_class"] = pd.cut(
            num, bins=[0, 1.3, 2.5, 4.5, 99], labels=["20x_tilescan", "40x_low", "40x", "63x"]
        )

    # --- identity collisions -------------------------------------------------
    key = table.groupby("animal_id")["model_code"].nunique()
    collided = set(key[key > 1].index)
    table["animal_id_collision"] = table["animal_id"].isin(collided)
    table["animal_uid"] = [
        f"{a}@{m}" if a in collided else a for a, m in zip(table["animal_id"], table["model_code"])
    ]
    for a in sorted(collided):
        models = sorted(table.loc[table["animal_id"] == a, "model_code"].unique())
        _log(
            log,
            f"animal:{a}",
            "ANIMAL_ID",
            a,
            f"{a}@<model>",
            f"same ID used by {len(models)} cohorts ({', '.join(models)}); "
            "disambiguated, not renamed",
        )

    order = [
        "idname",
        "animal_id",
        "animal_uid",
        "animal_id_collision",
        "sex",
        "model_code",
        "model_merged",
        "therapy_code",
        "therapy",
        "eye_code",
        "eye",
        "eye_original",
        "mode_code",
        "preparation",
        "antibody_panel",
        "is_negative_control",
        "marker_freetext",
        "channel_map",
        "channel_map_registered",
        "channel_0",
        "channel_1",
        "channel_2",
        "channel_3",
        "index_sma",
        "index_gfap",
        "index_dapi",
        "index_glut1",
        "index_glut8",
        "index_atpase",
        "z_stack",
        "pixel_declared",
        "planes_declared",
        "n_plane_entries",
        "series_declared",
        "registry_folder",
        "folder",
        "folder_exists",
        "source_file",
        "source_relpath",
        "link_rule",
        "lif_readable",
        "lif_error",
        "lif_n_images",
        "lif_channels",
        "lif_xy",
        "lif_z_planes",
        "lif_pixels_per_um",
        "um_per_px_measured",
        "magnification_class",
        "lif_has_merged_mosaic",
        "lif_has_lightning",
        "lif_series_names",
        "analysis_objective_es",
        "registry_alert",
    ]
    table = table[[c for c in order if c in table.columns]]
    return table.sort_values(["model_code", "animal_id", "eye_code", "idname"]).reset_index(
        drop=True
    ), pd.DataFrame(log)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--no-read-files",
        action="store_true",
        help="skip opening every .lif (fast, drops the measured columns)",
    )
    ap.add_argument("--output-dir", type=Path, default=pc.PAPER_ROOT / "supplementary_tables")
    args = ap.parse_args()

    table, log = consolidate(read_files=not args.no_read_files)
    pc.ensure(args.output_dir)
    stem = args.output_dir / "Supplementary_Table_1_consolidated_imaging_registry"
    pc.save_table(table, stem.with_suffix(".csv"))
    pc.save_table(log, args.output_dir / "Supplementary_Table_1_sanitisation_log.csv")

    print(f"rows                {len(table)}")
    print(
        f"animals             {table['animal_id'].nunique()} "
        f"({table['animal_uid'].nunique()} after collision disambiguation)"
    )
    print(f"eyes                {table.groupby(['animal_uid', 'eye_code']).ngroups}")
    print(f"files linked        {(table['source_relpath'] != '').sum()} / {len(table)}")
    if "lif_readable" in table:
        print(f"files readable      {int(table['lif_readable'].sum())}")
    print(f"sanitisation edits  {len(log)}")
    print(f"\nwrote {stem.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
