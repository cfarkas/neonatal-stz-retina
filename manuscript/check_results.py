"""Recalculate core manuscript results from either build's source tables.

Uses only the standard library. Includes the comparison of all 38 mice
before the two low glucose values are excluded from the study groups.
"""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "Fig1/source_data").is_dir():
    ROOT = ROOT / "figures"


def rows(panel, table):
    directory = ROOT / f"Fig{panel}/source_data"
    with (directory / f"Figure_{panel}_{table}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(label, observed, expected):
    if not isclose(observed, expected, abs_tol=1e-4):
        raise ValueError(f"{label}: {observed} differs from {expected}")
    print(label, f"{observed:g}", sep="\t")


def metabolic():
    main = {r["animal_id"] for r in rows(1, "cohort") if r["in_figure_1"] == "True"}
    ids = main | {"2B4", "4B1"}
    check("Group comparison", len(main), 36)
    animals = {r["animal_id"]: r for r in rows(1, "animal_values") if r["animal_id"] in ids}
    glucose = defaultdict(list)
    for r in rows(1, "glycaemia_long"):
        glucose[r["animal_id"]].append(float(r["glucose_mgdl"]))
    tests = defaultdict(dict)
    for r in rows(1, "ipgtt_long"):
        tests[r["animal_id"], r["date"]].setdefault(int(r["time_min"]), float(r["glucose_mgdl"]))
    capped = 0
    for group, n, once, repeat, peak, auc in [
        ("STZ", 22, 20, 15, 452, 32850),
        ("Control", 16, 2, 0, 178.5, 10698.75),
    ]:
        members = [key for key, r in animals.items() if r["group"] == group]
        counts = [sum(x > 250 for x in glucose[key]) for key in members]
        check(group + " mice", len(members), n)
        check(group + " at least one visit above 250", sum(x >= 1 for x in counts), once)
        check(group + " at least two visits above 250", sum(x >= 2 for x in counts), repeat)
        check(group + " median peak", median(max(glucose[key]) for key in members), peak)
        areas = []
        for key in members:
            date, curve = max(
                (d, c)
                for (mouse, d), c in tests.items()
                if mouse == key and len(c) >= 5 and 0 in c and 60 in c
            )
            t = sorted(v for v in curve if 0 <= v <= 60)
            area = sum((b - a) * (curve[b] + curve[a]) / 2 for a, b in zip(t, t[1:]))
            if not isclose(area, float(animals[key]["final_auc_0_60"]), abs_tol=0.1):
                raise ValueError(f"Final test area disagrees for {key} on {date}")
            capped += any(curve[v] >= 600 for v in t)
            areas.append(area)
        check(group + " median AUC", median(areas), auc)
    print("Last usable curves reaching meter limit", capped, sep="\t")


def retina():
    sections = [
        r for r in rows(2, "stage_section_values") if r["endpoint"] == "retinal_thickness_um"
    ]
    check("Mice with thickness", len({r["animal_id"] for r in sections}), 6)
    check("Sections with thickness", sum(len(r["sections"].split(";")) for r in sections), 9)
    for stage, value in [("CONTROL", 154.244), ("DM", 159.436), ("DM1", 127.361)]:
        span = [float(r["value"]) for r in sections if r["stage"] == stage]
        check(stage + " mean span", round(mean(span), 2), round(value, 2))
    profiles = defaultdict(list)
    for r in rows(2, "stage_profiles"):
        profiles[r["marker"], r["stage"] == "CONTROL", r["animal_id"]].append(
            (r["layer"], float(r["share"]))
        )
    for marker, control, exposed in [
        ("gfap", 47.4, 27.0),
        ("atpase", 80.9, 75.6),
        ("glut1", 78.7, 74.9),
        ("glut8", 71.9, 73.4),
    ]:
        for group, label, expected in [(True, "control", control), (False, "exposed", exposed)]:
            data = [x for (m, c, _), x in profiles.items() if m == marker and c == group]
            if any(not isclose(sum(v for _, v in x), 1, abs_tol=1e-5) for x in data):
                raise ValueError(f"Profile sum differs from 1 for {marker}")
            proportion = mean(sum(v for layer, v in x if layer != "GCL") for x in data)
            check(
                f"{marker} outside GCL (%) {label} (n={len(data)})",
                round(100 * proportion, 1),
                expected,
            )


def individual_histories():
    """Validate all six Table 3 rows using the independent source files."""
    from datetime import date, timedelta

    source = Path(__file__).with_name("manuscript_biolres.md").read_text(encoding="utf-8")
    visits = rows(1, "glycaemia_long")
    weights = rows(1, "bodyweight_long")
    animals = {r["animal_id"]: r for r in rows(1, "animal_values")}
    spans = [r for r in rows(2, "stage_section_values") if r["endpoint"] == "retinal_thickness_um"]
    for specimen in spans:
        key = specimen["animal_id"]
        a = animals[key]
        age = int(a["age_at_end_days"])
        dates = {
            date.fromisoformat(w["date"]) + timedelta(days=age - int(w["age_days"]))
            for w in weights
            if w["animal_id"] == key
        }
        if len(dates) != 1:
            raise ValueError(f"Inconsistent dates for {key}")
        end = dates.pop()
        readings = sorted(
            (date.fromisoformat(r["date"]), int(r["glucose_mgdl"]))
            for r in visits
            if r["animal_id"] == key
        )
        interval = next((str((end - day).days) for day, v in readings if v > 250), "—")
        glucose = ", ".join(("≥" if v >= 600 else "") + str(v) for _, v in readings)
        label = f"| {key} | {a['stage_label']} | {a['sex'][0]} | {age} | {glucose} | {interval} | {float(specimen['value']):.1f} |"
        if label not in source:
            raise ValueError(f"Table 3 must contain {label}")
        print(label)


if __name__ == "__main__":
    metabolic()
    retina()
    individual_histories()
