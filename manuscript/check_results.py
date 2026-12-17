"""Recalculate core manuscript results from either build's source tables.

Uses only the standard library. Includes the comparison of all 38 mice
before the two low glucose values are excluded from the study groups.
"""

import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import comb, isclose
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

    source = Path(__file__).with_name("manuscript_biolres.md").read_text(encoding="utf-8")
    visits = rows(1, "glycaemia_long")
    weights = rows(1, "bodyweight_long")
    animals = {r["animal_id"]: r for r in rows(1, "animal_values")}
    spans = [
        r for r in rows(2, "stage_section_values") if r["endpoint"] == "retinal_thickness_um"
    ]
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


def exact_interval(successes, trials):
    """Equal-tailed 95% Clopper–Pearson interval, including zero events."""

    def quantile(k, target):
        lo, hi = 0.0, 1.0
        for _ in range(65):
            p = (lo + hi) / 2
            cdf = sum(comb(trials, j) * p**j * (1 - p) ** (trials - j) for j in range(k + 1))
            if cdf > target:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    lower = 0.0 if not successes else quantile(successes - 1, 0.975)
    upper = 1.0 if successes == trials else quantile(successes, 0.025)
    return tuple(round(100 * x, 1) for x in (lower, upper))


def study_checks():
    """Repeat the checks on visit coverage, shared curves and dietary records."""
    ids = {r["animal_id"] for r in rows(1, "cohort") if r["in_figure_1"] == "True"}
    ids |= {"2B4", "4B1"}
    records = {r["animal_id"]: r for r in rows(1, "animal_values") if r["animal_id"] in ids}
    dates = defaultdict(set)
    for r in rows(1, "bodyweight_long"):
        if r["animal_id"] in ids:
            dates[r["animal_id"]].add(
                date.fromisoformat(r["date"]) - timedelta(days=int(r["age_days"]))
            )
    if set(dates) != ids or any(len(v) != 1 for v in dates.values()):
        raise ValueError("Missing or inconsistent birth dates")
    born = {k: next(iter(v)) for k, v in dates.items()}
    visits = defaultdict(dict)
    for row in rows(1, "glycaemia_long"):
        key = row["animal_id"]
        if key in ids:
            day = date.fromisoformat(row["date"])
            if day in visits[key]:
                raise ValueError(f"Duplicate glucose date for {key}")
            visits[key][day] = float(row["glucose_mgdl"])
    n = Counter((born[key].year, records[key]["group"]) for key in ids)
    if n != {(2025, "STZ"): 16, (2025, "Control"): 16, (2026, "STZ"): 6}:
        raise ValueError("Birth cohorts changed")
    intervals = []
    for k in ids:
        days = sorted(visits[k])
        intervals.extend((b - a).days for a, b in zip(days, days[1:]))
    if (len(intervals), min(intervals), median(intervals), max(intervals)) != (72, 20, 49, 60):
        raise ValueError("Recheck visit intervals")
    print(
        "Visit gaps, minimum / median / maximum",
        min(intervals),
        median(intervals),
        max(intervals),
    )
    check("Exactly 250 mg/dL", sum(v == 250 for d in visits.values() for v in d.values()), 0)
    exposed = {k for k in ids if records[k]["group"] == "STZ"}
    controls = ids - exposed
    # Dates are inferred from the recorded age. They cannot establish
    # authorisation for an individual procedure.
    check(
        "Exposed mice with estimated day 2 before 22 May 2025",
        sum(born[k] + timedelta(days=2) < date(2025, 5, 22) for k in exposed),
        16,
    )
    if {k for k in ids if len(visits[k]) < 2} != {"M3"}:
        raise ValueError("Recheck the single-visit animal")
    for name, group, expected in [
        ("STZ", exposed, (15, 22, 45.1, 86.1)),
        ("Control", controls, (0, 16, 0.0, 20.6)),
        (
            "STZ, two or more visits",
            {k for k in exposed if len(visits[k]) >= 2},
            (15, 21, 47.8, 88.7),
        ),
        ("STZ, born in 2025", {k for k in exposed if born[k].year == 2025}, (10, 16, 35.4, 84.8)),
    ]:
        k = sum(sum(x > 250 for x in visits[mouse].values()) >= 2 for mouse in group)
        result = (k, len(group), *exact_interval(k, len(group)))
        if result != expected:
            raise ValueError(f"Repeated elevations for {name} changed to {result}")
        print("Repeated elevations, number / total and exact 95% CI (%)", name, *result)
    tests = defaultdict(dict)
    for r in rows(1, "ipgtt_long"):
        if r["animal_id"] in ids:
            curve = tests[r["animal_id"], date.fromisoformat(r["date"])]
            t = int(r["time_min"])
            if t in curve:
                raise ValueError("Repeated measurement at the same minute")
            curve[t] = float(r["glucose_mgdl"])
    if {k for k, v in visits.items() for d in v if tests[k, d].get(0) != v[d]}:
        raise ValueError("Check baseline values against glucose challenges")
    window = (0, 15, 30, 45, 60)
    incomplete = {k for (k, d), v in tests.items() if set(v) == {0}}
    if incomplete != {"1B1", "3B3"}:
        raise ValueError("Recheck baseline-only visits")
    eligible = {kd: c for kd, c in tests.items() if set(window).issubset(c)}
    check("Complete glucose curves", len(eligible), 108)
    seen = set()
    repeated = set()
    for (k, d), curve in sorted(eligible.items()):
        signature = (k, tuple(curve[t] for t in window))
        if signature in seen:
            repeated.add((k, d))
        seen.add(signature)
    if repeated != {(k, date(2025, 8, 6)) for k in ("4A1", "4A2")}:
        raise ValueError("Check the later matched glucose curves")
    matches_at_ceiling = 0
    for mouse, later in repeated:
        earlier = eligible[mouse, date(2025, 6, 4)]
        if any(eligible[mouse, later][t] != earlier[t] for t in window):
            raise ValueError(f"June and August values differ for {mouse}")
        matches_at_ceiling += sum(earlier[t] >= 600 for t in window)
    check("Matched time points at the meter limit", matches_at_ceiling, 7)
    for omit in [set(), repeated]:
        last = {
            k: max((d, c) for (m, d), c in eligible.items() if m == k and (m, d) not in omit)[1]
            for k in exposed
        }
        if not omit:
            check(
                "STZ last tests at 600 by 60 min",
                sum(max(c[t] for t in window) >= 600 for c in last.values()),
                12,
            )
            check(
                "STZ last tests at 600 at any recorded minute",
                sum(max(c.values()) >= 600 for c in last.values()),
                13,
            )
            if any(max(c.values()) >= 600 for (m, d), c in eligible.items() if m in controls):
                raise ValueError("Control curve reached the meter limit")
        label = "without later matches" if omit else "all records"
        areas = {
            k: sum((b - a) * (c[b] + c[a]) / 2 for a, b in zip(window, window[1:]))
            for k, c in last.items()
        }
        check(f"STZ last AUC, {label}", median(areas.values()), 32850)
        check(
            f"DM1 last AUC, {label}",
            median(v for k, v in areas.items() if records[k]["stage"] == "DM1"),
            35793.75 if omit else 34942.5,
        )
        check(
            f"STZ repeated highs, {label}",
            sum(
                sum(v > 250 for d, v in visits[k].items() if (k, d) not in omit) >= 2
                for k in exposed
            ),
            15,
        )
    cages = {r["cage_id"]: r for r in rows(1, "intake_cages") if r["drawn"] == "True"}
    last_day = {
        cid: max(int(records[k]["age_at_end_days"]) for k in row["cage_animals"].split(";"))
        for cid, row in cages.items()
    }
    series = [
        r for r in rows(1, "intake_long") if r["cage_id"] in cages and r["in_age_curve"] == "True"
    ]
    late = {
        (r["cage_id"], int(r["age_days"]), r["kind"])
        for r in series
        if int(r["age_days"]) > last_day[r["cage_id"]]
    }
    if late != {("4A", d, m) for d in (97, 102) for m in ("food", "water")}:
        raise ValueError("Verify cage endpoints and plotted days")
    print("Intake, excluded from display", sorted(late))
    first = {}
    for r in rows(1, "intake_long"):
        if r["kind"] == "food" and r["is_hfd"] == "True" and r["value"] and r["age_days"]:
            cid = r["cage_id"]
            first[cid] = min(first.get(cid, 10**6), int(r["age_days"]))
    for strict in (False, True):
        data = defaultdict(list)
        for r in series:
            cid = r["cage_id"]
            if cages[cid]["in_contrast"] != "True" or (
                strict and int(r["age_days"]) >= first.get(cid, 10**6)
            ):
                continue
            data[cid, r["kind"]].append(float(r["value"]))
        for stage, food, water in [("Control", 3.06, 3.97), ("DM2", 3.92, 6.00)]:
            for kind, expected in [("food", food), ("water", water)]:
                means = [
                    mean(v)
                    for (cid, m), v in data.items()
                    if m == kind and cages[cid]["stage_label"] == stage
                ]
                check(
                    f"{stage} {kind} median, strict cutoff {strict}",
                    round(median(means), 2),
                    expected,
                )


def assay_and_image_checks():
    assay = [r for r in rows("S1", "animal_values") if r["in_contrast"] == "True"]
    for fields, expected in [(("ldl_mgdl",), (4, 12)), (("ldl_mgdl", "hdl_mgdl"), (7, 10))]:
        use = [r for r in assay if r["cholesterol_mgdl"] and all(r[f] for f in fields)]
        flagged = sum(
            sum(float(r[f]) for f in fields) > float(r["cholesterol_mgdl"]) for r in use
        )
        if (flagged, len(use)) != expected:
            raise ValueError("Recheck cholesterol fractions")
        print("Cholesterol discrepancy", fields, flagged, len(use))
    stacks = rows(2, "laminar_sections")
    check("Acquisitions", len(stacks), 27)
    check("Mice imaged", len({r["animal_id"] for r in stacks}), 7)
    if Counter(int(r["z_planes"]) for r in stacks) != {20: 21, 25: 1, 30: 5}:
        raise ValueError("Recheck image dimensions")
    left = [r for r in stacks if r["therapy"] == "vehicle_saline"]
    check("Saline sections", len(left), 12)
    check("Mapped saline sections", sum(r["map_complete"] == "True" for r in left), 10)
    for k, expected in [("3C2", 36.7), ("2A1", 27.0), ("2A2", 1.4)]:
        a, b = [float(r["map_retinal_thickness_um"]) for r in left if r["animal_id"] == k]
        check("Section difference in micrometres " + k, round(abs(a - b), 1), expected)
    (layer,) = [
        r for r in rows(2, "layer_values") if r["idname"] == "5B2_G1_OI" and r["layer"] == "ONL"
    ]
    check("5B2 ONL retained objects", int(layer["n_nuclei"]), 0)
    check(
        "5B2 ONL positive DAPI area (%)", round(float(layer["dapi_area_fraction"]) * 100, 2), 1.54
    )
    for key, expected in [("3C2", 27.5), ("5B2", 67.2)]:
        share = sum(
            float(r["share"])
            for r in rows(2, "stage_profiles")
            if r["marker"] == "gfap" and r["animal_id"] == key and r["layer"] != "GCL"
        )
        check(key + " GFAP outside GCL (%)", round(100 * share, 1), expected)


if __name__ == "__main__":
    metabolic()
    retina()
    individual_histories()
    study_checks()
    assay_and_image_checks()
