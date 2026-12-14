#!/usr/bin/env python3
"""Compute the descriptive summaries that appear in the text but not on a panel."""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper_common as pc


def main():
    inputs = {}

    def read(name):
        p = pc.PAPER_ROOT / name
        inputs[name] = pc.sha256_file(p)
        return pd.read_csv(p)

    results = []

    def record(measure, group, value, units):
        results.append(dict(measure=measure, group=group, value=value, units=units))

    cohort = read("Fig1/source_data/Figure_1_cohort.csv")
    selected = cohort[pc.as_bool(cohort.in_figure_1)]
    ids = set(selected.animal_id)
    arm = cohort[cohort.animal_id.isin(ids | pc.INDUCTION_FAILURES)]
    data = read("Fig1/source_data/Figure_1_glycaemia_long.csv")
    peaks = data.groupby("animal_id").glucose_mgdl.max()
    counts = data.glucose_mgdl.gt(250).groupby(data.animal_id).sum()
    table = []
    for group in ["STZ", "Control"]:
        animals = arm.loc[arm.group == group, "animal_id"]
        n = len(animals)
        success = int((peaks.loc[animals] > 250).sum())
        ci = binomtest(success, n).proportion_ci(method="exact")
        table.append([success, n - success])
        record("Threshold analysis", group, n, "mice")
        record("Peak >250 mg/dL", group, success, "mice")
        record(
            "More than one reading >250 mg/dL", group, int((counts.loc[animals] >= 2).sum()), "mice"
        )
        for label, value in [
            ("estimate", success / n),
            ("95% lower", ci.low),
            ("95% upper", ci.high),
        ]:
            record("Peak >250 mg/dL, " + label, group, 100 * value, "%")
    record("Two-sided Fisher exact test", "STZ vs control", fisher_exact(table).pvalue, "p")
    values = read("Fig1/source_data/Figure_1_animal_values.csv")
    values = values[values.animal_id.isin(ids)]
    for key, part in values.groupby("stage"):
        for column, units in [
            ("final_auc_0_60", "mg min/dL"),
            ("glycaemia_peak_mgdl", "mg/dL"),
            ("age_at_end_days", "days"),
            ("weight_gain_g", "g"),
        ]:
            record("Median " + column, pc.STAGE_TICKS[key], part[column].median(), units)
    systemic = read("FigS1/source_data/Figure_S1_animal_values.csv")
    tested = systemic[pc.as_bool(systemic.in_contrast)]
    for name, v in [("LDL", tested.ldl_mgdl), ("LDL + HDL", tested.ldl_mgdl + tested.hdl_mgdl)]:
        record(
            name + " exceeds total cholesterol",
            "S1",
            int((v > tested.cholesterol_mgdl).sum()),
            "mice",
        )
    s = read("Fig2/source_data/Figure_2_laminar_sections.csv")
    vehicle = s[s.therapy == "vehicle_saline"]
    eligible = vehicle[pc.as_bool(vehicle.map_complete)]
    for name, part in [
        ("Saline", vehicle),
        ("Complete maps", eligible),
        ("Measurable GCL–ONL span", eligible.dropna(subset=["map_retinal_thickness_um"])),
    ]:
        record(name, "Figure 2", len(part), "sections")
    record(
        "Complete maps viewed on DAPI only",
        "Figure 2",
        int(pc.as_bool(eligible.layer_map_dapi_only).sum()),
        "sections",
    )
    dates = values[values.animal_id.isin(vehicle.animal_id)]
    for stage, frame in dates.groupby("stage"):
        for r in frame.itertuples():
            record(
                "Retinal sampling age",
                pc.STAGE_TICKS[stage] + " " + r.animal_id,
                r.age_at_end_days,
                "days",
            )
    if table != [[20, 2], [2, 14]] or len(eligible) != 10 or len(dates) != 6:
        raise ValueError("Cohort changed. Review manuscript denominators before release.")
    path = pc.save_table(
        pd.DataFrame(results),
        pc.PAPER_ROOT / "supplementary_tables/Manuscript_checks.csv",
        float_fmt="%.10g",
    )
    pc.write_receipt("supplementary_tables", __file__, inputs=inputs, outputs=[path])
    print(path)


if __name__ == "__main__":
    main()
