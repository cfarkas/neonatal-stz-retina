#!/usr/bin/env python3
"""Render metabolic panels from the current cohort and cage-level source data.

DM is labelled DM2. Allocation, injection treatment and glucose criteria are
separate variables. Explicit exclusions apply to all animal panels. Sensitivity
analyses use the glucose-criterion subset and measurements before high-fat diet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402
import spanish_panel_text as sp  # noqa: E402

FIG = "Fig1"
DIR = pc.figure_dir(FIG)
SRC = DIR / "source_data"

STAGES = pc.STAGE_ORDER
STAGE_COLORS = pc.STAGE_COLORS
STAGE_TICKS = pc.STAGE_TICKS
COMMON_WINDOW = 60
AGE_BIN_DAYS = 7.0
COHORT = pc.PRIMARY_COHORT
BEFORE_HIGH_FAT = "before the high-fat diet"
INDUCTION_COHORT = "STZ stage arm"

# The 26 November thesis specifies weaning on day 21 and eye opening
# on days 12–14. Use the midpoint for a schematic, and state the range.
# The slide supplies the schematic visit schedule only.
PROTOCOL_SOURCE = DIR / "figuras modelo murino .pptx"
STZ_DAY = 2
EYELID_OPENING_DAY = 13
WEANING_DAY = 21
END_DAY = 120
#: The slide also draws a high-fat diet for every animal from day 90. The
#: intake record puts it in some cages only, from day 102, and on 2026-10-27
#: the investigator confirmed that only those cages received it, so the diet
#: is drawn from the record (high_fat_cages) rather than from the slide.
#: One row per procedure, top to bottom, with the days the slide marks it.
#: The slide marks weighing weekly from day 63 and once at day 30, and the
#: last IPGTT, weighing, fundus examination and visual acuity all at day 120.
PROTOCOL_ROWS = [
    ("Body mass", (30, 63, 70, 76, 85, 90, 95, 100, 110, 114, 120)),
    ("IPGTT", (30, 80, 120)),
    ("Fundus", (33, 45, 83, 120)),
    ("Visual acuity", (120,)),
    ("Eyes and blood", (END_DAY,)),
]


def load():
    """Read the source data, keeping only the animals the figure draws.

    The cohort is decided once, by stage 01, and every long table is filtered
    by it here, so no panel can draw an animal another panel left out.
    """
    D = {
        "animals": pd.read_csv(SRC / "Figure_1_animal_values.csv"),
        "cohort": pd.read_csv(SRC / "Figure_1_cohort.csv"),
        "mass": pd.read_csv(SRC / "Figure_1_bodyweight_long.csv"),
        "baseline": pd.read_csv(SRC / "Figure_1_glycaemia_long.csv"),
        "ipgtt": pd.read_csv(SRC / "Figure_1_ipgtt_long.csv"),
        "intake": pd.read_csv(SRC / "Figure_1_intake_long.csv"),
        "intake_cages": pd.read_csv(SRC / "Figure_1_intake_cages.csv"),
        "stage_omnibus": pd.read_csv(SRC / "Figure_1_stage_omnibus.csv"),
        "intake_stats": pd.read_csv(SRC / "Figure_1_intake_statistics.csv"),
        "induction": pd.read_csv(SRC / "Figure_1_induction_tests.csv"),
    }
    D["induction"] = D["induction"][D["induction"]["cohort"] == INDUCTION_COHORT]
    drawn = set(D["cohort"].loc[pc.as_bool(D["cohort"]["in_figure_1"]), "animal_id"])
    # Panel I alone also counts the two STZ animals excluded as failed inductions.
    D["induction_animals"] = D["animals"][
        D["animals"]["animal_id"].isin(drawn | pc.INDUCTION_FAILURES)
    ]
    for key in ("animals", "mass", "baseline", "ipgtt"):
        D[key] = D[key][D[key]["animal_id"].isin(drawn)]
    return D


def high_fat_cages(D) -> pd.DataFrame:
    """The cages the intake record puts on the high-fat diet, with the age at
    each one's first high-fat round, earliest first.

    Food decides, as the record of what a cage ate: 5B also has two high-fat
    water rounds, at days 131 and 136, and no high-fat food round.
    """
    intake, cages = D["intake"], D["intake_cages"]
    food = intake[
        (intake["kind"] == "food") & pc.as_bool(intake["is_hfd"]) & intake["value"].notna()
    ]
    first = food.groupby("cage_id")["age_days"].min().rename("from_day")
    out = cages.merge(first, left_on="cage_id", right_index=True)
    out["drawn"] = pc.as_bool(out["drawn"])
    return out.sort_values(["from_day", "cage_id"])


TRANSLATIONS = {
    "Study groups": "Grupos del estudio",
    "Planned assessments": "Evaluaciones previstas",
    "Postnatal day": "Día posnatal",
    "Day 2": "Día 2",
    "Days 12–14": "Días 12–14",
    "Day 21": "Día 21",
    "STZ exposure": "Exposición a STZ",
    "No injection": "Sin inyección",
    "Eye drops from eye opening": "Gotas desde la apertura ocular",
    "Left eye, saline": "Ojo izquierdo, solución salina",
    "Right eye, test solution": "Ojo derecho, solución en estudio",
    "Diet and eye drops": "Dieta y gotas oftálmicas",
    "Weaning": "Destete",
    "High-fat diet": "Dieta alta en grasa",
    "Days": "Días",
    "Body mass": "Peso corporal",
    "Fundus": "Fondo de ojo",
    "Visual acuity": "Agudeza visual",
    "Eyes and blood": "Ojos y sangre",
    "Age (days)": "Edad (días)",
    "Mass (g)": "Peso (g)",
    "Total weight gain": "Ganancia de peso",
    "Gain (g)": "Ganancia (g)",
    "Daily weight gain": "Ganancia diaria",
    "Gain (g/day)": "Ganancia (g/día)",
    "Peak fasting glucose": "Glucemia máxima",
    "Fasting glucose": "Glucemia en ayunas",
    "Glucose (mg/dL)": "Glucosa (mg/dL)",
    "Assessment round": "Ronda de evaluación",
    "Time (min)": "Tiempo (min)",
    "Glucose tolerance": "Tolerancia a la glucosa",
    "Last IPGTT": "Última PTGIP",
    "STZ, >250 mg/dL": "STZ, >250 mg/dL",
    "Mice (%)": "Ratones (%)",
    "Food intake": "Consumo de alimento",
    "Water intake": "Consumo de agua",
    "Cage means": "Medias por jaula",
    "Food": "Alimento",
    "Water": "Agua",
    "Relative to control": "Respecto al control",
    "Mean ± SD": "Media ± DE",
    "g/mouse/day": "g/ratón/día",
    "mL/mouse/day": "mL/ratón/día",
    "Standard chow": "Dieta estándar",
    "Control mean": "Media control",
}


def build(D):
    animals = D["animals"]
    cages = D["intake_cages"]
    selected = cages[pc.as_bool(cages["drawn"])]
    treated = D["induction_animals"].query("group=='STZ'")
    omnibus = D["stage_omnibus"].query("cohort==@COHORT").set_index("endpoint")
    intake_stats = D["intake_stats"].set_index("endpoint")

    def protocol(ax):
        """Separate the intended visit schedule from observed diet change dates."""
        ax.set(xlim=(0, 160), ylim=(0, 32))
        ax.axis("off")

        def text(x, y, label, **kw):
            ax.text(
                x, y, label, va="center", ha=kw.pop("ha", "center"), fontsize=kw.pop("fs", 6), **kw
            )

        for a, b, title in [
            (0, 35, "Study groups"),
            (39, 109, "Planned assessments"),
            (113, 160, "Diet and eye drops"),
        ]:
            text((a + b) / 2, 30, title, weight="bold", fs=6.7)
            ax.hlines([27.5, 0.5], a, b, color=["#26313b", "#909ba8"], lw=0.42)
        ax.vlines([37, 111], 2, 26, colors="#909ba8", lw=0.4)
        text(17.5, 24, "Day 2", weight="bold")
        counts = animals.stage.value_counts()
        text(17.5, 19, f"No injection (n = {counts.CONTROL})")
        text(17.5, 14, f"STZ exposure (n = {len(treated)})")
        text(
            17.5,
            9.7,
            f"{pc.as_bool(treated.confirmed_hyperglycaemic).sum()}/{len(treated)} >250 mg/dL",
        )
        for x, stage in [(8.6, "DM"), (26.3, "DM1")]:
            text(
                x,
                4.7,
                f"{STAGE_TICKS[stage]} (n = {counts[stage]})",
                color=STAGE_COLORS[stage],
                weight="bold",
            )
        for i, (name, days) in enumerate(PROTOCOL_ROWS):
            y = 24.5 - 3.6 * i
            text(39.5, y, name, ha="left", fs=5.8)
            ax.hlines(y, 57, 108, color="#a7b0ba", lw=0.35)
            ax.scatter(
                57 + (np.array(days) - 30) * 51 / 90,
                np.full(len(days), y),
                marker="s",
                s=5.5,
                color="#1c2934",
                lw=0,
            )
        for day in (30, 45, 60, 75, 90, 105, 120):
            text(57 + (day - 30) * 51 / 90, 6.4, str(day), fs=5.7)
        text(82.5, 2.7, "Postnatal day")
        hfd = high_fat_cages(D).query("drawn")
        dates = ", ".join(str(int(i)) for i in hfd.from_day)
        text(136, 24, "Days 12–14", weight="bold")
        text(136, 20.2, "Left eye, saline")
        text(136, 16.8, "Right eye, test solution")
        ax.hlines(14, 116, 157, color="#a7b0ba", lw=0.35)
        text(136, 11, "Day 21   Weaning", weight="bold")
        text(136, 7.1, f"High-fat diet ({len(hfd)} cages)")
        text(136, 3.6, f"Days {dates}")

    def time_series(ax, kind):
        mass = kind == "mass"
        if mass:
            data, unit, value, unit_label, title = (
                D["mass"],
                "animal_id",
                "body_weight_g",
                "Mass (g)",
                "Body mass",
            )
        else:
            unit, value = "cage_id", "value"
            unit_label, title = (
                ("g/mouse/day", "Food intake")
                if kind == "food"
                else ("mL/mouse/day", "Water intake")
            )
            table = D["intake"]
            data = table[
                (table.kind == kind)
                & pc.as_bool(table.in_age_curve)
                & table.cage_id.isin(selected.cage_id)
            ].copy()
            data["stage"] = data.cage_id.map(selected.set_index("cage_id").cage_stage)
        for stage in STAGES:
            d = data[data.stage == stage].dropna(subset=[value, "age_days"]).sort_values("age_days")
            c = STAGE_COLORS[stage]
            for _, a in d.groupby(unit):
                ax.plot(
                    a.age_days,
                    a[value],
                    lw=0.36 if stage != "DM1" or mass else 0.82,
                    color=c,
                    alpha=0.48 if stage != "DM1" or mass else 1,
                    marker="." if len(a) == 1 else None,
                )
            # Give each animal or cage equal weight in each seven-day interval.
            bins = (d.age_days // AGE_BIN_DAYS + 0.5) * AGE_BIN_DAYS
            means = d.groupby([unit, bins])[value].mean().groupby(level=1).agg(["mean", "count"])
            keep = means[means["count"] >= 2]
            ax.plot(
                keep.index,
                keep["mean"],
                lw=1.05,
                marker="o",
                ms=2.1,
                mec="white",
                mew=0.19,
                color=c,
            )
        ax.set(xlabel="Age (days)", ylabel=unit_label)
        ax.xaxis.set_major_locator(pc.matplotlib.ticker.MaxNLocator(5, integer=True))
        note = (
            f"n = {data.animal_id.nunique()}"
            if mass
            else pc.p_label(intake_stats.loc[kind + "_intake", "p_holm"], "Holm P")
        )
        pc.heading(ax, title, note)

    def outcome(ax, field, title, unit):
        pc.grouped_points(ax, animals, field, STAGES)
        ax.set_ylabel(unit)
        pc.heading(ax, title, pc.p_label(omnibus.loc[field, "p_bh_across_endpoints"], "BH P"))
        if field == "glycaemia_peak_mgdl":
            ax.axhline(pc.DIABETES_THRESHOLD_MGDL, ls="--", color=".2", lw=0.48, zorder=0)
            ax.set(ylim=(0, 680), yticks=[0, 100, 250, 400, 500, 600])
        if field == "final_auc_0_60":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(
                pc.matplotlib.ticker.FuncFormatter(lambda y, _: f"{y/1000:g}")
            )

    def rounds(ax):
        base = D["baseline"]
        names = sorted(base.round_label.unique())
        ticks = []
        for i, name in enumerate(names):
            frame = base[base.round_label == name]
            ticks.append(f"{name}\n(n = {frame.animal_id.nunique()})")
            for j, stage in enumerate(STAGES):
                v = frame.loc[frame.stage == stage, "glucose_mgdl"].dropna()
                pc.dot_summary(ax, i + (j - 1) * 0.285, v, stage, width=0.23, size=5)
        ax.axhline(pc.DIABETES_THRESHOLD_MGDL, ls="--", color=".2", lw=0.48, zorder=0)
        ax.set_xticks(range(len(names)), ticks)
        ax.set(
            xlim=(-0.5, len(names) - 0.5),
            ylim=(0, 710),
            yticks=[0, 100, 250, 400, 500, 600],
            ylabel="Glucose (mg/dL)",
        )
        pc.heading(ax, "Fasting glucose", "Assessment round")

    def curves(ax):
        table = D["ipgtt"]
        for j, stage in enumerate(STAGES):
            d = table[(table.stage == stage) & (table.time_min <= COMMON_WINDOW)]
            a = (
                d.groupby(["animal_id", "time_min"])
                .glucose_mgdl.mean()
                .groupby(level=1)
                .agg(["mean", "std", "count"])
            )
            a = a[a["count"] >= 2]
            ax.errorbar(
                a.index,
                a["mean"],
                yerr=a["std"],
                marker=("o", "s", "^")[j],
                lw=0.85,
                ms=3.2,
                elinewidth=0.45,
                color=STAGE_COLORS[stage],
                mew=0.4,
                capsize=1.6,
            )
        ax.set(
            xticks=sorted(table.loc[table.time_min <= COMMON_WINDOW, "time_min"].unique()),
            xlabel="Time (min)",
            ylabel="Glucose (mg/dL)",
            ylim=(0, None),
        )
        pc.heading(ax, "Glucose tolerance", "IPGTT")

    def induction(ax):
        for i, sex in enumerate(["Female", "Male"]):
            frame = treated[treated.sex == sex]
            n = len(frame)
            k = pc.as_bool(frame.confirmed_hyperglycaemic).sum()
            height = 100 * k / n
            ax.vlines(i, 0, height, color="#323d47", lw=0.7)
            ax.plot(i, height, marker=pc.MARKERS[sex], c="#303c47", ms=4.4)
            ax.text(i, height + 6, f"{k}/{n}", ha="center", va="bottom")
        ax.set_xticks([0, 1], ["Female", "Male"])
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 121), yticks=[0, 25, 50, 75, 100], ylabel="Mice (%)")
        pc.heading(ax, "STZ, >250 mg/dL", pc.p_label(D["induction"].iloc[0].p, "Fisher P"))

    def relative(ax):
        tested = cages[pc.as_bool(cages.in_contrast)]
        ax.axhline(1, ls="--", c=".2", lw=0.45, zorder=0)
        for i, field in enumerate(("food_mean", "water_mean")):
            control = tested.loc[tested.cage_stage == "CONTROL", field].mean()
            for stage, offset in [("CONTROL", -0.19), ("DM", 0.19)]:
                values = tested.loc[tested.cage_stage == stage, field].dropna() / control
                pc.dot_summary(ax, i + offset, values, stage, width=0.28)
        ax.set_xticks([0, 1], ["Food", "Water"])
        ax.set(ylabel="Relative to control", xlim=(-0.5, 1.5), ylim=(0, None))
        pc.heading(ax, "Cage means", f"{tested.cage_id.nunique()} cages")

    return {
        "A": protocol,
        "B": lambda ax: time_series(ax, "mass"),
        "C": lambda ax: outcome(ax, "weight_gain_g", "Total weight gain", "Gain (g)"),
        "D": lambda ax: outcome(ax, "weight_gain_per_day_g", "Daily weight gain", "Gain (g/day)"),
        "E": lambda ax: outcome(
            ax, "glycaemia_peak_mgdl", "Peak fasting glucose", "Glucose (mg/dL)"
        ),
        "F": rounds,
        "G": curves,
        "H": lambda ax: outcome(ax, "final_auc_0_60", "Last IPGTT", "AUC (10³ mg·min/dL)"),
        "I": induction,
        "J": lambda ax: time_series(ax, "food"),
        "K": lambda ax: time_series(ax, "water"),
        "L": relative,
    }


def legend_text(D, spanish=False):
    if spanish:
        return """Figura 1. Glucemia, crecimiento y consumo tras la exposición neonatal a estreptozotocina (STZ).

(A) Calendario previsto. Dos de los 22 ratones expuestos no superaron 250 mg/dL y sólo contribuyen a I. La asignación ocular se refiere a los seis ratones de la figura 2. Las fechas de inicio de la dieta rica en grasa corresponden al primer registro por jaula.
(B–E) Peso, ganancia total y diaria y glucemia máxima en ayunas. (F) Glucemia en cada ronda, con el número total de ratones. La línea discontinua en E y F indica 250 mg/dL. El glucómetro registró hasta 600 mg/dL.
(G) Prueba de tolerancia a la glucosa intraperitoneal (IPGTT). Se promediaron las visitas por ratón. (H) Área bajo la curva (AUC) en los primeros 60 min de la última prueba válida. (I) Ratones expuestos con al menos una medición superior a 250 mg/dL, por sexo.
(J, K) Consumo por jaula con dieta estándar. (L) Medias de seis jaulas control y cinco DM2 divididas por la media control. Las jaulas 2B y 3C se clasificaron como controles.
En B, J y K las líneas finas corresponden a ratones o jaulas y las gruesas a medias semanales de al menos dos unidades. En C–F y H cada punto es un ratón. Los símbolos indican el sexo en C–E y H. Las líneas negras indican la media ± desviación estándar (DE) con tres o más unidades. Se usaron pruebas de Kruskal–Wallis con ajuste de Benjamini–Hochberg (BH), prueba exacta de Fisher en I y pruebas de Mann–Whitney con ajuste de Holm en J y K.
"""
    return """Figure 1. Blood glucose, growth and intake after neonatal streptozotocin exposure.

(A) Planned assessments. Two of 22 streptozotocin (STZ) recipients never exceeded 250 mg/dL and contribute only to I. Eye assignments refer to the six mice in Fig. 2. Diet dates mark the first record of high-fat food in each of four cages.
(B–E) Body mass, total and daily weight gain and peak fasting glucose. (F) Fasting glucose at successive visits, with the total number of mice per visit. Dashed lines in E and F mark 250 mg/dL. The meter recorded up to 600 mg/dL.
(G) Intraperitoneal glucose tolerance tests (IPGTT). We averaged visits within each mouse before calculating group means and standard deviations (SD). (H) Area under the curve (AUC) over the first 60 min of the last valid test. (I) STZ recipients with at least one fasting value above 250 mg/dL, by sex.
(J, K) Food and water intake on standard chow. (L) Means for six control and five DM2 cages divided by the control mean. We counted mixed cages 2B and 3C as controls. The single DM1 cage appears only in J and K.
Thin lines in B, J and K track mice or cages. Heavy lines show weekly means for at least two units. Each point in C–F and H represents one mouse. Shapes indicate sex in C–E and H. Black lines show means ± SD for at least three units. P values are from Kruskal–Wallis tests with Benjamini–Hochberg (BH) adjustment, Fisher’s exact test (I) and Mann–Whitney tests with Holm adjustment across both intake measures (J, K).
"""


def main():
    pc.use_paper_style()
    D = load()
    builders = build(D)
    fig = pc.sheet(168)
    top = pc.add_axes_mm(fig, 7, 1, 161, 32)
    builders["A"](top)
    pc.panel_label(top, "A", dx=-0.032, dy=0.88)
    pc.plot_key(pc.add_axes_mm(fig, 4, 33.5, 162, 6))
    for letters, y in [("BCDE", 49), ("FGHI", 91), ("JKL", 133)]:
        stride = 168 / len(letters)
        for i, letter in enumerate(letters):
            ax = pc.add_axes_mm(fig, 12.7 + i * stride, y, stride - 14, 25)
            builders[letter](ax)
            pc.panel_label(ax, letter, dx=-10.9 / (stride - 14), dy=1.105)
    written = pc.save_figure(fig, DIR / "Figure_1", master=True)
    changed = sp.translate_figure(fig, extra=TRANSLATIONS, decimals=True)
    written += pc.save_figure(fig, DIR / "Figure_1_spanish", master=True)
    pc.plt.close(fig)
    written += pc.render_panels(
        builders, DIR / "panels", "Figure_1", size_mm=(50, 39), sizes={"A": (204, 42)}
    )

    pc.ensure(DIR / "legends")
    for name, spanish in (("Figure_1_LEGEND.txt", False), ("Figure_1_LEGEND_spanish.txt", True)):
        path = DIR / "legends" / name
        path.write_text(legend_text(D, spanish), encoding="utf-8")
        written.append(path)

    protocol = (
        {
            "path": str(PROTOCOL_SOURCE),
            "sha256": pc.sha256_file(PROTOCOL_SOURCE),
            "read": "English slide, by hand; transcribed into PROTOCOL_ROWS. "
            "Weaning and eye opening follow thesis sections 3.2 and ocular dosing, 26 Nov 2026. Diet dates come from the intake record "
            "(Figure_1_intake_long.csv), not from the slide",
        }
        if PROTOCOL_SOURCE.exists()
        else "missing"
    )
    pc.write_receipt(
        FIG,
        __file__,
        inputs={"source_data": str(SRC), "panel_A_schematic": protocol},
        outputs=written,
        notes={"spanish_text_artists_changed": changed},
    )
    print(f"wrote {len(written)} files; {changed} text artists translated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
