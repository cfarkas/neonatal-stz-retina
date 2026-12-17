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
#: The slide depicts a uniform diet switch at day 90. The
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
    ("Eyes and\nblood", (END_DAY,)),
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
    # A round can have a nominal age beyond the last recorded endpoint.
    # Check plotted cages against the full roster before selecting mice.
    D["age_limits"] = cage_limits(D["animals"], D["intake_cages"])
    # Panels A and I count the two exposed mice below the threshold.
    D["induction_animals"] = D["animals"][
        D["animals"]["animal_id"].isin(drawn | pc.INDUCTION_FAILURES)
    ]
    for key in ("animals", "mass", "baseline", "ipgtt"):
        D[key] = D[key][D[key]["animal_id"].isin(drawn)]
    return D


def cage_limits(animals: pd.DataFrame, cages: pd.DataFrame) -> dict[str, float]:
    """Last observed age among all listed occupants of a plotted cage."""
    ages = animals.set_index("animal_id").age_at_end_days
    result = {}
    for cage in cages[pc.as_bool(cages.drawn)].itertuples():
        ends = ages.reindex(cage.cage_animals.split(";"))
        if ends.empty or ends.isna().any():
            raise ValueError(f"Incomplete endpoint ages for cage {cage.cage_id}")
        result[cage.cage_id] = float(ends.max())
    return result


def high_fat_cages(D) -> pd.DataFrame:
    """The cages the intake record puts on the high-fat diet, with the age at
    each one's first high-fat round, earliest first.

    Food decides, as the record of what a cage ate: 5B also has two high-fat
    water rounds, at days 122 and 127, and no high-fat food round.
    """
    intake, cages = D["intake"], D["intake_cages"]
    food = intake[
        (intake["kind"] == "food")
        & pc.as_bool(intake["is_hfd"])
        & intake["value"].notna()
    ]
    first = food.groupby("cage_id")["age_days"].min().rename("from_day")
    out = cages.merge(first, left_on="cage_id", right_index=True)
    out["drawn"] = pc.as_bool(out["drawn"])
    return out.sort_values(["from_day", "cage_id"])


TRANSLATIONS = {
    "Daily eye drops from eye opening (days 12–14)": "Gotas diarias desde la apertura ocular (días 12–14)",
    "STZ i.p.": "STZ i.p.",
    "Planned day 120": "Día 120 previsto",
    "Day ": "Día ",
    "Eyes and\nblood": "Ojos y\nsangre",
    "Lactation": "Lactancia",
    "Postnatal day": "Día posnatal",
    "Weaning (day 21)": "Destete (día 21)",
    "No STZ": "Sin STZ",
    "Left eye, saline": "Ojo izquierdo, solución salina",
    "Right eye, 6% trehalose": "Ojo derecho, trehalosa al 6%",
    "High-fat diet": "Dieta alta en grasa",
    "Days": "Días",
    "Body mass": "Peso corporal",
    "Fundus": "Fondo de ojo",
    "Visual acuity": "Agudeza visual",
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


def draw_protocol(ax, data):
    """Study design in millimetres. Event positions share one linear age scale."""
    from matplotlib.patches import Ellipse, PathPatch, Rectangle
    from matplotlib.path import Path as Curve
    from matplotlib.transforms import Affine2D

    ax.set(xlim=(0, 161), ylim=(37, 0))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ink, teal = "#19252e", "#167987"
    line_color = "#475461"

    def text(x, y, label, *, size=6.05, align="center", bold=False, color="black"):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            va="center",
            ha=align,
            color=color,
            weight="bold" if bold else "normal",
            linespacing=1.12,
        )

    def line(x, y, color=ink, lw=0.55, transform=None):
        ax.plot(
            x,
            y,
            color=color,
            lw=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            transform=transform or ax.transData,
            zorder=1,
        )

    def oval(x, y, w, h, fill, edge="none", lw=0.32, angle=0):
        ax.add_patch(Ellipse((x, y), w, h, angle=angle, fc=fill, ec=edge, lw=lw))

    def rect(x, y, w, h, fill, edge="none", lw=0.32, transform=None):
        ax.add_patch(
            Rectangle(
                (x, y),
                w,
                h,
                fc=fill,
                ec=edge,
                lw=lw,
                transform=transform or ax.transData,
            )
        )

    def path(start, *segments, fill="none", edge="none", lw=0.4):
        # A pair is a straight segment. Six coordinates are a cubic Bezier.
        points, codes = [start], [Curve.MOVETO]
        for seg in segments:
            points.extend(zip(seg[::2], seg[1::2]))
            codes.extend([Curve.LINETO] if len(seg) == 2 else [Curve.CURVE4] * 3)
        ax.add_patch(
            PathPatch(
                Curve(points, codes),
                facecolor=fill,
                edgecolor=edge,
                lw=lw,
                capstyle="round",
                joinstyle="round",
            )
        )

    def mouse():
        """Black coat, pale ear pinna, tapering tail and whiskers."""
        skin = "#cb8879"
        path(
            (9, 11.3),
            (5, 10.4, 1, 11.4, 1.05, 13.8),
            (0.98, 16.1, 5, 16.9, 6.8, 16.1),
            (4.2, 16.5, 1.5, 15.6, 1.55, 13.8),
            (1.7, 11.9, 5.7, 11.2, 8.8, 12.1),
            fill=skin,
        )
        oval(12.6, 14.2, 3, 0.62, "#ac7469", angle=9)
        oval(18.3, 14.1, 2.1, 0.58, "#ad776e", angle=12)
        oval(17.85, 7.1, 2.52, 3.28, "#45464d", ink, angle=32)
        oval(17.98, 7.2, 1.58, 2.24, "#ae7f7a", angle=30)
        path(
            (7.15, 12.65),
            (5.62, 10.4, 7.2, 6.55, 10.9, 6.1),
            (13.9, 5.7, 15.3, 7, 17.3, 7.58),
            (18.97, 7.22, 19.6, 8.15, 20.4, 9.2),
            (21.1, 9.94, 22.04, 10.36, 22.29, 11.0),
            (22, 12.42, 19.32, 12.85, 17.75, 12.55),
            (17.41, 12.7, 17.6, 13.78, 17.3, 14.18),
            (16.3, 14.5, 15.88, 14.1, 15.52, 13.44),
            (13.2, 13.9, 9.21, 14.95, 7.15, 12.65),
            fill="#35383e",
            edge="#1d2225",
            lw=0.45,
        )
        path(
            (7.1, 10.45),
            (7.7, 6.6, 11.6, 5.52, 15.1, 7.2),
            (11.25, 6.7, 9.9, 7.4, 7.1, 10.45),
            fill="#5a6065",
        )
        path(
            (8.75, 9.78),
            (10.2, 7.78, 14.34, 9.91, 12.2, 13.85),
            (10.94, 14.44, 8.05, 14.24, 8.03, 11.65),
            fill="#41464c",
            edge="#212527",
            lw=0.34,
        )
        path(
            (12.1, 13.25),
            (13.4, 13.54, 15.41, 13.09, 16.82, 12.64),
            (16.39, 13.27, 16.88, 13.68, 17.1, 14.1),
            (16.16, 14.46, 15.8, 14.06, 15.44, 13.56),
            (14.42, 13.96, 12.43, 14.14, 11.74, 14.06),
            fill="#25292d",
        )
        for x, y, scale in [(11.3, 14.14, 1.1), (17.0, 14.32, 0.78)]:
            oval(x, y, 2.5 * scale, 0.62, skin, angle=10)
            for j in range(3):
                line(
                    [x + 0.77 * scale, x + (1.4 + 0.18 * j) * scale],
                    [y + 0.05, y - 0.03 + 0.25 * j],
                    skin,
                    0.44,
                )
        oval(15.61, 7.5, 3.45, 4.06, "#44484e", "#171e21", angle=-29)
        oval(15.58, 7.44, 2.41, 2.91, "#ca9488", angle=-29)
        path(
            (15.4, 8.42),
            (14.05, 7.19, 15.03, 6.02, 16.2, 7.4),
            (15.4, 7.16, 15.19, 7.81, 15.4, 8.42),
            fill="#9b655e",
        )
        oval(19, 9.48, 1.18, 1.25, "#0b0c0e", "#83858b", lw=0.2)
        oval(19.18, 9.26, 0.36, 0.36, "white")
        oval(22.1, 10.98, 0.78, 0.67, skin, "#683d34", lw=0.18)
        for y in (10.25, 11.5, 12.8):
            path(
                (20.5, 11.37),
                (21.15, 11.2, 22.95, y, 23.67, y),
                edge="#5c5756",
                lw=0.23,
            )

    def syringe(x, y):
        # Local coordinates start at the needle tip.
        t = Affine2D().rotate_deg(33).translate(x, y) + ax.transData
        line([0, 0], [0, -3.15], "#4c5960", 0.45, t)
        rect(-0.45, -3.9, 0.9, 1, "#c9874c", ink, transform=t)
        rect(-1.05, -9.1, 2.1, 5.3, "#f3f9fb", ink, transform=t)
        rect(-0.83, -6.9, 1.66, 2.86, "#dc7363", transform=t)
        rect(-0.38, -11.14, 0.76, 2.04, "#c4d4da", ink, transform=t)
        rect(-1.02, -11.62, 2.04, 0.55, "#8eabba", ink, transform=t)
        for ytick in np.arange(-8.4, -4.2, 0.75):
            line([-0.98, -0.39], [ytick, ytick], ink, 0.27, t)
        line([-1.54, 1.54], [-9.2, -9.2], ink, 0.7, t)

    def drop(x, y):
        path(
            (x, y - 1.67),
            (x + 0.27, y - 0.78, x + 0.99, y - 0.45, x + 0.99, y + 0.23),
            (x + 0.99, y + 1.51, x - 0.99, y + 1.51, x - 0.99, y + 0.23),
            (x - 0.99, y - 0.45, x - 0.27, y - 0.78, x, y - 1.67),
            fill="#50acbf",
            edge=teal,
        )
        line([x - 0.52, x - 0.37], [y + 0.05, y + 0.48], "white", 0.4)

    def specimens(x, y):
        # Eye and nerve above a capped blood collection tube.
        path(
            (x + 2.0, y - 0.7),
            (x + 4.5, y - 0.9, x + 4.7, y - 2.8, x + 6.5, y - 3.2),
            (x + 6.5, y - 2.0),
            (x + 5.03, y - 1.4, x + 4.5, y + 0.78, x + 2.4, y + 0.6),
            fill="#d9957a",
            edge="#9a5744",
            lw=0.3,
        )
        oval(x, y, 8.75, 8.75, "#d7e6ee", line_color)
        oval(x + 0.15, y - 0.45, 7.9, 7.7, "#f3f7fa")
        for dy in (-1, 1):
            path(
                (x + 3.78, y - 0.05),
                (
                    x + 2.8,
                    y + dy * 0.51,
                    x + 3.1,
                    y + dy * 2.1,
                    x + 1.17,
                    y + dy * 3.07,
                ),
                edge="#b75554",
                lw=0.3,
            )
        oval(x - 1.73, y, 5.34, 6.9, "#a9d8e6", "#728d9c")
        oval(x - 1.89, y, 3.93, 5.56, "#367ba3")
        oval(x - 2.01, y, 2.29, 3.76, "#172535")
        oval(x - 2.73, y - 1.26, 0.78, 0.98, "white")
        x += 1
        y += 6.2
        path(
            (x - 1.63, y),
            (x - 1.63, y + 7.05),
            (x - 1.63, y + 9.38, x + 1.63, y + 9.38, x + 1.63, y + 7.05),
            (x + 1.63, y),
            fill="#eaf4f8",
            edge=line_color,
        )
        path(
            (x - 1.36, y + 4.18),
            (x - 0.69, y + 4.49, x + 0.72, y + 4.49, x + 1.36, y + 4.18),
            (x + 1.36, y + 7.18),
            (x + 1.36, y + 9.0, x - 1.36, y + 9.0, x - 1.36, y + 7.18),
            fill="#ba463e",
        )
        line([x - 0.81, x - 0.81], [y + 1.3, y + 7.2], "#fff", 0.47)
        rect(x - 1.98, y, 3.96, 1.66, "#436a92", ink)
        for dx in np.arange(-1.5, 1.65, 0.62):
            line([x + dx, x + dx], [y + 0.24, y + 1.33], "#abc8dc", 0.3)

    # Group membership and the two exposed mice outside the comparisons.
    counts = data["animals"].stage.value_counts()
    treated = data["induction_animals"].query("group == 'STZ'")
    high = int(pc.as_bool(treated.confirmed_hyperglycaemic).sum())
    if high != counts["DM"] + counts["DM1"]:
        raise ValueError("Exposed group counts no longer support the split in panel A")
    text(
        11.4,
        2.0,
        f"C57BL/6 (n = {len(data['induction_animals'])})",
        size=6.65,
        bold=True,
    )
    mouse()
    text(11.4, 19.2, f"No STZ (n = {counts.CONTROL})", color="#26673d", bold=True)
    text(11.4, 23.1, f"STZ (n = {len(treated)})", bold=True)
    text(11.4, 26.6, f"{high}/{len(treated)} >250 mg/dL", size=5.95)
    line([11.4, 11.4], [28.3, 29.45], line_color, 0.42)
    line([5.1, 5.1, 18.1, 18.1], [30.8, 29.45, 29.45, 30.8], line_color, 0.42)
    for x, stage in [(5.1, "DM"), (18.1, "DM1")]:
        text(
            x,
            33.25,
            f"{STAGE_TICKS[stage]} ({counts[stage]})",
            color=STAGE_COLORS[stage],
            bold=True,
        )
    ax.vlines(24.25, 1.2, 35, colors="#b5bec5", lw=0.38)

    start, finish = 28, 144

    def day(d):
        return start + (finish - start) * np.asarray(d) / END_DAY

    syringe(day(STZ_DAY), 16.6)
    text(33.2, 2, "STZ i.p.", bold=True)
    text(33.2, 5.0, f"Day {STZ_DAY}")
    # The cap covers the reported range for eye opening.
    opening = day(EYELID_OPENING_DAY)
    line([opening, opening, finish, finish], [10.1, 8.5, 8.5, 10.1], teal, 0.72)
    rect(day(12), 8.1, day(14) - day(12), 0.8, teal)
    text(
        93.0,
        1.9,
        "Daily eye drops from eye opening (days 12–14)",
        bold=True,
        size=6.65,
        color="#145e6a",
    )
    for x, label in [(61.5, "Left eye, saline"), (96, "Right eye, 6% trehalose")]:
        drop(x, 5.65)
        text(x + 2.2, 5.55, label, align="left")
    # A continuous standard-chow lane and four staggered starts in the DM2 cages.
    wean = day(WEANING_DAY)
    rect(start, 17.3, wean - start, 5.75, "#f4e6ce", ink, 0.48)
    rect(wean, 17.3, finish - wean, 5.75, "#d5e6f0", ink, 0.48)
    text((start + wean) / 2, 20.2, "Lactation", bold=True)
    text(85.5, 20.2, "Standard chow", bold=True)
    line([wean, wean], [14.75, 17.25], ink, 0.52)
    text(wean - 1.9, 13.2, f"Weaning (day {WEANING_DAY})", size=5.8, bold=True)
    hfd = (
        high_fat_cages(data)
        .query("drawn and cage_stage == 'DM'")
        .sort_values("from_day")
    )
    if len(hfd) != 4 or hfd.from_day.max() >= END_DAY:
        raise ValueError("Check the diet lanes against the current food records")
    for i, d in enumerate(hfd.from_day):
        rect(day(d), 17.5 + 1.05 * i, finish - day(d) - 0.1, 0.88, "#b66621")
    dates = ", ".join(str(int(d)) for d in hfd.from_day)
    # Marks at the age of each planned assessment, including coincident visits.
    symbols = [
        ("v", "#ce8a13", 15.75),
        ("D", "#338768", 13.35),
        ("o", "#825aa1", 10.95),
        ("^", "#2679aa", 16.0),
    ]
    for (name, days), (marker, color, y) in zip(
        PROTOCOL_ROWS[:-1], symbols, strict=True
    ):
        if name == "Visual acuity":
            # Offset by a fine leader so all four day-120 symbols can be read.
            line([finish, finish + 2.55], [15.75, 15.75], line_color, 0.35)
            xs = [day(days[0]) + 2.55]
        else:
            xs = day(days)
        ax.scatter(
            xs,
            np.full(len(days), y),
            s=13,
            marker=marker,
            fc=color,
            ec=ink,
            lw=0.27,
            zorder=3,
        )
    for t in range(0, END_DAY + 1, 10):
        x = day(t)
        line([x, x], [23.1, 24], ink, 0.41)
        text(x, 25.65, str(t), size=5.7)
    text(85.7, 28.78, "Postnatal day", size=6.05)
    for x, (name, _), (marker, color, _) in zip(
        [28.4, 51.7, 68.9, 90.6], PROTOCOL_ROWS[:-1], symbols, strict=True
    ):
        ax.scatter([x], [33.1], marker=marker, s=14, fc=color, ec=ink, lw=0.25)
        text(x + 2, 33.1, name, align="left")
    rect(111.8, 31.07, 2.4, 1.2, "#b66621")
    text(
        115.4,
        31.64,
        f"High-fat diet ({len(hfd)} DM2 cages)",
        align="left",
        size=5.95,
        bold=True,
    )
    text(115.4, 35.0, f"Days {dates}", align="left", size=5.85)

    sample_label, (sample_day,) = PROTOCOL_ROWS[-1]
    text(153.9, 2.0, f"Planned day {sample_day}", bold=True, size=5.65)
    specimens(153.3, 10)
    text(154.5, 29.3, sample_label, bold=True, size=5.85)


def build(D):
    animals = D["animals"]
    cages = D["intake_cages"]
    selected = cages[pc.as_bool(cages["drawn"])]
    treated = D["induction_animals"].query("group=='STZ'")
    omnibus = D["stage_omnibus"].query("cohort==@COHORT").set_index("endpoint")
    intake_stats = D["intake_stats"].set_index("endpoint")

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
                & (table.age_days <= table.cage_id.map(D["age_limits"]))
            ].copy()
            data["stage"] = data.cage_id.map(selected.set_index("cage_id").cage_stage)
        for stage in STAGES:
            d = (
                data[data.stage == stage]
                .dropna(subset=[value, "age_days"])
                .sort_values("age_days")
            )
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
            means = (
                d.groupby([unit, bins])[value]
                .mean()
                .groupby(level=1)
                .agg(["mean", "count"])
            )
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
        pc.heading(
            ax, title, pc.p_label(omnibus.loc[field, "p_bh_across_endpoints"], "BH P")
        )
        if field == "glycaemia_peak_mgdl":
            ax.axhline(
                pc.DIABETES_THRESHOLD_MGDL, ls="--", color=".2", lw=0.48, zorder=0
            )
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
            xticks=sorted(
                table.loc[table.time_min <= COMMON_WINDOW, "time_min"].unique()
            ),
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
        ax.set(
            xlim=(-0.5, 1.5),
            ylim=(0, 121),
            yticks=[0, 25, 50, 75, 100],
            ylabel="Mice (%)",
        )
        pc.heading(
            ax, "STZ, >250 mg/dL", pc.p_label(D["induction"].iloc[0].p, "Fisher P")
        )

    def relative(ax):
        tested = cages[pc.as_bool(cages.in_contrast)]
        ax.axhline(1, ls="--", c=".2", lw=0.45, zorder=0)
        for i, field in enumerate(("food_mean", "water_mean")):
            control = tested.loc[tested.cage_stage == "CONTROL", field].mean()
            for stage, offset in [("CONTROL", -0.19), ("DM", 0.19)]:
                values = (
                    tested.loc[tested.cage_stage == stage, field].dropna() / control
                )
                pc.dot_summary(ax, i + offset, values, stage, width=0.28)
        ax.set_xticks([0, 1], ["Food", "Water"])
        ax.set(ylabel="Relative to control", xlim=(-0.5, 1.5), ylim=(0, None))
        pc.heading(ax, "Cage means", f"{tested.cage_id.nunique()} cages")

    return {
        "A": lambda ax: draw_protocol(ax, D),
        "B": lambda ax: time_series(ax, "mass"),
        "C": lambda ax: outcome(ax, "weight_gain_g", "Total weight gain", "Gain (g)"),
        "D": lambda ax: outcome(
            ax, "weight_gain_per_day_g", "Daily weight gain", "Gain (g/day)"
        ),
        "E": lambda ax: outcome(
            ax, "glycaemia_peak_mgdl", "Peak fasting glucose", "Glucose (mg/dL)"
        ),
        "F": rounds,
        "G": curves,
        "H": lambda ax: outcome(
            ax, "final_auc_0_60", "Last IPGTT", "AUC (10³ mg·min/dL)"
        ),
        "I": induction,
        "J": lambda ax: time_series(ax, "food"),
        "K": lambda ax: time_series(ax, "water"),
        "L": relative,
    }


def legend_text(D, spanish=False):
    if spanish:
        return """Figura 1. Glucemia, crecimiento y consumo tras la exposición neonatal a estreptozotocina (STZ).

(A) Los símbolos indican las evaluaciones previstas. La toma de muestras se programó para el día 120 y se realizó entre los días 83 y 133 en los seis ratones del análisis retiniano. La STZ se administró por vía intraperitoneal (i.p.). Dos de los 22 ratones expuestos no superaron 250 mg/dL. Contribuyen a A e I y al consumo de sus jaulas. La asignación ocular corresponde a los seis ratones de la figura 2. Cada franja ocre comienza en el primer registro de dieta alta en grasa de una jaula DM2.
(B–E) Peso, ganancia total y diaria y glucemia máxima en ayunas. (F) Glucemia en cada ronda, con el número total de ratones. La línea discontinua en E y F indica 250 mg/dL. El glucómetro registró hasta 600 mg/dL.
(G) Prueba de tolerancia a la glucosa intraperitoneal (IPGTT). La media y la desviación estándar se calcularon después de promediar las visitas de cada ratón. En G los símbolos indican los grupos. (H) Área bajo la curva (AUC) en los primeros 60 min de la última prueba válida. (I) Ratones expuestos con al menos una medición superior a 250 mg/dL, por sexo.
(J, K) Consumo por jaula con dieta estándar. (L) Medias de seis jaulas control y cinco DM2 divididas por la media control. Las jaulas 2B y 3C se clasificaron como controles. En la jaula 4A (DM1) se omitieron los días 97 y 102 porque la edad máxima registrada al término del seguimiento fue de 96 días. La jaula 4A se excluyó de las pruebas estadísticas.
En B, J y K las líneas finas corresponden a ratones o jaulas y las gruesas a medias semanales de al menos dos unidades. En C–F y H cada punto es un ratón. Los símbolos indican el sexo en C–E y H. Las líneas negras indican la media ± desviación estándar (DE) con tres o más unidades. Se usaron pruebas de Kruskal–Wallis con ajuste de Benjamini–Hochberg (BH), prueba exacta de Fisher en I y pruebas de Mann–Whitney con ajuste de Holm en J y K.
"""
    return """Figure 1. Blood glucose, growth and intake after neonatal streptozotocin exposure.

(A) Symbols mark planned visits. Tissue collection was planned for day 120 and occurred on days 83–133 in the retinal comparison. Mice received streptozotocin (STZ) by intraperitoneal (i.p.) injection. Two of 22 recipients never exceeded 250 mg/dL. They contribute to A and I and to their cages’ intake. Eye assignments refer to the six mice in Fig. 2. Each ochre strip starts at the first high-fat food record for one DM2 cage.
(B–E) Body mass, total and daily weight gain and peak fasting glucose. (F) Fasting glucose at successive visits, with the total number of mice per visit. Dashed lines in E and F mark 250 mg/dL. The meter recorded up to 600 mg/dL.
(G) Intraperitoneal glucose tolerance tests (IPGTT). We averaged visits within each mouse before calculating group means and standard deviations (SD). (H) Area under the curve (AUC) over the first 60 min of the last valid test. (I) STZ recipients with at least one fasting value above 250 mg/dL, by sex.
(J, K) Food and water intake recorded under the standard diet. (L) Means for six control and five DM2 cages divided by the control mean. We counted mixed cages 2B and 3C as controls. For cage 4A (DM1), we omitted days 97 and 102 from J and K because the last recorded endpoint was day 96. This cage did not enter the statistical comparisons.
Thin lines in B, J and K track mice or cages. Heavy lines show weekly means for at least two units. Each point in C–F and H represents one mouse. Shapes indicate sex in C–E and H. Black lines show means ± SD for at least three units. P values are from Kruskal–Wallis tests with Benjamini–Hochberg (BH) adjustment, Fisher’s exact test (I) and Mann–Whitney tests with Holm adjustment across both intake measures (J, K).
"""


def main():
    pc.use_paper_style()
    D = load()
    builders = build(D)
    fig = pc.sheet(174)
    top = pc.add_axes_mm(fig, 7, 1, 161, 37)
    builders["A"](top)
    pc.panel_label(top, "A", dx=-0.032, dy=0.893)
    pc.plot_key(pc.add_axes_mm(fig, 3, 165.75, 164, 7))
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
        builders, DIR / "panels", "Figure_1", size_mm=(50, 39), sizes={"A": (208, 48)}
    )

    pc.ensure(DIR / "legends")
    for name, spanish in (
        ("Figure_1_LEGEND.txt", False),
        ("Figure_1_LEGEND_spanish.txt", True),
    ):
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
        notes={
            "spanish_text_artists_changed": changed,
            "plotted_cage_last_age_days": D["age_limits"],
            "intake_display": "Omit ages after the last recorded endpoint in each cage. "
            "Only the descriptive DM1 cage is affected. Source entries remain available.",
        },
    )
    print(f"wrote {len(written)} files; {changed} text artists translated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
