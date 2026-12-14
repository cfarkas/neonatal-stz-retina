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
#: A group is drawn with a mean, a band or a test only when at least this
#: many units contribute. One cage or one animal has no spread, so a bar over
#: it states a precision the design does not have; those units are still
#: plotted as raw traces and are named in the legend.
MIN_UNITS = 3
KIND_LABEL = {"food": "Food intake (g/mouse/day)", "water": "Water intake (mL/mouse/day)"}
KIND_TITLE = {"food": "Food intake", "water": "Water intake"}
#: Room above the intake traces for the key, as a multiple of the data range.
INTAKE_HEADROOM = {"food": 1.28, "water": 1.10}


#: The cohort every animal-level panel draws, as stage 01 names it, and the
#: two that the legend reads beside it.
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
    ("Body weight", (30, 63, 70, 76, 85, 90, 95, 100, 110, 114, 120)),
    ("IPGTT", (30, 80, 120)),
    ("Fundus", (33, 45, 83, 120)),
    ("Visual acuity", (120,)),
    ("Eyes, blood", (END_DAY,)),
]

#: Spanish for panel A. It lives here rather than in the shared table because
#: some of its labels must break onto two lines in Spanish to fit -- "Agudeza
#: visual" the margin, "Apertura palpebral" the space left of the high-fat
#: diet's label -- and "Body weight" is shortened to "Peso" for the same
#: reason; the longer "Body weight (g)" of panel B still reaches the shared
#: table first.
PROTOCOL_SPANISH = {
    "Study schedule": "Cronograma",
    "Analysed": "Analizados",
    "Food intake": "Consumo de alimento",
    "Water intake": "Consumo de agua",
    "C57BL/6 mice": "Ratones C57BL/6",
    "Eye drops": "Instilación",
    "Right eye: test solution": "Ojo derecho: solución en estudio",
    "Left eye: saline": "Ojo izquierdo: suero fisiológico",
    "Body weight": "Peso",
    "Fundus": "Fondo de ojo",
    "Visual acuity": "Agudeza\nvisual",
    "Eyes, blood": "Ojos, sangre",
    "Eyelid opening": "Apertura\npalpebral",
    "Lactation": "Lactancia",
    "Standard chow": "Dieta estándar",
}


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
        "stage_stats": pd.read_csv(SRC / "Figure_1_stage_statistics.csv"),
        "stage_omnibus": pd.read_csv(SRC / "Figure_1_stage_omnibus.csv"),
        "rounds_stage": pd.read_csv(SRC / "Figure_1_baseline_by_round_stage.csv"),
        "intake_stats": pd.read_csv(SRC / "Figure_1_intake_statistics.csv"),
        "induction": pd.read_csv(SRC / "Figure_1_induction_tests.csv"),
        "before": pd.read_csv(SRC / "Figure_1_before_high_fat.csv"),
    }
    # The panels print the tests on every measurement; the repeat on the
    # measurements taken before the high-fat diet is read only by the legend.
    D["rounds_stage_all"], D["induction_all"] = D["rounds_stage"], D["induction"]
    D["rounds_stage"] = D["rounds_stage"][D["rounds_stage"]["cohort"] == COHORT]
    D["induction"] = D["induction"][D["induction"]["cohort"] == INDUCTION_COHORT]
    drawn = set(D["cohort"].loc[pc.as_bool(D["cohort"]["in_figure_1"]), "animal_id"])
    D["all_animals"] = D["animals"][D["animals"]["animal_id"].isin(drawn)]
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


def high_fat_label(D) -> dict[str, str]:
    """Panel A's name for the high-fat diet, in English and Spanish: how many
    cages of each stage drawn moved onto it."""
    counts = high_fat_cages(D).query("drawn")["cage_stage"].value_counts()
    groups = [(int(counts[s]), STAGE_TICKS[s]) for s in STAGES if s in counts]
    total = sum(n for n, _ in groups)
    en = " and ".join(f"{n} {tick}" for n, tick in groups)
    es = " y ".join(f"{n} jaula{'s' if n != 1 else ''} {tick}" for n, tick in groups)
    return {
        "en": f"High-fat diet:\n{en} cage{'s' if total != 1 else ''}",
        "es": f"Dieta alta en grasa:\n{es}",
    }


def pair_text(stage_stats, endpoint, g1, g2, cohort=COHORT):
    """The nominal p and its Holm partner for one stage contrast."""
    row = stage_stats[
        (stage_stats["endpoint"] == endpoint)
        & (stage_stats["group1"] == g1)
        & (stage_stats["group2"] == g2)
        & (stage_stats["cohort"] == cohort)
    ]
    if row.empty:
        return "NA"
    r = row.iloc[0]
    return f"{pc.fmt_p(r['p'])}\nHolm {r['p_holm']:.3g}"


def omnibus_text(stage_omnibus, endpoint):
    row = stage_omnibus[
        (stage_omnibus["endpoint"] == endpoint) & (stage_omnibus["cohort"] == COHORT)
    ]
    if row.empty:
        return ""
    r = row.iloc[0]
    return f"Kruskal-Wallis {pc.fmt_p(r['p'])} · q = {r['p_bh_across_endpoints']:.2g}"


def stage_bars(
    ax,
    animals,
    column,
    title,
    ylabel,
    stage_stats,
    stage_omnibus,
    *,
    baseline_zero=False,
    headroom=1.95,
):
    """One bar per stage with every animal on it, and the three contrasts."""
    data = animals[animals["stage"].isin(STAGES)]
    summary = pc.bar_with_points(
        ax, data, column, "stage", STAGES, colors=STAGE_COLORS, marker_by="sex", show_n=False
    )
    ax.set_xticklabels([f"{STAGE_TICKS[s]}\nn = {summary.get(s, {}).get('n', 0)}" for s in STAGES])
    ax.set_ylabel(ylabel)
    pc.titled(ax, title, omnibus_text(stage_omnibus, column), size=5.8, base_pad=10.0)
    values = data[column].dropna()
    if values.empty:
        return
    top = float(values.max())
    floor = min(0.0, float(values.min())) if baseline_zero else float(values.min())
    span = max(top - floor, 1e-9)
    if baseline_zero:
        ax.axhline(0, color=pc.COLORS["ink"], linewidth=0.6, zorder=1)
    for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))):
        pc.bracket(
            ax,
            i,
            j,
            top + span * (0.10 + 0.28 * k),
            pair_text(stage_stats, column, STAGES[i], STAGES[j]),
        )
    ax.set_ylim(floor - 0.06 * span, floor + span * headroom)
    ax.tick_params(axis="x", labelsize=5.8)


def build(D):
    animals, mass = D["animals"], D["mass"]
    baseline, ipgtt, intake = D["baseline"], D["ipgtt"], D["intake"]
    induction, intake_cages = D["induction"], D["intake_cages"]
    stage_stats, stage_omnibus = D["stage_stats"], D["stage_omnibus"]
    rounds_stage, intake_stats = D["rounds_stage"], D["intake_stats"]

    def panel_protocol(ax):
        """The protocol: one row per procedure on an axis of days of life.

        The analysed cohort excludes the two unsuccessful inductions,
        which panel I includes in the denominator.
        """
        everyone = D["all_animals"]
        arm = everyone[everyone["stage"].isin(STAGES)]
        n_stz = int((arm["group"] == "STZ").sum())
        n_control = int((arm["group"] == "Control").sum())
        ink = pc.COLORS["ink"]
        y_diet, y_events, step = 1.0, 1.95, 0.85
        rows = {
            label: y_events + step * (len(PROTOCOL_ROWS) - i)
            for i, (label, _) in enumerate(PROTOCOL_ROWS)
        }
        y_drops = max(rows.values()) + 1.175
        for label, days in PROTOCOL_ROWS:
            y = rows[label]
            ax.plot([0, END_DAY], [y, y], color=pc.COLORS["grid"], linewidth=0.45, zorder=1)
            ax.plot(
                days,
                [y] * len(days),
                linestyle="none",
                marker="v",
                markersize=3.3,
                color=ink,
                markeredgewidth=0,
                zorder=3,
            )
        # The two bars illustrate the allocation for the retinal subset.
        for dy, agent, text in (
            (0.275, "TRE", "Right eye: test solution"),
            (-0.275, "SF", "Left eye: saline"),
        ):
            ax.barh(
                y_drops + dy,
                END_DAY - EYELID_OPENING_DAY,
                left=EYELID_OPENING_DAY,
                height=0.46,
                color=pc.THERAPY_COLORS[agent],
                linewidth=0,
                zorder=2,
            )
            ax.text(
                (EYELID_OPENING_DAY + END_DAY) / 2,
                y_drops + dy,
                text,
                fontsize=5.0,
                color="white",
                fontweight="semibold",
                ha="center",
                va="center_baseline",
                zorder=4,
            )
        # The diet bar, with the injection, the opening of the eyelids and the
        # first move to the high-fat diet pointed onto it. Only some cages
        # moved (high_fat_cages), so from that day the bar splits: the
        # high-fat diet above, standard chow going on below.
        high_fat = high_fat_cages(D).query("drawn")
        high_fat_from = float(high_fat["from_day"].min()) if len(high_fat) else END_DAY
        for start, stop, fill, text, centre in (
            (0, WEANING_DAY, "#F2F4F4", "Lactation", WEANING_DAY / 2),
            (WEANING_DAY, END_DAY, "#D7DBDD", "Standard chow", (WEANING_DAY + high_fat_from) / 2),
        ):
            ax.barh(
                y_diet,
                stop - start,
                left=start,
                height=0.78,
                color=fill,
                edgecolor=ink,
                linewidth=0.6,
                zorder=2,
            )
            ax.text(
                centre,
                y_diet,
                text,
                fontsize=4.4 if start == 0 else 5.0,
                color=ink,
                ha="center",
                va="center",
                linespacing=0.95,
                zorder=4,
            )
        arrows = [
            (STZ_DAY, pc.COLORS["STZ"], "STZ i.p.", "left"),
            (EYELID_OPENING_DAY, ink, "Eyelid opening", "right"),
        ]
        if len(high_fat):
            ax.barh(
                y_diet + 0.195,
                END_DAY - high_fat_from,
                left=high_fat_from,
                height=0.39,
                color="#B2BABB",
                edgecolor=ink,
                linewidth=0.6,
                zorder=3,
            )
            arrows.append((high_fat_from, ink, high_fat_label(D)["en"], "left"))
        bar_top = y_diet + 0.41
        for day, colour, text, side in arrows:
            ax.annotate(
                "",
                xy=(day, bar_top),
                xytext=(day, y_events + 0.4),
                arrowprops=dict(
                    arrowstyle="-|>", color=colour, lw=0.9, mutation_scale=5.5, shrinkA=0, shrinkB=0
                ),
                zorder=5,
            )
            ax.text(
                day - 1.4 if side == "left" else day + 1.4,
                y_events,
                text,
                fontsize=5.0,
                color=ink,
                ha="right" if side == "left" else "left",
                va="center",
                linespacing=0.95,
            )
        # The diet bar names its own segments, so its row is not labelled.
        ax.set_yticks([rows[label] for label, _ in PROTOCOL_ROWS][::-1] + [y_drops])
        ax.set_yticklabels([label for label, _ in PROTOCOL_ROWS][::-1] + ["Eye drops"])
        ax.tick_params(axis="y", length=0, labelsize=5.2, pad=1.5)
        ax.set_ylim(y_diet - 0.58, y_drops + 0.75)
        ax.set_xlim(-1.5, END_DAY + 2.5)
        ax.set_xticks(range(0, END_DAY + 1, 20))
        ax.set_xlabel("Age (days)")
        pc.tidy(ax, grid_axis=None)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, END_DAY)
        pc.titled(
            ax,
            "Study schedule",
            f"Analysed: {n_stz} STZ, {n_control} control",
            size=5.6,
            base_pad=10.0,
        )

    def panel_mass(ax):
        """Body mass against days of life. The axis is the animal's own age, so
        animals that entered the study months apart are superposed correctly."""
        for stage in STAGES:
            sub = mass[mass["stage"] == stage]
            if sub.empty:
                continue
            colour = STAGE_COLORS[stage]
            for _, trace in sub.groupby("animal_id"):
                trace = trace.sort_values("age_days")
                ax.plot(
                    trace["age_days"],
                    trace["body_weight_g"],
                    color=colour,
                    linewidth=0.4,
                    alpha=0.33,
                    zorder=2,
                )
            binned = sub.assign(
                bin=(sub["age_days"] // AGE_BIN_DAYS) * AGE_BIN_DAYS + AGE_BIN_DAYS / 2
            )
            per_animal = binned.groupby(["animal_id", "bin"])["body_weight_g"].mean().reset_index()
            agg = (
                per_animal.groupby("bin")["body_weight_g"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            agg = agg[agg["count"] >= 2]
            ax.plot(
                agg["bin"],
                agg["mean"],
                color=colour,
                linewidth=1.6,
                zorder=4,
                label=f"{STAGE_TICKS[stage]} ({sub['animal_id'].nunique()})",
            )
            ax.fill_between(
                agg["bin"],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=colour,
                alpha=0.17,
                linewidth=0,
                zorder=3,
            )
        ax.set_xlabel("Age (days)")
        ax.set_ylabel("Body weight (g)")
        ax.set_title("Body mass")
        # Young animals are light, so the upper left is the one empty corner.
        ax.legend(loc="upper left", ncol=1, fontsize=5.3)
        pc.tidy(ax)

    def panel_gain(ax):
        stage_bars(
            ax,
            animals,
            "weight_gain_g",
            "Body-weight gain",
            "Weight gain (g)",
            stage_stats,
            stage_omnibus,
            baseline_zero=True,
            headroom=2.05,
        )

    def panel_gain_rate(ax):
        stage_bars(
            ax,
            animals,
            "weight_gain_per_day_g",
            "Weight-gain rate",
            "Weight gain (g/day)",
            stage_stats,
            stage_omnibus,
            baseline_zero=True,
            headroom=2.05,
        )

    def panel_criterion(ax):
        """Every animal the figure draws, against the criterion, ordered within
        its stage. The animals on the wrong side of the line are not here:
        they are listed, with the reason, in Figure_1_cohort.csv."""
        d = animals[animals["stage"].isin(STAGES)].copy()
        d["_k"] = d["stage"].map({s: i for i, s in enumerate(STAGES)})
        d = d.sort_values(["_k", "glycaemia_peak_mgdl"]).reset_index(drop=True)
        for i, r in d.iterrows():
            colour = STAGE_COLORS[r["stage"]]
            ax.scatter(
                i,
                r["glycaemia_peak_mgdl"],
                s=9,
                marker=pc.MARKERS[r["sex"]],
                facecolor="white",
                edgecolor=colour,
                linewidth=0.8,
                zorder=4,
                clip_on=False,
            )
        ax.axhline(
            pc.DIABETES_THRESHOLD_MGDL,
            color=pc.COLORS["threshold"],
            linestyle="--",
            linewidth=0.9,
            zorder=2,
        )
        ax.text(
            len(d) * 0.99,
            pc.DIABETES_THRESHOLD_MGDL,
            "250 mg/dL ",
            fontsize=5.3,
            color=pc.COLORS["threshold"],
            va="top",
            ha="right",
        )
        for stage in STAGES:
            ax.scatter(
                np.nan,
                np.nan,
                s=9,
                facecolor="white",
                edgecolor=STAGE_COLORS[stage],
                linewidth=0.8,
                label=f"{STAGE_TICKS[stage]} ({int((d['stage'] == stage).sum())})",
            )
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))
        ax.set_xticks([])
        ax.set_xlabel("Animals, ordered within stage")
        ax.set_ylabel("Peak fasting glucose (mg/dL)")
        ax.set_title("Peak fasting glycaemia")
        ax.legend(loc="upper left", ncol=1, fontsize=5.1)
        pc.tidy(ax)

    def panel_rounds(ax):
        """Fasting glycaemia per round. A bar and an SD need three animals; a
        stage with fewer at a round is drawn as its points alone."""
        levels = sorted(baseline["round_label"].unique())
        width = 0.26
        for gi, stage in enumerate(STAGES):
            offs = (gi - 1) * width * 1.04
            for ri, rnd in enumerate(levels):
                v = baseline[(baseline["stage"] == stage) & (baseline["round_label"] == rnd)][
                    "glucose_mgdl"
                ].dropna()
                if v.empty:
                    continue
                x = ri + offs
                colour = STAGE_COLORS[stage]
                if v.size >= MIN_UNITS:
                    ax.bar(
                        x,
                        v.mean(),
                        width=width,
                        color=colour,
                        alpha=0.62,
                        edgecolor=colour,
                        linewidth=1.0,
                        zorder=2,
                    )
                    ax.errorbar(
                        x,
                        v.mean(),
                        yerr=v.std(ddof=1),
                        color=colour,
                        linewidth=1.0,
                        capsize=1.5,
                        zorder=4,
                    )
                rng = np.random.default_rng(ri * 10 + gi)
                ax.scatter(
                    x + rng.uniform(-0.07, 0.07, v.size),
                    v,
                    s=3.2,
                    facecolor="white",
                    edgecolor=colour,
                    linewidth=0.5,
                    zorder=5,
                    clip_on=False,
                )
            ax.bar(
                np.nan,
                np.nan,
                color=STAGE_COLORS[stage],
                alpha=0.62,
                edgecolor=STAGE_COLORS[stage],
                label=STAGE_TICKS[stage],
            )
        ax.axhline(
            pc.DIABETES_THRESHOLD_MGDL,
            color=pc.COLORS["threshold"],
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(
            [
                f"{r}\nn = {baseline[baseline['round_label'] == r]['animal_id'].nunique()}"
                for r in levels
            ]
        )
        parts = []
        for rnd in levels:
            row = rounds_stage[
                (rounds_stage["stratum"] == rnd)
                & (rounds_stage["group1"] == "CONTROL")
                & (rounds_stage["group2"] == "DM")
            ]
            if not row.empty:
                parts.append(f"{rnd} {row.iloc[0]['p_holm']:.0e}".replace("e-0", "e-"))
        pc.titled(
            ax,
            "Fasting glycaemia",
            f"Control vs {STAGE_TICKS['DM']}, Holm\n" + " · ".join(parts) if parts else "",
            size=5.4,
        )
        ax.set_ylim(0, baseline["glucose_mgdl"].max() * 1.30)
        ax.set_xlabel("Assessment round")
        ax.set_ylabel("Fasting glucose (mg/dL)")
        ax.legend(loc="upper left", ncol=3, fontsize=5.2)
        pc.tidy(ax)

    def panel_curves(ax):
        for stage in STAGES:
            sub = ipgtt[ipgtt["stage"] == stage]
            if sub.empty:
                continue
            agg = (
                sub.groupby(["animal_id", "time_min"])["glucose_mgdl"]
                .mean()
                .reset_index()
                .groupby("time_min")["glucose_mgdl"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            agg = agg[(agg["count"] >= 2) & (agg["time_min"] <= COMMON_WINDOW)]
            colour = STAGE_COLORS[stage]
            ax.plot(
                agg["time_min"],
                agg["mean"],
                color=colour,
                marker="o",
                markersize=2.6,
                linewidth=1.4,
                markerfacecolor="white",
                markeredgewidth=0.7,
                zorder=4,
                label=f"{STAGE_TICKS[stage]} ({sub['animal_id'].nunique()})",
            )
            ax.fill_between(
                agg["time_min"],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=colour,
                alpha=0.15,
                linewidth=0,
                zorder=3,
            )
        # From zero, which leaves the bottom of the panel empty for the key:
        # the DM1 curve fills the top of it from the first sample.
        ax.set_ylim(0, ax.get_ylim()[1])
        ax.set_xlabel("Time after glucose load (min)")
        ax.set_ylabel("Blood glucose (mg/dL)")
        ax.set_title("IPGTT")
        # Two columns fill column by column, so the third stage is moved to
        # second place to make the key read in stage order across the rows.
        handles, labels = ax.get_legend_handles_labels()
        order = [0, 2, 1] if len(handles) == 3 else list(range(len(handles)))
        ax.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            loc="lower right",
            ncol=2,
            fontsize=5.2,
        )
        pc.tidy(ax)

    def panel_auc(ax):
        stage_bars(
            ax,
            animals,
            "final_auc_0_60",
            "IPGTT AUC",
            "AUC (mg/dL x min)",
            stage_stats,
            stage_omnibus,
            baseline_zero=True,
            headroom=2.05,
        )

    def panel_induction(ax):
        """Induction success by sex. This is the one claim in the figure that
        is about the injection rather than the stage, so it keeps the
        induction grouping, and it is the one panel that counts the animals
        the criterion removes, because they are its failures. It is restricted
        to neonatal exposure. STZ2m used a separate protocol."""
        sexes = ["Female", "Male"]
        everyone = D["induction_animals"]
        stz = everyone[
            (everyone["group"] == "STZ")
            & everyone["stage"].isin(STAGES)
            & (
                ~everyone["animal_id"].isin(pc.ANIMAL_EXCLUSIONS)
                | everyone["animal_id"].isin(pc.INDUCTION_FAILURES)
            )
        ]
        conf = [
            int(((stz["sex"] == s) & pc.as_bool(stz["confirmed_hyperglycaemic"])).sum())
            for s in sexes
        ]
        fail = [
            int(((stz["sex"] == s) & ~pc.as_bool(stz["confirmed_hyperglycaemic"])).sum())
            for s in sexes
        ]
        x = np.arange(len(sexes))
        ax.bar(
            x,
            conf,
            width=0.55,
            color=pc.COLORS["STZ"],
            alpha=0.85,
            edgecolor=pc.COLORS["STZ"],
            linewidth=1.1,
            label="Above glucose criterion",
        )
        ax.bar(
            x,
            fail,
            width=0.55,
            bottom=conf,
            color="#9AA5A8",
            alpha=0.9,
            edgecolor="#5D6D7E",
            linewidth=1.1,
            label="Below glucose criterion",
        )
        for i, (c, f) in enumerate(zip(conf, fail)):
            ax.text(
                i,
                c / 2,
                f"{c}",
                ha="center",
                va="center",
                fontsize=6.6,
                color="white",
                fontweight="bold",
            )
            if f:
                ax.text(
                    i,
                    c + f / 2,
                    f"{f}",
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color=pc.COLORS["ink"],
                )
            ax.text(
                i,
                c + f + 0.25,
                f"{100 * c / (c + f):.0f}%",
                ha="center",
                va="bottom",
                fontsize=5.9,
                color=pc.COLORS["annot"],
            )
        r = induction.iloc[0]
        # With no failure in one sex the odds ratio is infinite, and printing
        # "OR = inf" would read as an effect size; the legend says why it is
        # absent.
        odds = f" · OR = {r['odds_ratio']:.1f}" if np.isfinite(r["odds_ratio"]) else ""
        pc.titled(
            ax,
            "Glucose criterion",
            f"Fisher exact {pc.fmt_p(r['p'])}{odds}",
            size=pc.STAT_SIZE,
            base_pad=10.0,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(sexes)
        ax.set_ylabel("STZ animals")
        ax.set_ylim(0, max(np.array(conf) + np.array(fail)) * 1.52)
        ax.legend(loc="upper left", ncol=1, fontsize=5.3)
        pc.tidy(ax)

    def panel_intake(kind):
        def draw(ax):
            """One thin line per cage, coloured by the cage's stage, under the
            mean and band of every stage with at least three cages. A stage
            with fewer is its cages alone, dashed, and is not tested."""
            drawn = intake_cages[pc.as_bool(intake_cages["drawn"])]
            stage_of = drawn.set_index("cage_id")["cage_stage"]
            sub = intake[
                (intake["kind"] == kind)
                & pc.as_bool(intake["in_age_curve"])
                & intake["cage_id"].isin(stage_of.index)
            ].copy()
            sub["stage"] = sub["cage_id"].map(stage_of)
            n_cages = sub.groupby("stage")["cage_id"].nunique()
            for cage_id, cage in sub.groupby("cage_id"):
                stage = cage["stage"].iloc[0]
                cage = cage.sort_values("age_days")
                few = n_cages.get(stage, 0) < MIN_UNITS
                ax.plot(
                    cage["age_days"],
                    cage["value"],
                    color=STAGE_COLORS[stage],
                    linewidth=1.0 if few else 0.6,
                    alpha=0.9 if few else 0.45,
                    linestyle=(0, (3, 1.6)) if few else "-",
                    zorder=2,
                )
            for stage in STAGES:
                g = sub[sub["stage"] == stage]
                n = int(n_cages.get(stage, 0))
                if n == 0:
                    continue
                colour = STAGE_COLORS[stage]
                if n < MIN_UNITS:
                    ax.plot(
                        [],
                        [],
                        color=colour,
                        linewidth=1.0,
                        linestyle=(0, (3, 1.6)),
                        label=f"{STAGE_TICKS[stage]} ({n} cage{'s' if n > 1 else ''})",
                    )
                    continue
                binned = g.assign(
                    bin=(g["age_days"] // AGE_BIN_DAYS) * AGE_BIN_DAYS + AGE_BIN_DAYS / 2
                )
                per_cage = binned.groupby(["cage_id", "bin"])["value"].mean().reset_index()
                agg = per_cage.groupby("bin")["value"].agg(["mean", "std", "count"]).reset_index()
                keep = agg[agg["count"] >= 2]
                ax.plot(
                    keep["bin"],
                    keep["mean"],
                    color=colour,
                    linewidth=1.9,
                    zorder=4,
                    label=f"{STAGE_TICKS[stage]} ({n} cages)",
                )
                ax.fill_between(
                    keep["bin"],
                    keep["mean"] - keep["std"],
                    keep["mean"] + keep["std"],
                    color=colour,
                    alpha=0.16,
                    linewidth=0,
                    zorder=3,
                )
            row = intake_stats[intake_stats["endpoint"] == f"{kind}_intake"]
            note = (
                pc.p_text(row.iloc[0]["raw_p"], row.iloc[0]["adjusted_p"]) if not row.empty else ""
            )
            pc.titled(ax, KIND_TITLE[kind], note, size=5.8, base_pad=10.0)
            lo, hi = ax.get_ylim()
            ax.set_ylim(0, hi * INTAKE_HEADROOM[kind])
            ax.set_xlabel("Age (days)")
            ax.set_ylabel(KIND_LABEL[kind])
            ax.legend(loc="upper right", ncol=1, fontsize=5.1)
            pc.tidy(ax)

        return draw

    def panel_intake_stage(ax):
        """Mean intake per cage by stage, as a fold of the control cages.

        Food and water have different units and cannot share an axis, so both
        are divided by the mean of the control cages. The cages and the
        per-cage values are exactly those J and K draw and test."""
        tested = intake_cages[pc.as_bool(intake_cages["in_contrast"])]
        shown = [s for s in STAGES if (tested["cage_stage"] == s).any()]
        width = 0.26
        for ki, kind in enumerate(("food", "water")):
            reference = tested.loc[tested["cage_stage"] == "CONTROL", f"{kind}_mean"].mean()
            if not np.isfinite(reference) or reference == 0:
                continue
            for si, stage in enumerate(shown):
                v = (
                    tested.loc[tested["cage_stage"] == stage, f"{kind}_mean"].dropna().to_numpy()
                    / reference
                )
                if v.size < MIN_UNITS:
                    continue
                x = ki + (si - (len(shown) - 1) / 2) * width * 1.05
                colour = STAGE_COLORS[stage]
                ax.bar(
                    x,
                    v.mean(),
                    width=width,
                    color=colour,
                    alpha=0.62,
                    edgecolor=colour,
                    linewidth=1.0,
                    zorder=2,
                )
                ax.errorbar(
                    x,
                    v.mean(),
                    yerr=v.std(ddof=1),
                    color=colour,
                    linewidth=1.0,
                    capsize=1.5,
                    zorder=4,
                )
                rng = np.random.default_rng(ki * 7 + si)
                ax.scatter(
                    x + rng.uniform(-0.07, 0.07, v.size),
                    v,
                    s=5.0,
                    facecolor="white",
                    edgecolor=colour,
                    linewidth=0.7,
                    zorder=5,
                    clip_on=False,
                )
        for stage in shown:
            ax.bar(
                np.nan,
                np.nan,
                color=STAGE_COLORS[stage],
                alpha=0.62,
                edgecolor=STAGE_COLORS[stage],
                label=STAGE_TICKS[stage],
            )
        ax.axhline(1.0, color=pc.COLORS["ink"], linewidth=0.7, zorder=1)
        lines = []
        for kind in ("food", "water"):
            row = intake_stats[intake_stats["endpoint"] == f"{kind}_intake"]
            if not row.empty:
                lines.append(
                    f"{kind.capitalize()} "
                    + pc.p_text(row.iloc[0]["raw_p"], row.iloc[0]["adjusted_p"])
                )
        pc.titled(ax, "Intake by stage", "\n".join(lines), size=5.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Food", "Water"])
        ax.set_ylabel("Fold of control cages")
        ax.set_xlim(-0.55, 1.55)
        lo, hi = ax.get_ylim()
        ax.set_ylim(0, hi * 1.30)
        ax.legend(loc="upper left", ncol=3, fontsize=5.2)
        pc.tidy(ax)

    return {
        "A": panel_protocol,
        "B": panel_mass,
        "C": panel_gain,
        "D": panel_gain_rate,
        "E": panel_criterion,
        "F": panel_rounds,
        "G": panel_curves,
        "H": panel_auc,
        "I": panel_induction,
        "J": panel_intake("food"),
        "K": panel_intake("water"),
        "L": panel_intake_stage,
    }


def legend_text(D, spanish=False) -> str:
    """Use the same denominators and comparison families as the panels."""
    counts = D["animals"].groupby("stage").size()
    cohort = ", ".join(f"{STAGE_TICKS[k]} {counts[k]}" for k in STAGES)
    fisher = D["induction"].iloc[0]
    treated = D["induction_animals"].query("group == 'STZ'")
    success = f"{pc.as_bool(treated.confirmed_hyperglycaemic).sum()}/{len(treated)}"
    cages = D["intake_stats"].set_index("endpoint")
    food, water = (cages.loc[f"{k}_intake"] for k in ("food", "water"))
    switch = high_fat_cages(D).query("drawn")
    days = ", ".join(str(int(x)) for x in switch.from_day)
    if spanish:
        return (
            f"Figura 1. Glucemia, crecimiento y consumo tras la exposición neonatal a estreptozotocina (STZ).\n\n"
            f"(A) Cronograma esquemático. Cohorte analizada ({cohort}). Los grupos DM1 y DM2 son categorías del estudio. "
            f"El destete se indica el día 21. Las gotas se iniciaron al abrirse los párpados (días 12–14). Se muestra la asignación ocular de los seis animales de la Figura 2. "
            f"Las cuatro jaulas DM2 indicadas comenzaron la dieta alta en grasa a los {days} días. Las edades reales al final del seguimiento variaron.\n"
            "(B) Peso por edad. Las líneas finas representan animales y las bandas indican una desviación estándar (DE) en intervalos de siete días. "
            "(C, D) Aumento de peso total y por día. (E) Glucemia máxima en ayunas. (F) Glucemia por ronda de evaluación de cada animal. "
            "(G) Curvas de tolerancia a la glucosa tras inyección intraperitoneal (IPGTT), promediadas por animal y luego por grupo. "
            "(H) Área bajo la curva de la última prueba válida entre 0 y 60 min. El límite del glucómetro fue 600 mg/dL.\n"
            f"(I) {success} animales tratados con STZ superaron 250 mg/dL. Se incluyen 2B4 y 4B1 en el denominador. Prueba exacta de Fisher por sexo, p = {fisher.p:.3g}.\n"
            f"(J, K) Consumo diario por jaula con dieta estándar. Se compararon {int(food.n1)} jaulas control y {int(food.n2)} DM2. Las jaulas mixtas 2B y 3C se asignaron a control. "
            "La jaula DM1 se muestra sólo como referencia. (L) Promedios por jaula relativos a la media de las jaulas control.\n"
            "Los círculos representan hembras y los triángulos machos en C–E y H. Las barras en C, D, F, H y L indican la media ± DE con tres o más unidades. Prueba de Kruskal–Wallis con aproximación de chi cuadrado y ajuste de Benjamini–Hochberg entre variables. "
            "Pruebas bilaterales exactas de Mann–Whitney con ajuste de Holm dentro de cada variable o ronda y entre los dos consumos.\n"
        )
    return (
        "Figure 1. Glucose, growth and intake after neonatal streptozotocin (STZ) exposure.\n\n"
        f"(A) Schematic schedule for the analysed cohort ({cohort}). DM1 and DM2 are study labels. "
        "Weaning is shown at day 21. Drops began at eye opening (days 12–14). The eye assignments illustrate the six mice in Figure 2. "
        f"The four DM2 cages shown switched to a high-fat diet at ages {days} days. Actual follow-up varied.\n"
        "(B) Body mass by age. Thin lines show mice. Bands show one standard deviation (SD) in seven-day bins. "
        "(C, D) Total and daily weight gain. (E) Peak fasting glucose. (F) Fasting glucose by each animal’s assessment round. "
        "(G) Intraperitoneal glucose tolerance test (IPGTT) curves averaged within mouse and then across mice. "
        "(H) Area under the last valid 0–60 min curve. The meter capped readings at 600 mg/dL.\n"
        f"(I) Fasting glucose exceeded 250 mg/dL in {success} exposed mice. The denominator includes 2B4 and 4B1. Fisher’s exact test by sex gave p = {fisher.p:.3g}.\n"
        f"(J, K) Daily food and water intake during standard feeding. We compared {int(food.n1)} control and {int(food.n2)} DM2 cages. "
        "Mixed cages 2B and 3C counted as controls. The single DM1 cage is shown for context. "
        f"(L) Cage means relative to the control mean. Holm-adjusted p = {food.p_holm:.4f} for food and {water.p_holm:.4f} for water.\n"
        "Circles indicate females and triangles indicate males in C–E and H. Bars in C, D, F, H and L show mean ± SD where at least three units contribute. Kruskal–Wallis tests used the chi-square approximation and Benjamini–Hochberg adjustment across endpoints. "
        "Exact two-sided Mann–Whitney tests used Holm adjustment within each endpoint or round and across the two intake measures.\n"
    )


def main() -> int:
    pc.use_paper_style()
    D = load()
    builders = build(D)
    order = list(builders)

    # The grid and the margins are those of the twelve-panel figure, so every
    # panel keeps its size; the protocol fills the cell the former
    # age-at-termination panel left.
    fig, axes = pc.plt.subplots(4, 3, figsize=(pc.PAGE_WIDTH_MM * pc.MM, 236 * pc.MM))
    for letter, ax in zip(order, axes.ravel()):
        builders[letter](ax)
        pc.panel_label(ax, letter)
    for ax in axes.ravel()[len(order) :]:
        ax.remove()
    fig.subplots_adjust(left=0.072, right=0.99, top=0.965, bottom=0.042, wspace=0.36, hspace=0.50)

    pc.clear_panel_labels(fig)
    written = pc.save_figure(fig, DIR / "Figure_1")
    # The protocol's rows need the height its cell has in the figure; at the
    # common panel size the text overruns the bars.
    written += pc.render_panels(
        builders, DIR / "panels", "Figure_1", size_mm=(54.0, 42.0), sizes={"A": (57.0, 51.5)}
    )
    label = high_fat_label(D)
    changed = sp.translate_figure(fig, extra={**PROTOCOL_SPANISH, label["en"]: label["es"]})
    pc.clear_panel_labels(fig)
    written += pc.save_figure(fig, DIR / "Figure_1_spanish")
    pc.plt.close(fig)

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
