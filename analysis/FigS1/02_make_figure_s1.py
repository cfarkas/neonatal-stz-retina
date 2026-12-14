#!/usr/bin/env python3
"""Render S1A-E systemic chemistry, S1F availability and S1G-H fat/insulin."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402
import spanish_panel_text as sp  # noqa: E402

FIG = "FigS1"
DIR = pc.figure_dir(FIG)
SRC = DIR / "source_data"

CONTRAST = ["CONTROL", "DM"]
PRIMARY = f"primary: C57BL/6, Control vs {pc.STAGE_TICKS['DM']}"
ANALYTES = {
    "cholesterol_mgdl": ("A", "Total cholesterol (mg/dL)", "Total cholesterol"),
    "triglycerides_mgdl": ("B", "Triglycerides (mg/dL)", "Triglycerides"),
    "ldl_mgdl": ("C", "LDL cholesterol (mg/dL)", "LDL cholesterol"),
    "hdl_mgdl": ("D", "HDL cholesterol (mg/dL)", "HDL cholesterol"),
    "glycosuria_mgdl": ("E", "Glycosuria (mg/dL)", "Glycosuria"),
    "adipose_mass_g": ("G", "Fat mass (g)", "Visceral fat mass"),
    "insulin_ng_per_ml": ("H", "Insulin (ng/mL)", "Serum insulin"),
}


def build(df, stats, availability):
    contrast = df[pc.as_bool(df["in_contrast"])]

    def analyte_panel(analyte):
        ylabel, title = ANALYTES[analyte][1], ANALYTES[analyte][2]

        def draw(ax):
            sub = contrast.dropna(subset=[analyte])
            # A bar and an SD need three animals; a smaller group is drawn as
            # its points alone, in the same place and the same style.
            counts = sub.groupby("stage")[analyte].count()
            big = [s for s in CONTRAST if counts.get(s, 0) >= 3]
            pc.bar_with_points(
                ax,
                sub[sub["stage"].isin(big)],
                analyte,
                "stage",
                CONTRAST,
                colors=pc.STAGE_COLORS,
                marker_by="sex",
                show_n=False,
            )
            rng = np.random.default_rng(1)
            for i, level in enumerate(CONTRAST):
                if level in big:
                    continue
                for sex, part in sub[sub["stage"] == level].groupby("sex"):
                    v = part[analyte].dropna().to_numpy(dtype=float)
                    ax.scatter(
                        i + rng.uniform(-0.14, 0.14, v.size),
                        v,
                        s=7.0,
                        marker=pc.MARKERS.get(sex, "o"),
                        facecolor="white",
                        edgecolor=pc.STAGE_COLORS[level],
                        linewidth=0.8,
                        zorder=5,
                        clip_on=False,
                    )
            ticks = [f"{pc.STAGE_TICKS[s]}\nn = {int(counts.get(s, 0))}" for s in CONTRAST]
            ax.set_xticks(range(len(CONTRAST)))
            ax.set_xticklabels(ticks)
            ax.set_xlim(-0.6, len(CONTRAST) - 0.4)
            ax.set_ylabel(ylabel)
            # The two groups are named on the axis, so the statistic carries
            # only its two numbers and stays inside the width of the panel.
            note = ""
            row = stats[(stats["analyte"] == analyte) & (stats["cohort"] == PRIMARY)]
            if not row.empty:
                r = row.iloc[0]
                note = (
                    pc.p_text(r["raw_p"], r["adjusted_p"], adjusted_label="Holm")
                    if bool(r["interpretable"])
                    else f"not tested · smallest group {int(r['smaller_group'])}"
                )
            pc.titled(ax, title, note, size=5.7, base_pad=10.0)
            values = sub[analyte].dropna()
            top = float(values.max()) if len(values) else 1.0
            floor = min(0.0, float(values.min())) if len(values) else 0.0
            ax.set_ylim(floor - 0.05 * (top - floor), top * 1.10)
            ax.tick_params(axis="x", labelsize=5.5)

        return draw

    def panel_availability(ax):
        """Why the sex split was abandoned, as counts per cell."""
        rows = availability[availability["grouping"] == "stage x sex"]
        cells = [c.rsplit(" ", 1)[0] for c in rows.iloc[0]["cells"].split(";")]
        matrix = np.array(
            [
                [int(part.rsplit(" ", 1)[1]) for part in r["cells"].split(";")]
                for _, r in rows.iterrows()
            ],
            dtype=float,
        )
        labels = [c.replace("Control ", "Control\n").replace("DM2 ", "DM2\n") for c in cells]
        image = ax.imshow(matrix, cmap="YlOrBr", aspect="auto", vmin=0, vmax=max(matrix.max(), 1))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = int(matrix[i, j])
                ax.text(
                    j,
                    i,
                    f"{value}",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="white" if value > matrix.max() * 0.6 else pc.COLORS["ink"],
                    fontweight="bold" if value < 3 else "normal",
                )
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=5.4)
        ax.set_yticks(range(len(rows)))
        short = {
            "cholesterol_mgdl": "Cholesterol",
            "triglycerides_mgdl": "Triglycerides",
            "ldl_mgdl": "LDL",
            "hdl_mgdl": "HDL",
            "glycosuria_mgdl": "Urine glucose",
            "adipose_mass_g": "Fat mass",
            "insulin_ng_per_ml": "Insulin",
        }
        ax.set_yticklabels([short[a] for a in rows["analyte"]], fontsize=5.7)
        ax.set_title("Sample sizes by sex", pad=9.0)
        pc.stat_text(ax, 0.5, 1.015, "animals per cell", va="bottom", size=5.2)
        ax.grid(False)
        bar = ax.figure.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
        bar.ax.tick_params(labelsize=5.2)

    builders = {letter: analyte_panel(a) for a, (letter, _, _) in ANALYTES.items()}
    builders["F"] = panel_availability
    return builders


def legend_text(stats, spanish=False) -> str:
    primary = stats[stats["cohort"] == PRIMARY]
    tested = primary[pc.as_bool(primary["interpretable"])]
    rows = []
    for analyte, (letter, unit, title) in ANALYTES.items():
        r = primary[primary.analyte == analyte].iloc[0]
        row = (
            f"({letter}) {unit}, n={int(r.n1)} vs {int(r.n2)}, "
            f"median={r.median1:.4g} vs {r.median2:.4g}, "
        )
        row += (
            f"p={r.p:.4g}, Holm={r.p_holm:.4g}, BH q={r.p_bh_across_analytes:.4g}."
            if r.interpretable
            else "descriptive; fewer than three animals in a group."
        )
        rows.append(row)
    details = "\n".join(rows)
    if spanish:
        names = {
            "Total cholesterol": "Colesterol total",
            "Triglycerides": "Triglicéridos",
            "LDL cholesterol": "Colesterol LDL",
            "HDL cholesterol": "Colesterol HDL",
            "Glycosuria": "Glucosuria",
            "Visceral fat mass": "Masa grasa visceral",
            "Serum insulin": "Insulina sérica",
            "Fat mass": "Masa grasa",
            "Insulin": "Insulina",
        }
        for en, es in names.items():
            details = details.replace(en, es)
        details = details.replace("median=", "mediana=").replace(
            "descriptive; fewer than three animals in a group.",
            "descriptivo; menos de tres animales en un grupo.",
        )
        intro = (
            "Figura S1. Mediciones sistémicas en controles y DM2.\n\n"
            "Cada punto representa un animal. Las barras indican la media ± DE. Los círculos representan hembras y los triángulos machos. "
            "(F) Número de animales con datos por grupo y sexo. Los tres controles con datos exclusivos de laboratorio contribuyen según la prueba disponible. "
            "Se excluyó la insulina de 11A2. Los resultados de DM1 se conservan en las tablas. "
            "En algunas muestras el colesterol LDL superó el colesterol total. Los valores originales se conservan para verificación. "
            f"Pruebas bilaterales exactas de Mann–Whitney con ajustes de Holm y Benjamini–Hochberg (BH) para {len(tested)} variables. Se presentan primero los controles.\n\n"
        )
    else:
        intro = (
            "Supplementary Figure 1. Systemic measurements in controls and DM2 mice.\n\n"
            "Each point represents one animal. Bars show mean ± SD. Circles indicate females and triangles indicate males. "
            "(F) Animals with observations by group and sex. Three assay-only controls contribute where measurements were available. "
            "The insulin analysis excludes 11A2. DM1 observations remain in the source tables. "
            "LDL cholesterol exceeded total cholesterol in several samples. The original values are retained pending verification. "
            f"Exact two-sided Mann–Whitney tests with Holm and Benjamini–Hochberg (BH) adjustments across {len(tested)} endpoints. Controls are listed first.\n\n"
        )
    return intro + details + "\n"


def main() -> int:
    pc.use_paper_style()
    df = pd.read_csv(SRC / "Figure_S1_animal_values.csv")
    stats = pd.read_csv(SRC / "Figure_S1_statistics.csv")
    availability = pd.read_csv(SRC / "Figure_S1_availability.csv")
    builders = build(df, stats, availability)
    order = list("ABCDEFGH")

    fig, axes = pc.plt.subplots(3, 3, figsize=(pc.PAGE_WIDTH_MM * pc.MM, 183 * pc.MM))
    key = axes.ravel()[-1]
    key.set_axis_off()
    for label in ("Female", "Male"):
        key.plot(
            [],
            [],
            linestyle="none",
            marker=pc.MARKERS[label],
            markerfacecolor="white",
            markeredgecolor=pc.COLORS["ink"],
            markersize=4,
            label=label,
        )
    key.legend(loc="center", frameon=False, fontsize=7)
    for letter, ax in zip(order, axes.ravel()):
        builders[letter](ax)
        pc.panel_label(ax, letter)
    fig.subplots_adjust(left=0.078, right=0.975, top=0.935, bottom=0.085, wspace=0.40, hspace=0.58)

    pc.clear_panel_labels(fig)
    written = pc.save_figure(fig, DIR / "Figure_S1")
    written += pc.render_panels(builders, DIR / "panels", "Figure_S1", size_mm=(58.0, 48.0))
    changed = sp.translate_figure(fig)
    pc.clear_panel_labels(fig)
    written += pc.save_figure(fig, DIR / "Figure_S1_spanish")
    pc.plt.close(fig)

    pc.ensure(DIR / "legends")
    for name, spanish in (("Figure_S1_LEGEND.txt", False), ("Figure_S1_LEGEND_spanish.txt", True)):
        path = DIR / "legends" / name
        path.write_text(legend_text(stats, spanish), encoding="utf-8")
        written.append(path)

    pc.write_receipt(
        FIG,
        __file__,
        inputs={"source_data": str(SRC)},
        outputs=written,
        notes={"spanish_text_artists_changed": changed},
    )
    print(f"wrote {len(written)} files; {changed} text artists translated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
