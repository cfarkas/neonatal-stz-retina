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
    "adipose_mass_g": ("G", "Fat mass (g)", "Gonadal fat mass"),
    "insulin_ng_per_ml": ("H", "Insulin (ng/mL)", "Serum insulin"),
}


# Cross-assay inconsistencies preclude inference for the cholesterol values.
# Preserve every measurement and the original seven-test Holm adjustment.
CHOLESTEROL = {"cholesterol_mgdl", "ldl_mgdl", "hdl_mgdl"}


def build(df, stats, availability):
    contrast = df[pc.as_bool(df["in_contrast"])]

    def analyte_panel(analyte):
        unit, title = ANALYTES[analyte][1:]

        def draw(ax):
            r = stats[(stats.analyte == analyte) & (stats.cohort == PRIMARY)].iloc[0]
            pc.grouped_points(ax, contrast, analyte, CONTRAST)
            ax.set_ylabel(unit.rsplit("(", 1)[-1].rstrip(")"))
            pc.heading(
                ax,
                title,
                (
                    pc.p_label(r.p_holm, "Holm P")
                    if r.interpretable and analyte not in CHOLESTEROL
                    else "Descriptive"
                ),
            )

        return draw

    def panel_availability(ax):
        """The counts are printed, so the intensity scale needs no colour bar."""
        from matplotlib.colors import LinearSegmentedColormap

        rows = availability[availability["grouping"] == "stage x sex"]
        cells = [c.rsplit(" ", 1)[0] for c in rows.iloc[0]["cells"].split(";")]
        matrix = np.array(
            [
                [int(part.rsplit(" ", 1)[1]) for part in r["cells"].split(";")]
                for _, r in rows.iterrows()
            ],
            dtype=float,
        )
        labels = [
            c.replace("Control ", "Control\n").replace("DM2 ", "DM2\n") for c in cells
        ]
        cmap = LinearSegmentedColormap.from_list(
            "number", ["#fcfcfa", "#a6badb", "#6684bf", "#302a72"]
        )
        ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=max(matrix.max(), 1))
        ax.set_xticks(np.arange(0.5, len(labels) - 1), minor=True)
        ax.set_yticks(np.arange(0.5, len(rows) - 1), minor=True)
        ax.set_axisbelow(False)
        ax.grid(which="minor", color="white", lw=0.65)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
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
                    color="white" if value > matrix.max() * 0.6 else "black",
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
        pc.heading(ax, "Sample sizes by sex", "Mice with measurements")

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
        if analyte in CHOLESTEROL:
            row += "descriptive only."
        elif r.interpretable:
            row += f"p={r.p:.4g}, Holm={r.p_holm:.4g}."
        else:
            row += "descriptive, fewer than three animals in a group."
        rows.append(row)
    details = "\n".join(rows)
    if spanish:
        names = {
            "descriptive only.": "solo descriptivo.",
            "Total cholesterol": "Colesterol total",
            "Triglycerides": "Triglicéridos",
            "LDL cholesterol": "Colesterol LDL",
            "HDL cholesterol": "Colesterol HDL",
            "Glycosuria": "Glucosuria",
            "Gonadal fat mass": "Masa de grasa gonadal",
            "Serum insulin": "Insulina sérica",
            "Fat mass": "Masa grasa",
            "Insulin": "Insulina",
        }
        for en, es in names.items():
            details = details.replace(en, es)
        details = details.replace("median=", "mediana=").replace(
            "descriptive, fewer than three animals in a group.",
            "descriptivo, menos de tres animales en un grupo.",
        )
        intro = (
            "Figura S1. Mediciones sistémicas en controles y DM2.\n\n"
            "Cada punto representa un animal. Las líneas negras indican la media ± DE. Los círculos representan hembras y los triángulos machos. "
            "(F) Número de animales con datos por grupo y sexo. Los tres controles con datos exclusivos de laboratorio contribuyen según la prueba disponible. "
            "Se excluyó la insulina de 11A2. Los resultados de DM1 se conservan en las tablas. "
            "El LDL superó el colesterol total en 4 de 12 ratones y la suma de LDL y HDL superó el total en 7 de 10. Los paneles A, C y D muestran solo los datos descriptivos. "
            f"Pruebas bilaterales exactas de Mann–Whitney con ajuste de Holm para {len(tested)} variables. Se presentan primero los controles.\n\n"
        )
    else:
        intro = (
            "Figure S1. Terminal measurements in control and DM2 mice.\n\n"
            "Each point represents one animal. Black lines show the mean ± SD. Circles indicate females and triangles indicate males. "
            "(F) Animals with observations by group and sex. Three assay-only controls contribute where measurements were available. "
            "The insulin analysis excludes 11A2. DM1 observations remain in the source tables. "
            "LDL exceeded total cholesterol in 4 of 12 mice and LDL plus HDL exceeded total cholesterol in 7 of 10. Panels A, C and D are descriptive. "
            f"Exact two-sided Mann–Whitney tests with Holm adjustment across {len(tested)} endpoints. Controls are listed first.\n\n"
        )
    return intro + details + "\n"


def main() -> int:
    pc.use_paper_style()
    df = pd.read_csv(SRC / "Figure_S1_animal_values.csv")
    stats = pd.read_csv(SRC / "Figure_S1_statistics.csv")
    availability = pd.read_csv(SRC / "Figure_S1_availability.csv")
    builders = build(df, stats, availability)
    order = list("ABCDEFGH")

    # A complete 4 x 2 grid keeps the lipid measurements on one row.
    # Allow extra space for the seven assay names to the left of F.
    fig = pc.sheet(110)
    for j, letter in enumerate(order):
        row, col = divmod(j, 4)
        left, width = [(12, 28), (54, 28), (96, 28), (138, 28)][col]
        if letter == "E":
            width = 25.5
        if letter == "F":
            left, width = 55, 29
        ax = pc.add_axes_mm(fig, left, 10 + row * 50, width, 32)
        builders[letter](ax)
        pc.panel_label(ax, letter, dx=(2 + col * 42 - left) / width, dy=1.088)
    pc.plot_key(pc.add_axes_mm(fig, 3, 101.5, 164, 7), stages=())
    written = pc.save_figure(fig, DIR / "Figure_S1", master=True)
    changed = sp.translate_figure(
        fig,
        extra={
            "Mean ± SD": "Media ± DE",
            "Fat mass": "Masa grasa",
            "Insulin": "Insulina",
            "Gonadal fat mass": "Masa de grasa gonadal",
            "Mice with measurements": "Ratones con datos",
            "Descriptive": "Descriptivo",
            "Sample sizes by sex": "Tamaño muestral por sexo",
        },
        decimals=True,
    )
    written += pc.save_figure(fig, DIR / "Figure_S1_spanish", master=True)
    pc.plt.close(fig)
    written += pc.render_panels(builders, DIR / "panels", "Figure_S1", size_mm=(55, 43))
    pc.ensure(DIR / "legends")
    for name, spanish in (
        ("Figure_S1_LEGEND.txt", False),
        ("Figure_S1_LEGEND_spanish.txt", True),
    ):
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
