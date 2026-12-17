#!/usr/bin/env python3
"""Figure 2, stage 02: measuring the retina of the model.

  A  representative immunohistochemistry, vehicle eye, one animal per stage:
     DAPI with the mapped layers, GFAP, Na+/K+-ATPase and GLUT1 (GLUT1 panel)
     and GLUT8 (the same animal's GLUT8-panel section); each channel on one
     display range across the three groups
  B  GCL–ONL thickness by animal, Control vs DM1 vs DM2
  C  laminar profile of GFAP
  D  laminar profile of Na+/K+-ATPase
  E  laminar profile of GLUT1
  F  laminar profile of GLUT8

Every value is the vehicle (saline) eye of one animal (stage 01).

Outputs
-------
  Figure_2{,_spanish}.{pdf,png}
  panels/Figure_2_panel_{A..F}.{pdf,png}     English only
  legends/Figure_2_LEGEND{,_spanish}.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402
import spanish_panel_text as sp  # noqa: E402

FIG = "Fig2"
DIR = pc.figure_dir(FIG)
SRC = DIR / "source_data"
RAW = DIR / "representatives"
STEM = "Figure_2"
INK = "black"
STAGES = pc.STAGE_ORDER
TILE_UM = (180.0, 215.0)  # width, height of a micrograph tile
# (channel in the section file, column title, colour, antibody panel)
CHANNELS = [
    ("dapi", "DAPI · layers", "#3B6FE8", "G1"),
    ("gfap", "GFAP", "#19A979", "G1"),
    ("atpase", "Na⁺/K⁺-ATPase", "#C2185B", "G1"),
    ("transporter", "GLUT1", "#E8743B", "G1"),
    ("transporter", "GLUT8", "#B8860B", "G8"),
]
PANELS = ("G1", "G8")
LAYER_SPAN = {layer: i for i, layer in enumerate(pc.RETINAL_LAYERS)}
#: The thickness panel sits under the DAPI column because thickness is read off
#: the layer map drawn on DAPI: the reader sees the measurement under the image
#: it comes from, and the profiles stay under their own markers.
THICKNESS = ("B", "GCL–ONL thickness")
PROFILES = [
    ("C", "gfap", "GFAP"),
    ("D", "atpase", "Na⁺/K⁺-ATPase"),
    ("E", "glut1", "GLUT1"),
    ("F", "glut8", "GLUT8"),
]

SPANISH = {
    "DAPI · layers": "DAPI · capas",
    "Na⁺/K⁺-ATPase": "Na⁺/K⁺-ATPasa",
    "share of signal": "fracción de la señal",
    "share of signal, %": "fracción de la señal, %",
    "depth, vitreous → sclera": "profundidad, vítreo → esclera",
    "One mouse": "Un ratón",
    "Group mean": "Media del grupo",
    "Signal (%)": "Señal (%)",
    "group mean": "media del grupo",
    "GCL–ONL thickness": "Grosor GCL–ONL",
    "thickness, µm": "grosor, µm",
}


def style() -> None:
    pc.use_paper_style()


def es(text: str, spanish: bool) -> str:
    return SPANISH.get(text, text) if spanish else text


def load() -> dict:
    D = {
        k: pd.read_csv(SRC / f"Figure_2_stage_{k}.csv")
        for k in (
            "layer_values",
            "section_values",
            "profiles",
            "statistics",
            "summary",
            "thickness",
            "thickness_values",
        )
    }
    D["statistics"]["layer"] = D["statistics"]["layer"].fillna("")
    D["thickness"]["layer"] = D["thickness"]["layer"].fillna("")
    D["off_session"] = off_session()
    D["representative"] = representatives(D["section_values"], set(D["off_session"]["idname"]))
    return D


def off_session() -> pd.DataFrame:
    """Vehicle sections imaged outside their antibody panel's common session or
    laser setting: their brightness cannot be compared with the others."""
    s = pd.read_csv(SRC / "Figure_2_laminar_sections.csv")
    s = s[(s["eye"] == "OI") & (s["therapy"] == "vehicle_saline")]
    out = []
    for _, g in s.groupby("panel"):
        common = g.groupby(["session", "transporter_laser"]).size().idxmax()
        out.append(g[(g["session"] != common[0]) | (g["transporter_laser"] != common[1])])
    return pd.concat(out)[["idname", "animal_id", "panel", "session", "transporter_laser"]]


# --- representative sections -------------------------------------------------


def section_file(animal: str, panel: str, skip: set) -> Path | None:
    """The animal's vehicle-eye section of one antibody panel, if it has a
    complete reviewer layer map and was imaged with the panel's common settings."""
    for path in sorted(RAW.glob(f"representative_{animal}_{panel}_OI*.npz")):
        if path.stem.removeprefix("representative_") in skip:
            continue
        with np.load(path, allow_pickle=False) as z:
            if str(z["layer_map_source"]) == "reviewer" and bool(z["map_complete"]):
                return path
    return None


def representatives(section: pd.DataFrame, skip: set) -> dict:
    """Per stage, the animal closest to its stage's mean retinal thickness among
    those with a fully mapped vehicle section in both antibody panels, each
    imaged with its panel's common settings."""
    thick = section[section["endpoint"] == "retinal_thickness_um"]
    out = {}
    for stage in STAGES:
        t = thick[thick["stage"] == stage]
        order = t.assign(d=(t["value"] - t["value"].mean()).abs()).sort_values("d")["animal_id"]
        for animal in order:
            paths = {panel: section_file(animal, panel, skip) for panel in PANELS}
            if all(paths.values()):
                rep = {"animal": animal}
                for panel, path in paths.items():
                    with np.load(path, allow_pickle=False) as z:
                        rep[panel] = dict(
                            idname=path.stem.removeprefix("representative_"),
                            **{k: z[k] for k in z.files},
                        )
                out[stage] = rep
                break
    if set(out) != set(STAGES):
        raise ValueError("Missing representative sections. Re-run the imaging stage.")
    return out


def band_axis(labels: np.ndarray) -> np.ndarray:
    """Unit row, column vector along the INL, the long axis of its pixels."""
    pts = np.argwhere(labels == 3).astype(float)
    pts -= pts.mean(axis=0)
    return np.linalg.eigh(np.cov(pts.T))[1][:, 1]


def turned(image: np.ndarray, angle: float, order: int) -> np.ndarray:
    return ndimage.rotate(image, angle, reshape=True, order=order, mode="constant", cval=0)


def upright(labels: np.ndarray) -> float:
    """Rotation (degrees) that lays the INL horizontal with the GCL above the ONL."""
    r, c = band_axis(labels)
    base = np.degrees(np.arctan2(r, c))
    best = None
    for angle in (base, -base, base + 180.0, 180.0 - base):
        t = turned(labels, angle, 0)
        tilt = abs(band_axis(t)[0])
        down = np.argwhere(t == 5)[:, 0].mean() - np.argwhere(t == 1)[:, 0].mean()
        score = (down > 0, -tilt)
        if best is None or score > best[0]:
            best = (score, angle)
    return best[1]


def tile(rep: dict, names: set) -> dict:
    """The section turned so the layers run horizontally, vitreous up, and cut to
    TILE_UM around the mapped retina; areas outside the image are black."""
    um = float(rep["um_per_px"])
    angle = upright(rep["labels"])
    labels = turned(rep["labels"], angle, 0)
    w, h = int(TILE_UM[0] / um), int(TILE_UM[1] / um)
    pad = max(w, h)
    labels = np.pad(labels, pad)
    cover = (labels > 0).sum(axis=0)
    c0 = int(np.argmax(np.convolve(cover, np.ones(w), mode="valid")))
    rows = np.flatnonzero(labels[:, c0 : c0 + w].any(axis=1))
    r0 = (rows[0] + rows[-1]) // 2 - h // 2
    cut = (slice(r0, r0 + h), slice(c0, c0 + w))
    out = {"labels": labels[cut], "um": um}
    for name in names:
        out[name] = np.pad(turned(rep[name].astype(np.float32), angle, 1), pad)[cut]
    return out


def micrographs(fig, spec, D: dict, spanish: bool) -> list:
    tiles = {
        panel: {
            s: tile(r[panel], {c[0] for c in CHANNELS if c[3] == panel})
            for s, r in D["representative"].items()
        }
        for panel in PANELS
    }
    # A common display range preserves differences in the acquired images.
    ranges = {}
    for name, label, _, panel in CHANNELS:
        pooled = np.concatenate([t[name][t["labels"] > 0] for t in tiles[panel].values()])
        ranges[label] = np.percentile(pooled, (1.0, 99.5))
    # Column 1 is left empty for the layer names, so they touch no tissue.
    gs = spec.subgridspec(
        len(STAGES),
        len(CHANNELS) + 1,
        wspace=0.05,
        hspace=0.06,
        width_ratios=[1.0, 0.2] + [1.0] * (len(CHANNELS) - 1),
    )
    axes = []
    for i, stage in enumerate(STAGES):
        for j, (name, label, colour, panel) in enumerate(CHANNELS):
            t = tiles[panel][stage]
            ax = fig.add_subplot(gs[i, j + (j > 0)])
            lo, hi = ranges[label]
            cmap = LinearSegmentedColormap.from_list(label, ["black", colour])
            ax.imshow(
                np.clip((t[name] - lo) / (hi - lo), 0, 1),
                cmap=cmap,
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            if name == "dapi":
                ax.contour(
                    t["labels"],
                    levels=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                    colors="white",
                    linewidths=0.35,
                    alpha=0.85,
                )
                # Names at each layer's middle row, pushed apart where layers are thin.
                gap, last = t["labels"].shape[0] * 0.1, t["labels"].shape[0] * 0.03
                for layer, value in LAYER_SPAN.items():
                    ys = np.flatnonzero(
                        (t["labels"] == value + 1).sum(axis=1) > 0.3 * t["labels"].shape[1]
                    )
                    if ys.size:
                        y = max(float(np.median(ys)), last + gap)
                        last = y
                        ax.text(
                            t["labels"].shape[1] * 1.03,
                            y,
                            layer,
                            color=INK,
                            fontsize=5.6,
                            ha="left",
                            va="center",
                            clip_on=False,
                        )
                ax.text(
                    -0.04,
                    0.5,
                    f"{pc.STAGE_TICKS[stage]}\n{D['representative'][stage]['animal']}",
                    transform=ax.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=6.6,
                    fontweight="bold",
                    color=INK,
                )
            if i == 0:
                ax.set_title(es(label, spanish), fontsize=7.1, color=INK, pad=3.0)
            pc.scale_bar(ax, t["um"], 50.0)
            ax.texts[-1].set_fontsize(5.2)
            ax.set_axis_off()
            axes.append(ax)
    return axes


# --- retinal thickness -------------------------------------------------------


def thickness_row(
    D: dict, contrast: str = "omnibus", endpoint: str = "retinal_thickness_um", layer: str = ""
) -> pd.Series:
    t = D["thickness"]
    m = (t["endpoint"] == endpoint) & (t["layer"] == layer) & (t["contrast"] == contrast)
    return t[m].iloc[0]


def thickness_panel(ax, D: dict, spanish: bool) -> None:
    vals = D["section_values"].query("endpoint=='retinal_thickness_um'")
    for i, stage in enumerate(STAGES):
        sub = vals[vals.stage == stage].sort_values("animal_id")
        pc.dot_summary(ax, i, sub.value, stage, minimum=2, size=14, width=0.47)
        for j, row in enumerate(sub.sort_values("value").itertuples()):
            ax.annotate(
                row.animal_id,
                (i + (-0.19 if j == 0 else 0.19), row.value),
                xytext=((-4 if j == 0 else 4) if stage != "DM" else 0, -4 if j == 0 else 4),
                textcoords="offset points",
                ha="center",
                va="top" if j == 0 else "bottom",
                fontsize=5.3,
            )
    ax.set_xticks(range(len(STAGES)), [pc.STAGE_TICKS[s] for s in STAGES], fontsize=5.6)
    ax.set(xlim=(-0.79, 2.82), ylim=(60, 203), yticks=[60, 100, 140, 180], ylabel="µm")
    pc.heading(ax, es("GCL–ONL thickness", spanish), pc.p_label(thickness_row(D).p))
    ax.title.set_fontsize(6.45)


def stat_row(D: dict, endpoint: str, layer: str = "") -> pd.Series:
    s = D["statistics"]
    return s[(s["endpoint"] == endpoint) & (s["layer"] == layer)].iloc[0]


def signed(v: float) -> str:
    return f"{v:+.0f}%".replace("-", "−")


def profile_panel(ax, D: dict, marker: str, title: str, ylabel: str, spanish: bool) -> None:
    p = D["profiles"][D["profiles"]["marker"] == marker].copy()
    p["x"] = p["layer"].map(LAYER_SPAN) + p["laminar_position"] % 1.0
    for i in range(1, len(pc.RETINAL_LAYERS)):
        ax.axvline(i, color="#adb6c1", lw=0.37, ls=":", zorder=0)
    for stage in STAGES:
        colour = pc.STAGE_COLORS[stage]
        sub = p[p["stage"] == stage]
        for _, a in sub.groupby("animal_id"):
            a = a.sort_values("x")
            ax.plot(a["x"], 100 * a["share"], color=colour, lw=0.4, alpha=0.58)
        m = 100 * sub.groupby("x")["share"].mean()
        ax.plot(m.index, m.values, color=colour, lw=1.05)
    ax.set_xlim(0, len(pc.RETINAL_LAYERS))
    ax.set_ylim(0, 100 * p["share"].max() * 1.08)
    # Percent ticks are short enough to sit in the gap between image columns.
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.set_xticks([i + 0.5 for i in range(len(pc.RETINAL_LAYERS))])
    ax.set_xticklabels(pc.RETINAL_LAYERS, fontsize=5.1, color=INK)
    ax.tick_params(axis="x", length=0, pad=1.5)
    if ylabel:
        ax.set_ylabel(es(ylabel, spanish))
    sizes = p.groupby("stage").animal_id.nunique()
    pc.heading(
        ax, es(title, spanish), "n = " + ", ".join(str(sizes.get(stage, 0)) for stage in STAGES)
    )


def builders(D: dict, spanish: bool = False) -> dict:
    out = {
        letter: (lambda ax, m=marker, t=title: profile_panel(ax, D, m, t, "Signal (%)", spanish))
        for letter, marker, title in PROFILES
    }
    out[THICKNESS[0]] = lambda ax: thickness_panel(ax, D, spanish)
    return dict(sorted(out.items()))


def build(D: dict, spanish: bool = False):
    style()
    fig = pc.sheet(163)
    spec = fig.add_gridspec(1, 1, left=0.058, right=0.986, top=1 - 7 / 163, bottom=1 - 115 / 163)
    images = micrographs(fig, spec[0], D, spanish)
    pc.panel_label(images[0], "A", dx=-0.28, dy=1.014)
    pc.plot_key(pc.add_axes_mm(fig, 3, 156, 164, 6), sexes=False, profiles=True)
    for i, (letter, draw) in enumerate(builders(D, spanish).items()):
        ax = pc.add_axes_mm(fig, 10.8 + 33.4 * i, 125, 23.6, 24)
        draw(ax)
        pc.panel_label(ax, letter, dx=-0.35, dy=1.112)
    return fig


def legend_text(D: dict, spanish: bool = False) -> str:
    """Name each animal and explicitly describe the measured retinal span."""
    rep = ", ".join(f"{pc.STAGE_TICKS[s]} {D['representative'][s]['animal']}" for s in STAGES)
    thick = thickness_row(D)
    values = ", ".join(
        f"{pc.STAGE_TICKS[s]} {thick['mean_'+s]:.1f} ± {thick['sd_'+s]:.1f}" for s in STAGES
    )
    details = []
    for panel, marker, label in PROFILES:
        r = stat_row(D, f"{marker}_share_beyond_gcl")
        details.append(
            f"({panel}) {es(label,spanish)} {signed(r.percent_diabetic_vs_control)}, "
            f"n = {int(r.n_control)} vs {int(r.n_diabetic)}, p = {r.p:.2f}, Holm = {r.p_holm:.2f}."
        )
    if spanish:
        return (
            "Figura 2. Espesor y distribución de la señal en cinco capas de la retina.\n\n"
            f"(A) Cortes del ojo izquierdo tratado con solución salina ({rep}). El primer corte muestra DAPI con límites de capas, GFAP, Na⁺/K⁺-ATPasa y GLUT1. "
            "GLUT8 procede de otro corte del mismo ojo. El vítreo está arriba. Se aplica una escala de intensidad por columna. Barras de 50 µm.\n"
            f"(B) Espesor desde la capa de células ganglionares (GCL) hasta el borde externo de la capa nuclear externa (ONL). "
            f"Cada punto representa un animal. Media ± DE en µm ({values}). Kruskal–Wallis exacta, p = {thick.p:.3f}, mínimo {thick.min_attainable_p:.3f}.\n"
            "(C–F) Cada capa tiene diez intervalos. Se normalizó el perfil de cada corte antes de promediar por animal. Las líneas finas representan animales y las gruesas, medias de grupo. Los tamaños siguen el orden de la clave (control, DM2, DM1). "
            "Las diferencias relativas comparan la fracción fuera de la GCL en DM1 y DM2 agrupados frente a control. La localización de GFAP no identifica el tipo celular. "
            "El corte GLUT8 de 2A1 se obtuvo con otra potencia de láser. Se omitió de A y se conservó en los perfiles. "
            "El mapa GLUT1 de 4A3 estaba incompleto y se excluyó el corte GLUT8 de 5B2.\n"
            "Pruebas bilaterales exactas de Mann–Whitney. Los tamaños corresponden a control y luego a DM1 y DM2 agrupados. El ajuste de Holm incluye DAPI. Los resultados son descriptivos.\n"
            + "\n".join(details)
            + "\n"
        )
    return (
        "Figure 2. Thickness and fluorescence profiles across five retinal layers.\n\n"
        f"(A) Saline-treated left eyes ({rep}). DAPI with layer boundaries, GFAP, Na⁺/K⁺-ATPase and GLUT1 come from one section per eye. "
        "GLUT8 comes from a second section. The vitreous is at the top. Each column uses one display range. Scale bars represent 50 µm.\n"
        f"(B) Thickness from the ganglion cell layer (GCL) to the outer edge of the outer nuclear layer (ONL). "
        f"Each point represents one mouse. Black lines show the mean ± SD in µm ({values}). Exact Kruskal–Wallis p = {thick.p:.3f}, minimum {thick.min_attainable_p:.3f}.\n"
        "(C–F) Each layer spans ten bins. We normalised each section’s profile before averaging within animal. Thin lines show mice and thick lines show group means. Counts follow the colour key (control, DM2, DM1). "
        "Relative differences below compare the fraction outside the GCL in pooled DM1 and DM2 mice with controls. GFAP location alone cannot identify the cell type. "
        "The GLUT8 section from 2A1 had a different laser setting and contributed to profiles but was omitted from A. "
        "The 4A3 GLUT1 map was incomplete and the reviewer excluded the 5B2 GLUT8 section.\n"
        "Exact two-sided Mann–Whitney tests. Counts give controls followed by pooled DM1 and DM2 mice. Holm adjustment includes DAPI. These comparisons are descriptive.\n"
        + "\n".join(details)
        + "\n"
    )


def panel_builders(D: dict) -> dict:
    out = dict(builders(D))

    def images(ax):
        fig, spec = ax.figure, ax.get_subplotspec()
        ax.remove()
        micrographs(fig, spec, D, False)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.04)

    out["A"] = images
    return dict(sorted(out.items()))


def main() -> int:
    D = load()
    written = []
    for spanish in (False, True):
        fig = build(D, spanish)
        if spanish:
            sp.translate_figure(fig, extra=SPANISH, decimals=True)
        pc.clear_panel_labels(fig)
        written += pc.save_figure(fig, DIR / (f"{STEM}_spanish" if spanish else STEM), master=True)
        pc.plt.close(fig)
    style()
    written += pc.render_panels(
        panel_builders(D), DIR / "panels", STEM, size_mm=(56.0, 44.0), sizes={"A": (170.0, 126.0)}
    )
    pc.ensure(DIR / "legends")
    for spanish in (False, True):
        path = DIR / "legends" / f"{STEM}_LEGEND{'_spanish' if spanish else ''}.txt"
        path.write_text(legend_text(D, spanish), encoding="utf-8")
        written.append(path)
    sections = [
        RAW / f"representative_{r[p]['idname']}.npz"
        for r in D["representative"].values()
        for p in PANELS
    ]
    inputs = {
        str(p.relative_to(pc.PAPER_ROOT)): pc.sha256_file(p)
        for p in sorted(SRC.glob("Figure_2_stage_*.csv")) + sections
    }
    pc.write_receipt(
        FIG,
        __file__,
        inputs=inputs,
        outputs=written,
        notes={
            "eyes": "vehicle",
            "representative": {
                s: [r[p]["idname"] for p in PANELS] for s, r in D["representative"].items()
            },
        },
    )
    print(f"Wrote {len(written)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
