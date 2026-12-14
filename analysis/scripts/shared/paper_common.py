#!/usr/bin/env python3
"""Shared conventions for the STZ retinopathy paper.

Every figure script imports this module. It fixes three things that must not
drift between figures: the plotting style, the statistical vocabulary, and the
way a result is written to disk.

Plot style
----------
Panels are small. The page is 180 mm wide, panels are sized in millimetres, and
the type scale is set once here so that a panel reduced to its final column
width still reads. Nothing in a panel is larger than 9 pt.

Statistics
----------
The biological unit is the animal, except in the intake panels of Figure 1
where the raw datum is a cage and that is stated on the panel itself. Sections,
eyes, imaging series, mosaics and nuclei are feature-extraction units and are
never n.

The metabolic omnibus uses the chi-square approximation. The retinal
thickness omnibus enumerates group assignments. Pairwise contrasts use
two-sided Mann-Whitney tests. Adjustment families are named in the tables.

Booleans read back from a CSV go through `as_bool` before they are negated. A
boolean column holding one missing value round-trips as object dtype, and `~`
on that does integer bitwise-not, which silently inverts the filter.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages  # noqa: F401


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PAPER_ROOT = Path(__file__).resolve().parents[2]
PENDRIVE = Path("/media/server/KINGSTON")
# A local snapshot makes a full rebuild independent of a mounted USB drive.
# PAPER_RAW_ROOT can explicitly select another snapshot with the same layout.
RAW_ROOT = Path(
    os.environ.get(
        "PAPER_RAW_ROOT",
        str(PAPER_ROOT / "raw_data" if (PAPER_ROOT / "raw_data").is_dir() else PENDRIVE),
    )
)
RAW_TABLES = RAW_ROOT / "00Matias_resultados"
RAW_IMAGING = RAW_ROOT / "CMA"
#: The microscopy archive is kept once, as real files under Fig2/raw_data
#: (investigator request, 2026-11-03: raw_data/CMA removed). The registry and
#: every source table name an acquisition by its session path, <session>/<file>,
#: as the pendrive's CMA/ folder did; IMAGING_PATH_MAP.csv maps each to its
#: hash-checked file in the archive. A snapshot that has its own CMA/ folder
#: (PAPER_RAW_ROOT, or the pendrive) is read directly instead.
IMAGING_MAP = RAW_ROOT / "IMAGING_PATH_MAP.csv"
IMAGING_REGISTRY = (
    RAW_IMAGING / "REGISTRO_CMA.csv" if RAW_IMAGING.is_dir() else RAW_ROOT / "REGISTRO_CMA.csv"
)
_IMAGING_PATHS: dict[str, Path] | None = None


def imaging_paths() -> dict[str, Path]:
    """Every microscopy file, session path -> the file on disk."""
    global _IMAGING_PATHS
    if _IMAGING_PATHS is None:
        if RAW_IMAGING.is_dir():
            _IMAGING_PATHS = {
                p.relative_to(RAW_IMAGING).as_posix(): p
                for p in sorted(RAW_IMAGING.rglob("*"))
                if p.is_file() and p.name != "REGISTRO_CMA.csv"
            }
        else:
            table = pd.read_csv(IMAGING_MAP)
            _IMAGING_PATHS = {
                r.session_path: PAPER_ROOT / r.archive_path for r in table.itertuples()
            }
    return _IMAGING_PATHS


def imaging_path(session_path) -> Path:
    """The file on disk for a session path such as 14_08_2026/2A1_G8_OI.lif."""
    key = Path(str(session_path)).as_posix()
    paths = imaging_paths()
    if key not in paths:
        raise FileNotFoundError(f"no microscopy file for session path {key}")
    return paths[key]


def imaging_folder_exists(folder: str) -> bool:
    """Whether any acquisition sits in this session folder."""
    prefix = Path(folder).as_posix().strip("/") + "/"
    return any(k.startswith(prefix) for k in imaging_paths())


def figure_dir(name: str) -> Path:
    return PAPER_ROOT / name


def ensure(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Controlled vocabulary
# --------------------------------------------------------------------------

#: Metabolic induction status as recorded in the physiology tables.
INDUCTION = {"CONTROL": "Control", "STZ": "STZ"}

#: Imaging model codes, and the merged stratum used for inference.
#:
#: DM2m and STZ2m are the same thing under two spellings, and the glossary in
#: DOC_TESIS.xlsx defines it as a MIXED type 2 model, high-fat diet with
#: low-dose streptozotocin. An earlier version of this map pooled it into
#: "Diabetic", which averages two different experiments in exactly the way
#: Figure 1 had to be regrouped to avoid; it now has its own stratum.
IMAGING_MODEL_MERGE = {
    "CTR": "Control",
    "DM": "Diabetic",
    "DM1": "Diabetic",
    "DM2m": "T2 mixed",
    "STZ2m": "T2 mixed",
    "MDA": "MDA",
}

SEX = {"FEMALE": "Female", "MALE": "Male"}

# --------------------------------------------------------------------------
# Diabetes stage
# --------------------------------------------------------------------------
#
# DATA_BASE uses CONTROL, DM, DM1, STZ2m and NO. The investigator confirms
# DM as DM2 in publication labels; STZ2m is a separate protocol. Preserve
# database codes without reinterpreting disease type from the injection alone.
# Stage, induction treatment and glucose-criterion status are separate fields.
#
#: The stages compared in the metabolic figure, in order of increasing glycaemia.
STAGE_ORDER = ["CONTROL", "DM", "DM1"]

#: Excluded from the stage contrast, for the reason above. Never silently
#: dropped: the panels state the exclusion and the audit lists the animals.
STAGE_EXCLUDED = ["STZ2m"]

# Investigator clarification in this audit, 2026-10-30, revised 2026-11-03.
# Glucose remains a recorded measurement/criterion, not an automatic
# animal-exclusion rule. 3C2 was never injected and is a control (DATA_BASE
# corrected 2026-11-03); 2B4 and 4B1 received STZ but never became diabetic.
PRIMARY_COHORT = "investigator-defined, 2026-11-03"
ANIMAL_EXCLUSIONS = {
    "2B4": "excluded by the investigator, 2026-11-03; STZ without diabetes",
    "4B1": "excluded by the investigator, 2026-11-03; female, STZ without diabetes",
    "H4": "excluded by the investigator, 2026-10-30; STZ2m arm, no diabetes",
    "H5": "excluded by the investigator, 2026-10-30; STZ2m arm, no diabetes",
    "M5": "excluded by the investigator, 2026-10-30; STZ2m arm, no diabetes",
}
#: Excluded animals that still count, as failed inductions, in the one test of
#: induction success (Figure 1I): they received neonatal STZ and did
#: not become diabetic, which is that test's outcome (investigator, 2026-11-03).
INDUCTION_FAILURES = {"2B4", "4B1"}

#: 11A1/11A2 are control females that were fed the high-fat diet; 1B1-1B3
#: received STZ without HFD and stay DM2 (investigator, 2026-11-03).
CONFIRMED_STAGE_ASSIGNMENTS = {
    "11A1": "CONTROL",
    "11A2": "CONTROL",
    "3C2": "CONTROL",
    "1B1": "DM",
    "1B2": "DM",
    "1B3": "DM",
}

#: Single measurements the investigator excluded, 2026-11-03. The raw rows are
#: kept; the analysis drops them. Keys are (assay, animal_id).
MEASUREMENT_EXCLUSIONS = {
    ("tbars", "1B3"): "TBARS excluded by the investigator, 2026-11-03",
    ("insulin", "4A1"): "insulin excluded by the investigator, 2026-11-03",
    ("insulin", "11A2"): "insulin excluded by the investigator, 2026-11-03 (recorded as 1A4)",
}

#: Glucometer upper limit. Readings at this value mean "HI" (true value at or
#: above it), so AUC and peak computed from them are lower bounds.
GLUCOMETER_MAX_MGDL = 600.0
CONFIRMED_C57BL6 = set(CONFIRMED_STAGE_ASSIGNMENTS) | set(ANIMAL_EXCLUSIONS)

STAGE_LABELS = {
    "CONTROL": "Control",
    "DM": "DM2",
    "DM1": "DM1",
    "STZ2m": "STZ2m",
    "NO": "Not in the diabetes arm",
}

#: Blue for the non-diabetic stage, then two hues of the paper's diabetic red.
#: DM keeps the exact red that "Diabetic" carries in the imaging figures so the
#: two halves of the paper agree; DM1 is a deeper, darker red rather than a
#: tint, because at panel size a tint of red reads as grey.
STAGE_COLORS = {
    "CONTROL": "#164E7E",
    "DM": "#A81D25",
    "DM1": "#6B1E3C",
    "STZ2m": "#7F8C8D",
}

STAGE_TICKS = {"CONTROL": "Control", "DM": "DM2", "DM1": "DM1", "STZ2m": "STZ2m"}

#: Topical agent per eye, as allocated in DATA_BASE.csv.
THERAPY_LABELS = {"TRE": "Trehalose", "SF": "Vehicle (saline)", "NO": "Untreated"}
THERAPY_COLORS = {"TRE": "#1B8A9E", "SF": "#8E6C3F", "NO": "#7F8C8D"}

#: The retinal layers, inner (vitreal) to outer (scleral). GCL, INL and ONL are
#: nuclear; IPL and OPL are the plexiform gaps between them.
RETINAL_LAYERS = ["GCL", "IPL", "INL", "OPL", "ONL"]
NUCLEAR_LAYERS = ["GCL", "INL", "ONL"]
PLEXIFORM_LAYERS = ["IPL", "OPL"]

#: One hue per layer, running inner to outer. Chosen so that the three nuclear
#: layers are saturated and the two plexiform layers sit between them in
#: lightness, which is the order they occupy in the retina.
LAYER_COLORS = {
    "GCL": "#164E7E",
    "IPL": "#1B8A9E",
    "INL": "#1E8449",
    "OPL": "#B9770E",
    "ONL": "#A81D25",
}

#: Recorded fasting-glucose criterion is strictly greater than this value.
DIABETES_THRESHOLD_MGDL = 250.0


def meets_stage_criterion(stage, peak_mgdl) -> np.ndarray:
    """Diagnostic threshold flag, independent of investigator-defined inclusion.

    Control: peak <=250 mg/dL. DM/DM1: peak >250 mg/dL. Other stages or
    missing glucose return False. Primary allocation does not use this flag.
    """
    stage = pd.Series(stage).astype(str).to_numpy()
    peak = pd.to_numeric(pd.Series(peak_mgdl), errors="coerce").to_numpy(dtype=float)
    above = peak > DIABETES_THRESHOLD_MGDL
    measured = np.isfinite(peak)
    return measured & np.where(stage == "CONTROL", ~above, np.isin(stage, ["DM", "DM1"]) & above)


def off_model_animals() -> pd.DataFrame:
    """Study exclusions from Figure 1's curated cohort, shared by every figure.

    The investigator retained 11A1/11A2 and 3C2 as controls and 1B1-1B3 as
    DM2, and excluded 2B4/4B1 (2026-11-03), regardless of glucose criterion. Imaging-only animals
    and the separately analysed BALB/c arm are not excluded for missing glucose.
    """
    path = figure_dir("Fig1") / "source_data" / "Figure_1_cohort.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run Fig1/01_analyze_model.py before this stage"
        )
    cohort = pd.read_csv(path)
    out = cohort[cohort["animal_id"].isin(ANIMAL_EXCLUSIONS)]
    return out[
        ["animal_id", "stage", "stage_label", "glycaemia_peak_mgdl", "exclusion_reason"]
    ].reset_index(drop=True)


#: Paper-wide colours. Control is always deep blue, STZ/diabetic always deep
#: red, MDA always deep violet; sex is encoded by marker, never by colour.
#: These are fully saturated rather than pastel: at panel size a tint reads as
#: grey, so the group must be carried by hue at full strength and the outline
#: must be dark enough to delimit a small bar against the page.
COLORS = {
    "Control": "#164E7E",
    "STZ": "#A81D25",
    "Diabetic": "#A81D25",
    "MDA": "#5B2C87",
    "CONTROL": "#164E7E",
    "Female": "#164E7E",
    "Male": "#A81D25",
    "threshold": "#A81D25",
    "grid": "#B8C2C7",
    "annot": "#17202A",
    "ink": "#17202A",
    "outlier": "#B9770E",
}

#: Statistics are the point of a panel, so they are set in the page ink rather
#: than in a lighter annotation grey. A p value printed in pale slate reads as a
#: caption and gets skipped; printed in near-black it reads as a result.
STAT_COLOR = "#17202A"
STAT_SIZE = 5.9

#: The four induction-by-sex cells, paper-wide. Sex shifts the hue within a
#: group rather than lightening it, so no cell is a pastel of another.
CELL_COLORS = {
    "Control Female": "#164E7E",
    "Control Male": "#1B8A9E",
    "STZ Female": "#A81D25",
    "STZ Male": "#D2691E",
}

#: Two-line axis labels: the full cell name does not fit under a 52 mm panel.
CELL_TICKS = {
    "Control Female": "Control\nFemale",
    "Control Male": "Control\nMale",
    "STZ Female": "STZ\nFemale",
    "STZ Male": "STZ\nMale",
}

CELL_ORDER = ["Control Female", "STZ Female", "Control Male", "STZ Male"]

MARKERS = {"Female": "o", "Male": "^", "FEMALE": "o", "MALE": "^"}

#: Channel colours for the wholemount microscopy, fixed paper-wide.
CHANNEL_COLORS = {"SMA": "#E8743B", "GFAP": "#19A979", "DAPI": "#3B6FE8"}


# --------------------------------------------------------------------------
# Plot style
# --------------------------------------------------------------------------

MM = 1.0 / 25.4  # millimetres to inches
PAGE_WIDTH_MM = 180.0  # full-width figure
DPI = 600

_RC = {
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.055,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 6.8,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.0,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#17202A",
    "axes.labelcolor": "#17202A",
    "axes.titlepad": 2.4,
    "axes.labelpad": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.1,
    "ytick.labelsize": 6.1,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.pad": 1.2,
    "ytick.major.pad": 1.2,
    "xtick.color": "#17202A",
    "ytick.color": "#17202A",
    "legend.fontsize": 5.8,
    "legend.frameon": False,
    "legend.handlelength": 1.1,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2,
    "legend.labelspacing": 0.25,
    "legend.columnspacing": 0.8,
    "lines.linewidth": 1.3,
    "lines.markersize": 2.8,
    "lines.markeredgewidth": 0.7,
    "grid.color": COLORS["grid"],
    "grid.linewidth": 0.5,
    "errorbar.capsize": 1.5,
    "patch.linewidth": 0.9,
}


def use_paper_style() -> None:
    """Apply the paper-wide Matplotlib settings. Idempotent."""
    matplotlib.rcParams.update(_RC)


def panel_label(ax, letter: str, dx: float = -0.085, dy: float = 1.045) -> None:
    """Place a bold panel letter outside the axes in figure-consistent style."""
    text = ax.text(
        dx,
        dy,
        letter,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#17202A",
    )
    text.set_gid("panel_letter")


def _text_boxes(fig, renderer, *, skip=()) -> list:
    """Window boxes of every piece of text a reader sees, letters excluded."""
    boxes = []
    for ax in fig.axes:
        artists = [
            ax.title,
            ax._left_title,
            ax._right_title,
            ax.xaxis.label,
            ax.yaxis.label,
            *ax.texts,
        ]
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        artists += [t for t in ax.get_xticklabels() if x0 <= t.get_position()[0] <= x1]
        artists += [t for t in ax.get_yticklabels() if y0 <= t.get_position()[1] <= y1]
        legend = ax.get_legend()
        if legend is not None:
            artists.append(legend)
        for artist in artists:
            if artist in skip or not artist.get_visible():
                continue
            if hasattr(artist, "get_text") and not artist.get_text().strip():
                continue
            if getattr(artist, "get_gid", lambda: None)() == "panel_letter":
                continue
            boxes.append(artist.get_window_extent(renderer))
    return boxes


def clear_panel_labels(fig, gap_pt: float = 1.5) -> int:
    """Slide any panel letter that touches other text to the left of it.

    A letter sits at the top left of its axes, level with the statistics under
    the title. A statistic wider than its panel, or a title that translation
    has lengthened, runs underneath it. The letter then moves left past the
    leftmost piece of text it touches and keeps its height, so the letters of
    a row stay level and nothing is drawn over anything else. Letters that
    touch nothing are not moved, so a clean figure is unchanged. Run it after
    the layout is final and again after translation. Returns how many letters
    moved.

    Text level with a letter, or above it, counts when it comes within
    ``gap_pt`` of it, not only when it overlaps: a translated title or
    statistic that stopped a hair short of a letter read as touching it on
    the page. Text below a letter -- the top of a rotated axis label -- does
    not move it, because sliding left would not clear it.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gap = gap_pt * fig.dpi / 72.0
    letters = [t for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"]
    others = _text_boxes(fig, renderer)
    moved = 0
    for letter in letters:
        for _ in range(4):
            box = letter.get_window_extent(renderer)
            # Widened sideways and upward by the gap less a hair, so that a
            # letter already slid to exactly the gap does not count again.
            reach = gap - 0.01
            hits = [
                b
                for b in others
                if min(box.x1 + reach, b.x1) > max(box.x0 - reach, b.x0)
                and min(box.y1 + reach, b.y1) > max(box.y0, b.y0)
            ]
            if not hits:
                break
            shift = min(b.x0 for b in hits) - gap - box.x1
            ax = letter.axes
            x, y = letter.get_position()
            start = ax.transAxes.transform((x, y))
            letter.set_x(ax.transAxes.inverted().transform((start[0] + shift, start[1]))[0])
            moved += 1
    return moved


def tidy(ax, *, grid_axis: str | None = "y") -> None:
    """Shrink an axes to the paper convention: visible grid, no clutter."""
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="-", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def stat_text(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "center",
    va: str = "top",
    size: float | None = None,
    weight: str = "semibold",
    **kwargs,
) -> None:
    """Print a statistic on a panel, in full page ink and at the statistics size.

    Every p value, q value and effect size in the paper goes through this, so
    that none of them can drift into the lighter grey used for reading keys and
    methodological asides.
    """
    kwargs.setdefault("linespacing", 1.3)
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=size or STAT_SIZE,
        color=STAT_COLOR,
        fontweight=weight,
        **kwargs,
    )


def as_bool(values) -> np.ndarray:
    """A plain boolean array from a column that may have come back from CSV.

    A boolean column containing even one missing value round-trips through CSV
    as object dtype holding Python `bool` and `nan`. Negating that with `~`
    does integer bitwise-not: `~True` is -2, which is truthy, so every row
    passes and the filter silently inverts. That is not hypothetical -- adding
    two animals without glycaemia to the source table was enough to do it
    here -- so every boolean column read back from disk goes through this.
    Missing is treated as False, which is what "not flagged" means for every
    flag in this paper.
    """
    series = pd.Series(values)
    if series.dtype == bool:
        return series.to_numpy()
    if series.dtype == object:
        series = series.map(
            lambda v: (
                v
                if isinstance(v, bool)
                else {"true": True, "false": False}.get(str(v).strip().lower(), pd.NA)
            )
        )
    return series.astype("boolean").fillna(False).to_numpy(dtype=bool)


def p_text(
    raw: float,
    adjusted: float | None = None,
    *,
    adjusted_label: str = "Holm",
    n: int | None = None,
    prefix: str = "",
) -> str:
    """The two numbers a panel reports for a contrast: raw p and adjusted p.

    Nothing else goes next to a p value. Earlier versions printed the smallest
    p the exact test could return at that sample size beside it, which is a
    property of the design rather than of the result and belongs in the power
    audit, Supplementary Tables 2 and 4, where it still is.
    """
    parts = []
    if prefix:
        parts.append(prefix)
    parts.append(fmt_p(raw))
    if adjusted is not None and np.isfinite(adjusted):
        parts.append(f"{adjusted_label} {adjusted:.3g}")
    if n is not None:
        parts.append(f"n = {int(n)}")
    return " · ".join(parts)


def with_p_columns(
    table: pd.DataFrame, raw: str = "p", adjusted: str | None = None
) -> pd.DataFrame:
    """Add explicit `raw_p` and `adjusted_p` columns to a statistics table.

    The tables already carry `p` beside one or more adjusted columns whose
    name says which correction produced them. These two name the pair a
    reader is meant to quote, so that no figure and no legend has to decide
    which column it meant.
    """
    if table.empty or raw not in table.columns:
        return table
    out = table.copy()
    out["raw_p"] = out[raw]
    if adjusted is None:
        for candidate in (
            "p_holm",
            "p_bh_across_endpoints",
            "p_bh_across_analytes",
            "p_bh_within_family",
        ):
            if candidate in out.columns:
                adjusted = candidate
                break
    out["adjusted_p"] = out[adjusted] if adjusted and adjusted in out.columns else np.nan
    out["adjustment"] = adjusted or ""
    return out


def titled(
    ax,
    title: str,
    note: str = "",
    *,
    size: float | None = None,
    base_pad: float = 9.0,
    line_pad: float = 6.2,
) -> None:
    """Set a panel title with the statistics line beneath it, without collision.

    The statistics sit directly under the title by convention, and a two-line
    statistic needs the title pushed up by exactly one line. Doing that by eye
    per panel is how a title ends up overprinting a p value, so the pad is
    computed from the number of lines.
    """
    lines = note.count("\n") + 1 if note else 0
    ax.set_title(title, pad=base_pad + line_pad * max(lines - 1, 0))
    if note:
        stat_text(ax, 0.5, 1.015, note, va="bottom", size=size)


def stars(p: float) -> str:
    """Significance glyph for a nominal p value. Never used without the number."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n.a."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def fmt_p(p: float) -> str:
    """Format a p value for a panel: three significant digits, no trailing zeros."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    if p < 1e-4:
        return "p < 1e-4"
    return f"p = {p:.3g}"


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def holm(pvals: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p values, NaN-safe and monotone."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    m = order.size
    running = 0.0
    for rank, j in enumerate(order):
        val = (m - rank) * p[j]
        running = max(running, val)
        out[j] = min(1.0, running)
    return out


def benjamini_hochberg(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg q values, NaN-safe and monotone."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    m = order.size
    running = 1.0
    for rank in range(m - 1, -1, -1):
        j = order[rank]
        val = p[j] * m / (rank + 1)
        running = min(running, val)
        out[j] = min(1.0, running)
    return out


def min_attainable_mwu_p(n1: int, n2: int) -> float:
    """Smallest two-sided exact Mann-Whitney p at these group sizes.

    With complete separation the exact two-sided p is 2 / C(n1+n2, n1). When
    that value exceeds 0.05 the comparison cannot be significant however large
    the true effect, and the panel says so instead of showing 'n.s.'.
    """
    if n1 < 1 or n2 < 1:
        return float("nan")
    return min(1.0, 2.0 / math.comb(n1 + n2, n1))


def two_sample_t_power(d: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    """Power of a two-sided two-sample t-test at standardised effect `d`.

    `scipy.stats.nct` returns NaN once the non-centrality parameter grows large,
    which makes a naive root-find on power fail for exactly the large effects
    small groups need. The far tail is therefore taken as zero: for a positive
    non-centrality the probability of a large *negative* t is below 1e-10, so
    dropping it changes no reported digit while keeping the function finite
    everywhere.
    """
    if n1 < 2 or n2 < 2 or not np.isfinite(d):
        return float("nan")
    df = n1 + n2 - 2
    ncp = abs(d) * math.sqrt(n1 * n2 / (n1 + n2))
    crit = stats.t.ppf(1 - alpha / 2, df)
    upper = stats.nct.sf(crit, df, ncp)
    lower = stats.nct.cdf(-crit, df, ncp)
    if not np.isfinite(upper):
        upper = 1.0 if ncp > crit else 0.0
    if not np.isfinite(lower):
        lower = 0.0
    return float(min(1.0, upper + lower))


def detectable_effect_size(n1: int, n2: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest Cohen's d a two-sided two-sample t-test detects at `power`.

    Solved by bisection on the exact non-central t power, which at these group
    sizes differs materially from the normal approximation.
    """
    if n1 < 2 or n2 < 2:
        return float("nan")
    lo, hi = 1e-3, 50.0
    if two_sample_t_power(hi, n1, n2, alpha) < power:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if two_sample_t_power(mid, n1, n2, alpha) < power:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def tukey_outliers(values: Sequence[float], k: float = 1.5) -> np.ndarray:
    """Boolean mask of values outside the Tukey fences.

    Outliers are FLAGGED, never dropped: at these sample sizes one animal can
    be a quarter of a group, so silently removing it would be choosing the
    result. Every figure that calls this marks the flagged animals on the panel
    and reports a leave-one-out sensitivity beside the primary test.
    """
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    out = np.zeros(v.shape, dtype=bool)
    if finite.sum() < 4:
        return out
    q1, q3 = np.percentile(v[finite], (25, 75))
    iqr = q3 - q1
    if iqr <= 0:
        return out
    out[finite] = (v[finite] < q1 - k * iqr) | (v[finite] > q3 + k * iqr)
    return out


def leave_one_out(test, values, labels) -> dict:
    """Range of a test statistic when each unit is removed in turn.

    Reports whether the headline p value depends on any single animal, which is
    the question a reader of an n of 5 or 6 should ask first.
    """
    labels = list(labels)
    results = []
    for i, label in enumerate(labels):
        keep = [j for j in range(len(labels)) if j != i]
        p = test([values[j] for j in keep])
        if np.isfinite(p):
            results.append((label, float(p)))
    if not results:
        return {
            "p_loo_min": float("nan"),
            "p_loo_max": float("nan"),
            "p_loo_driver": "",
            "n_loo": 0,
        }
    ps = [r[1] for r in results]
    lowest = min(results, key=lambda r: r[1])
    return {
        "p_loo_min": float(min(ps)),
        "p_loo_max": float(max(ps)),
        "p_loo_driver": lowest[0],
        "n_loo": len(results),
    }


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta, the non-parametric effect size matching an exact MWU."""
    x = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    y = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (x.size * y.size))


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Hedges' g, the small-sample-corrected standardised mean difference."""
    x = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    y = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    n1, n2 = x.size, y.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp2 = ((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2)
    if sp2 <= 0:
        return float("nan")
    d = (x.mean() - y.mean()) / math.sqrt(sp2)
    J = 1.0 - 3.0 / (4 * (n1 + n2) - 9)
    return float(d * J)


def _mwu_exact_ties(x: np.ndarray, y: np.ndarray) -> float:
    """Exact two-sided Mann-Whitney p for samples whose values tie.

    Under the null every way of drawing len(x) of the pooled values is equally
    likely, each carrying the ranks the data give (tied values share their
    average rank). Doubled, every rank is an integer, and the distribution of
    x's rank sum is counted over how many values are drawn and what they sum
    to; p doubles the smaller tail, as scipy's exact method does.
    """
    ranks = stats.rankdata(np.concatenate([x, y]))
    twice = np.rint(2 * ranks).astype(int)
    n1, total = x.size, int(twice.sum())
    ways = np.zeros((n1 + 1, total + 1))
    ways[0, 0] = 1.0
    for i, r in enumerate(twice):
        for k in range(min(i + 1, n1), 0, -1):
            ways[k, r:] += ways[k - 1, :-r]
    dist = ways[n1]
    s = int(twice[:n1].sum())
    return float(min(1.0, 2 * min(dist[: s + 1].sum(), dist[s:].sum()) / dist.sum()))


def mwu(a: Sequence[float], b: Sequence[float]) -> dict:
    """Exact two-sided Mann-Whitney U with effect sizes and its own p floor.

    `scipy` falls back to the normal approximation when values tie, which with
    groups of one to four animals can return a p the exact test cannot reach,
    so there the exact null over tied ranks is formed here instead
    (_mwu_exact_ties), and `method` records which path ran.
    """
    x = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    y = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    res = {
        "n1": int(x.size),
        "n2": int(y.size),
        "median1": float(np.median(x)) if x.size else float("nan"),
        "median2": float(np.median(y)) if y.size else float("nan"),
        "U": float("nan"),
        "p": float("nan"),
        "method": "not run",
        "cliffs_delta": cliffs_delta(x, y),
        "hedges_g": hedges_g(x, y),
        "min_attainable_p": min_attainable_mwu_p(x.size, y.size),
    }
    if x.size == 0 or y.size == 0:
        return res
    has_ties = np.unique(np.concatenate([x, y])).size < (x.size + y.size)
    if has_ties:
        # U is the same statistic either way; only its null distribution differs.
        u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
        p, method = _mwu_exact_ties(x, y), "exact (tied ranks averaged)"
    else:
        method = "exact"
        try:
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided", method=method)
        except ValueError:
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
            method = "asymptotic"
    res["U"], res["p"], res["method"] = float(u), float(p), method
    return res


def signed_rank_floor(n: int) -> float:
    """Smallest two-sided p the exact Wilcoxon signed-rank test can return at n pairs.

    With every difference of the same sign the exact two-sided p is 2 / 2**n.
    At five pairs that is 0.0625 and the test cannot reach 0.05 however large
    the effect; at six it is 0.031 and it can. Every paired panel in this paper
    prints this number beside its p value, because "n.s." at n = 5 says nothing
    about the retina and everything about the sample size.
    """
    return min(1.0, 2.0 / 2**n) if n >= 1 else float("nan")


def _signed_rank_exact(nonzero: np.ndarray) -> tuple[float, float]:
    """min(W+, W-) and its exact two-sided p, for differences that tie.

    Under the null each nonzero difference is as likely to be positive as
    negative, so the 2**n sign patterns, each carrying the ranks the data give
    (tied |d| share their average rank), are the whole distribution of W+.
    Doubled, every rank is an integer and that distribution is counted by
    convolution; p is the share of patterns whose W+ - W- lies at least as far
    from zero as the one observed.
    """
    ranks = stats.rankdata(np.abs(nonzero))
    twice = np.rint(2 * ranks).astype(int)
    total = int(twice.sum())
    counts = np.zeros(total + 1)
    counts[0] = 1.0
    for r in twice:
        shifted = np.zeros_like(counts)
        shifted[r:] = counts[:-r]
        counts = counts + shifted
    plus = float(ranks[nonzero > 0].sum())
    observed = abs(2 * int(round(2 * plus)) - total)
    far = np.abs(2 * np.arange(total + 1) - total) >= observed
    return min(plus, float(ranks.sum()) - plus), float(counts[far].sum() / counts.sum())


def wilcoxon_paired(treated: Sequence[float], reference: Sequence[float]) -> dict:
    """Exact two-sided Wilcoxon signed-rank on within-animal differences.

    The paired difference is the unit. `scipy` refuses its exact method when
    differences tie or vanish and falls back to a normal approximation, which
    means nothing at three or four pairs, so there the exact null is formed
    here instead (_signed_rank_exact) and `method` records which path ran. The
    sign test is reported alongside because it survives ties that the
    signed-rank test does not.
    """
    a = np.asarray(treated, dtype=float)
    b = np.asarray(reference, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    d = a - b
    n = int(d.size)
    out = {
        "n_pairs": n,
        "W": float("nan"),
        "p": float("nan"),
        "method": "not run",
        "median_treated": float(np.median(a)) if n else float("nan"),
        "median_reference": float(np.median(b)) if n else float("nan"),
        "median_difference": float(np.median(d)) if n else float("nan"),
        "mean_difference": float(np.mean(d)) if n else float("nan"),
        "n_increased": int((d > 0).sum()),
        "n_decreased": int((d < 0).sum()),
        "n_unchanged": int((d == 0).sum()),
        "min_attainable_p": signed_rank_floor(n),
        "sign_test_p": float("nan"),
        "effect_r": float("nan"),
    }
    if n < 1:
        return out
    nonzero = d[d != 0]
    # A zero difference carries no sign and the test drops it, so the smallest
    # p it can return is set by the pairs that moved.
    out["min_attainable_p"] = signed_rank_floor(int(nonzero.size))
    exact = nonzero.size == n and np.unique(np.abs(d)).size == n
    if nonzero.size and not exact:
        # Zeros are dropped, as scipy's "wilcox" convention drops them.
        W, p = _signed_rank_exact(nonzero)
        notes = [
            note
            for note, applies in (
                ("zeros dropped", nonzero.size < n),
                ("tied ranks averaged", np.unique(np.abs(nonzero)).size < nonzero.size),
            )
            if applies
        ]
        out["W"], out["p"], out["method"] = W, p, f"exact ({', '.join(notes)})"
    elif not nonzero.size:
        # The sign-randomisation distribution is a point mass at zero.
        # Identical paired observations are not a failed/missing test.
        out.update(
            W=0.0,
            p=1.0,
            method="exact (all differences zero)",
            min_attainable_p=1.0,
            sign_test_p=1.0,
            effect_r=0.0,
        )
    else:
        method = "exact" if exact else "asymptotic"
        try:
            W, p = stats.wilcoxon(
                a, b, alternative="two-sided", method=method, zero_method="wilcox"
            )
            out["W"], out["p"], out["method"] = float(W), float(p), method
        except ValueError:
            pass
    if nonzero.size:
        out["sign_test_p"] = float(
            stats.binomtest(int((nonzero > 0).sum()), nonzero.size, 0.5).pvalue
        )
    if np.isfinite(out["p"]) and nonzero.size:
        # Matched-pairs rank-biserial correlation, (W+ - W-) / (W+ + W-), over
        # the nonzero differences the test ranks: +1 when every pair rose, -1
        # when every pair fell, interpretable where a p value at n = 6 is not.
        # The rank sums are formed here because scipy's two-sided statistic is
        # min(W+, W-), which carries no direction.
        ranks = stats.rankdata(np.abs(nonzero))
        plus, minus = float(ranks[nonzero > 0].sum()), float(ranks[nonzero < 0].sum())
        out["effect_r"] = (plus - minus) / (plus + minus) if plus + minus else float("nan")
    return out


def paired_leave_one_out(
    treated: Sequence[float], reference: Sequence[float], labels: Sequence[str]
) -> dict:
    """Range of the paired p when each animal is removed in turn.

    At five or six pairs one animal can carry a result outright, so the panel
    reports the span of p over all leave-one-out subsets next to the p itself.
    """
    a, b = list(treated), list(reference)
    labels = list(labels)
    results = []
    for i in range(len(labels)):
        keep = [j for j in range(len(labels)) if j != i]
        p = wilcoxon_paired([a[j] for j in keep], [b[j] for j in keep])["p"]
        if np.isfinite(p):
            results.append((labels[i], float(p)))
    if not results:
        return {
            "p_loo_min": float("nan"),
            "p_loo_max": float("nan"),
            "p_loo_driver": "",
            "n_loo": 0,
        }
    ps = [r[1] for r in results]
    return {
        "p_loo_min": float(min(ps)),
        "p_loo_max": float(max(ps)),
        "p_loo_driver": min(results, key=lambda r: r[1])[0],
        "n_loo": len(results),
    }


def matched_panels(frame: pd.DataFrame, value: str, keys: Sequence[str] = ()) -> pd.DataFrame:
    """The rows of `value` in an antibody panel that BOTH eyes of the animal carry.

    A marker both panels carry is averaged over the panels of an eye before
    the two eyes are compared, and an eye averaged over a panel its partner
    lacks compares panels rather than eyes: the panels are different
    sections, stained in different runs and imaged on different days. Keeping
    only the panels both eyes have makes a pair's difference the mean of its
    within-panel differences. `frame` needs `animal_id`, `panel` and `eye`;
    `keys` are what else must match, such as the layer and the endpoint.
    """
    have = frame.dropna(subset=[value])
    both = have.groupby(["animal_id", "panel", *keys], observed=True)["eye"].transform("nunique")
    return have[both == 2]


def kruskal(groups: Iterable[Sequence[float]]) -> dict:
    """Kruskal-Wallis omnibus across three or more animal-level groups."""
    clean = [np.asarray([v for v in g if np.isfinite(v)], float) for g in groups]
    clean = [g for g in clean if g.size > 0]
    out = {
        "H": float("nan"),
        "p": float("nan"),
        "k": len(clean),
        "n_total": int(sum(g.size for g in clean)),
    }
    if len(clean) < 2 or all(g.size < 2 for g in clean):
        return out
    try:
        H, p = stats.kruskal(*clean)
        out["H"], out["p"] = float(H), float(p)
    except ValueError:
        pass
    return out


def _kruskal_H(groups: Sequence[np.ndarray]) -> float:
    """Tie-corrected Kruskal-Wallis H on already-cleaned groups."""
    pooled = np.concatenate(groups)
    n = pooled.size
    if n < 2:
        return float("nan")
    ranks = stats.rankdata(pooled)
    i, s = 0, 0.0
    for g in groups:
        s += ranks[i : i + g.size].sum() ** 2 / g.size
        i += g.size
    h = 12.0 / (n * (n + 1)) * s - 3 * (n + 1)
    _, counts = np.unique(pooled, return_counts=True)
    tie = 1.0 - (counts.astype(float) ** 3 - counts).sum() / (n**3 - n)
    return float(h / tie) if tie > 0 else float("nan")


def _kruskal_null(sizes: Sequence[int], values: np.ndarray) -> np.ndarray:
    """H for every way of dealing `values` into groups of the given sizes.

    The deals are unordered within a group, so there are N! / prod(n_i!) of
    them and each is equally likely under the null that the groups share one
    distribution. That is the permutation null the exact p is read off.
    """
    idx = list(range(len(values)))

    def deal(rest: list, remaining: Sequence[int]):
        if len(remaining) == 1:
            yield [list(rest)]
            return
        for head in combinations(rest, remaining[0]):
            left = [i for i in rest if i not in set(head)]
            for tail in deal(left, remaining[1:]):
                yield [list(head), *tail]

    return np.array(
        [_kruskal_H([values[np.array(part)] for part in parts]) for parts in deal(idx, list(sizes))]
    )


def _kruskal_partitions(sizes: Sequence[int]) -> int:
    total = math.factorial(int(sum(sizes)))
    for n in sizes:
        total //= math.factorial(int(n))
    return total


def kruskal_exact(groups: Iterable[Sequence[float]], max_partitions: int = 200_000) -> dict:
    """Kruskal-Wallis with an exact permutation p, for animal-level groups.

    At two or three animals per group the chi-square approximation `scipy` uses
    is not valid: it returns p values the permutation null cannot reach, which
    at these sample sizes is the difference between "no effect" and "no test".
    Every deal of the pooled values into groups of the observed sizes is
    therefore enumerated and p is the share of deals whose H is at least the
    observed one. Beyond `max_partitions` deals the asymptotic p is kept
    instead and `method` records which value was returned.
    """
    clean = [np.asarray([v for v in g if np.isfinite(v)], float) for g in groups]
    clean = [g for g in clean if g.size > 0]
    sizes = [g.size for g in clean]
    out = {
        "H": float("nan"),
        "p": float("nan"),
        "p_asymptotic": float("nan"),
        "k": len(clean),
        "n_total": int(sum(sizes)),
        "method": "not run",
        "n_partitions": 0,
        "min_attainable_p": float("nan"),
    }
    if len(clean) < 2 or all(n < 2 for n in sizes):
        return out
    pooled = np.concatenate(clean)
    out["H"] = _kruskal_H(clean)
    try:
        out["p_asymptotic"] = float(stats.kruskal(*clean).pvalue)
    except ValueError:
        pass
    n_parts = _kruskal_partitions(sizes)
    out["n_partitions"] = int(n_parts)
    if n_parts > max_partitions:
        out["p"], out["method"] = out["p_asymptotic"], "asymptotic (too many partitions)"
        return out
    null = _kruskal_null(sizes, pooled)
    out["p"] = float(np.mean(null >= out["H"] - 1e-9))
    out["method"] = "exact permutation"
    out["min_attainable_p"] = min_attainable_kruskal_p(sizes)
    return out


def min_attainable_kruskal_p(sizes: Sequence[int], max_partitions: int = 200_000) -> float:
    """Smallest exact Kruskal-Wallis p these group sizes can return.

    H is largest when the groups separate completely in rank order, and the
    floor is the share of deals that reach that maximum. With two animals in
    each of three groups it is 6/90 = 0.067, so such a comparison cannot be
    significant however large the true difference; the panel says that rather
    than printing "n.s.".
    """
    sizes = [int(n) for n in sizes if int(n) > 0]
    if len(sizes) < 2 or _kruskal_partitions(sizes) > max_partitions:
        return float("nan")
    values = np.arange(1.0, sum(sizes) + 1.0)
    null = _kruskal_null(sizes, values)
    return float(np.mean(null >= null.max() - 1e-9))


def one_way_anova(groups: Iterable[Sequence[float]]) -> dict:
    """Ordinary one-way ANOVA on animal-level values."""
    clean = [np.asarray([v for v in g if np.isfinite(v)], float) for g in groups]
    clean = [g for g in clean if g.size > 1]
    out = {"F": float("nan"), "p": float("nan"), "k": len(clean)}
    if len(clean) < 2:
        return out
    F, p = stats.f_oneway(*clean)
    out["F"], out["p"] = float(F), float(p)
    return out


def two_way_anova(df: pd.DataFrame, value: str, a: str, b: str) -> pd.DataFrame:
    """Type-II two-way ANOVA with interaction, via statsmodels.

    Returns an empty frame rather than raising when a cell is missing or the
    design is not estimable, so a figure can degrade to the one-way result.
    """
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        return pd.DataFrame()
    sub = df[[value, a, b]].dropna()
    if sub.empty or sub[a].nunique() < 2 or sub[b].nunique() < 2:
        return pd.DataFrame()
    if sub.groupby([a, b]).size().min() < 2:
        return pd.DataFrame()
    try:
        model = smf.ols(f"Q('{value}') ~ C(Q('{a}')) * C(Q('{b}'))", data=sub).fit()
        table = sm.stats.anova_lm(model, typ=2)
    except Exception:
        return pd.DataFrame()
    table = table.reset_index().rename(columns={"index": "term"})
    table["term"] = table["term"].replace(
        {
            f"C(Q('{a}'))": a,
            f"C(Q('{b}'))": b,
            f"C(Q('{a}')):C(Q('{b}'))": f"{a} x {b}",
        }
    )
    return table


def pairwise_table(
    df: pd.DataFrame,
    value: str,
    group: str,
    order: Sequence[str] | None = None,
    *,
    endpoint: str = "",
    stratum: str = "",
) -> pd.DataFrame:
    """Every pairwise exact MWU on one endpoint, Holm-adjusted within the family."""
    levels = list(order) if order else sorted(df[group].dropna().unique())
    levels = [lv for lv in levels if (df[group] == lv).any()]
    rows = []
    for g1, g2 in combinations(levels, 2):
        a = df.loc[df[group] == g1, value]
        b = df.loc[df[group] == g2, value]
        r = mwu(a, b)
        if min(r["n1"], r["n2"]) < 3:
            r.update(p=np.nan, method="not run: fewer than three units in a group")
        r.update(
            {
                "endpoint": endpoint,
                "stratum": stratum,
                "group1": g1,
                "group2": g2,
                "test": "Mann-Whitney U (two-sided)",
            }
        )
        rows.append(r)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"].to_numpy())
        out["family"] = f"{endpoint}|{stratum}" if stratum else endpoint
        out["family_size"] = len(out)
    return out


def add_bh_across_endpoints(tables: Sequence[pd.DataFrame], key: str = "p") -> pd.DataFrame:
    """Concatenate per-endpoint tables and add one BH q across all of them."""
    merged = pd.concat([t for t in tables if t is not None and not t.empty], ignore_index=True)
    if merged.empty:
        return merged
    merged["p_bh_across_endpoints"] = benjamini_hochberg(merged[key].to_numpy())
    return merged


# numpy renamed `trapz` to `trapezoid` in 2.0; both interpreters are in use here.
_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


def auc_trapezoid(times: Sequence[float], values: Sequence[float]) -> tuple[float, float]:
    """Total and incremental area under a glucose excursion.

    Incremental area subtracts the t=0 value from every point before
    integrating, so it can be negative where glucose falls below baseline. That
    is the standard definition and it is not clipped here.
    """
    t = np.asarray(times, float)
    v = np.asarray(values, float)
    keep = np.isfinite(t) & np.isfinite(v)
    t, v = t[keep], v[keep]
    if t.size < 2:
        return float("nan"), float("nan")
    order = np.argsort(t)
    t, v = t[order], v[order]
    total = float(_TRAPEZOID(v, t))
    incremental = float(_TRAPEZOID(v - v[0], t))
    return total, incremental


def describe_groups(df: pd.DataFrame, value: str, group: str) -> pd.DataFrame:
    """n, mean, SD, median and IQR per group, the numbers a legend quotes."""
    g = df.groupby(group, observed=True)[value]
    out = g.agg(
        n="count",
        mean="mean",
        sd="std",
        median="median",
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        minimum="min",
        maximum="max",
    ).reset_index()
    out["sem"] = out["sd"] / np.sqrt(out["n"].clip(lower=1))
    return out


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


#: Packages whose version can move a number or a pixel. A receipt names each
#: one the stage has imported.
RECEIPT_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "skimage",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "readlif",
    "torch",
)


def _loaded_versions() -> dict:
    return {
        name: getattr(sys.modules[name], "__version__", "unknown")
        for name in RECEIPT_PACKAGES
        if name in sys.modules
    }


def write_receipt(
    figure: str, script: str, inputs: dict, outputs: Sequence[Path], notes: dict | None = None
) -> Path:
    """Record what a stage read, what it wrote, and the hash of every output."""
    fig = figure_dir(figure)
    ensure(fig / "provenance")
    payload = {
        "figure": figure,
        "script": script,
        "script_sha256": sha256_file(Path(script)),
        "shared_code_sha256": {
            str(p.relative_to(PAPER_ROOT)): sha256_file(p)
            for p in sorted((PAPER_ROOT / "scripts" / "shared").glob("*.py"))
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paper_root": str(PAPER_ROOT),
        # The interpreter that ran the stage. This used to be `python3
        # --version`, which names whatever is first on PATH, so a stage run in
        # the paper environment was recorded under the base Python's version.
        "python": f"Python {sys.version.split()[0]}",
        "interpreter": sys.executable,
        "packages": _loaded_versions(),
        "inputs": inputs,
        "outputs": {},
        "notes": notes or {},
    }
    for out in outputs:
        out = Path(out)
        if not out.is_file():
            raise FileNotFoundError(out)
        payload["outputs"][str(out.relative_to(PAPER_ROOT))] = {
            "sha256": sha256_file(out),
            "bytes": out.stat().st_size,
        }
    dest = fig / "provenance" / f"RECEIPT_{Path(script).stem}_{utc_stamp()}.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def save_table(df: pd.DataFrame, path: Path, *, float_fmt: str = "%.6g") -> Path:
    ensure(path.parent)
    df.to_csv(path, index=False, float_format=float_fmt)
    return path


def save_figure(fig, stem: Path) -> list[Path]:
    """Write the 600-dpi PDF and PNG pair a figure or panel is cited under.

    The tight box is given the axis labels on top of everything Matplotlib
    counts by itself. Matplotlib counts an axis label by its centre only, so
    a label wider than its margin -- an x label in the right-hand column, a
    long y label on an isolated panel -- was cut at the edge of the page. The
    labels cannot be handed over alone either: an explicit list replaces
    Matplotlib's own, and then a key set under its axes, a statistic wider
    than its panel or a letter slid left of one was cut instead.
    """
    ensure(stem.parent)
    axes = {id(ax) for ax in fig.axes}
    extra = [a for a in fig.get_default_bbox_extra_artists() if id(a) not in axes]
    extra += [
        label
        for ax in fig.axes
        for label in (ax.xaxis.label, ax.yaxis.label)
        if label.get_visible() and label.get_text()
    ]
    written = []
    for ext in ("pdf", "png"):
        out = stem.with_suffix(f".{ext}")
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(out, dpi=DPI, bbox_extra_artists=extra, metadata=metadata)
        written.append(out)
    return written


# --------------------------------------------------------------------------
# Drawing primitives
# --------------------------------------------------------------------------


def bar_with_points(
    ax,
    df: pd.DataFrame,
    value: str,
    group: str,
    order: Sequence[str],
    *,
    colors: Mapping | None = None,
    marker_by: str | None = None,
    jitter: float = 0.14,
    seed: int = 0,
    bar_alpha: float = 0.30,
    show_n: bool = True,
) -> dict:
    """Mean +/- SD bar with every animal drawn on top of it.

    The bar is a summary; the dots are the data. Marker shape encodes a second
    factor (usually sex) so that colour stays free for the experimental group,
    and the exact n sits under each bar because the groups are small enough
    that the reader must see it.
    """
    colors = colors or COLORS
    rng = np.random.default_rng(seed)
    summary = {}
    for i, level in enumerate(order):
        vals = df.loc[df[group] == level, value].dropna().to_numpy(dtype=float)
        color = colors.get(level, "#7F8C8D")
        if vals.size:
            m, s = float(np.mean(vals)), float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ax.bar(
                i,
                m,
                width=0.62,
                color=color,
                alpha=bar_alpha,
                edgecolor=color,
                linewidth=1.1,
                zorder=2,
            )
            ax.errorbar(
                i, m, yerr=s, color=color, linewidth=1.1, capsize=1.8, capthick=1.1, zorder=4
            )
            summary.setdefault(level, {}).update({"n": int(vals.size), "mean": m, "sd": s})
        # Every animal is drawn, and every animal is drawn the SAME. Values
        # outside the Tukey fences used to be marked with a cross; they are
        # not, because a glyph that singles out a point invites the reader to
        # discount it, and nothing here is ever discounted. The screen still
        # runs and its output is in the figure's source data.
        if marker_by and marker_by in df.columns:
            sub = df[df[group] == level]
            for shape_level, chunk in sub.groupby(marker_by, observed=True):
                v = chunk[value].dropna().to_numpy(dtype=float)
                if not v.size:
                    continue
                x = i + rng.uniform(-jitter, jitter, v.size)
                ax.scatter(
                    x,
                    v,
                    s=7.0,
                    marker=MARKERS.get(shape_level, "o"),
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.8,
                    zorder=5,
                    clip_on=False,
                )
        else:
            x = i + rng.uniform(-jitter, jitter, vals.size)
            ax.scatter(
                x,
                vals,
                s=7.0,
                marker="o",
                facecolor="white",
                edgecolor=color,
                linewidth=0.8,
                zorder=5,
                clip_on=False,
            )
    ax.set_xticks(range(len(order)))
    labels = (
        [f"{lv}\nn = {summary.get(lv, {}).get('n', 0)}" for lv in order] if show_n else list(order)
    )
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(order) - 0.4)
    tidy(ax)
    return summary


def paired_slopes(
    ax,
    pairs: pd.DataFrame,
    *,
    left: str,
    right: str,
    color_by: str | None = None,
    colors: Mapping | None = None,
    marker_by: str | None = None,
    outlier_col: str = "is_outlier",
    labels: tuple[str, str] = ("Vehicle", "Treated"),
    show_median: bool = True,
    default_color: str = "#A81D25",
) -> None:
    """One line per animal between its two eyes, with the medians as bars.

    The line is the datum. A bar chart of the two columns would hide which
    animal went which way, and at five or six pairs that is the whole result.
    Every pair is drawn the same: no pair is singled out as an outlier,
    because none is treated as one.
    """
    colors = colors or {}
    for _, row in pairs.iterrows():
        colour = colors.get(row[color_by], default_color) if color_by else default_color
        ax.plot([0, 1], [row[left], row[right]], color=colour, linewidth=1.0, alpha=0.95, zorder=3)
        marker = MARKERS.get(row[marker_by], "o") if marker_by else "o"
        ax.scatter(
            [0, 1],
            [row[left], row[right]],
            s=11,
            marker=marker,
            facecolor="white",
            edgecolor=colour,
            linewidth=0.9,
            zorder=5,
            clip_on=False,
        )
    for x, column in ((0, left), (1, right)):
        values = pairs[column].dropna().to_numpy(dtype=float)
        if values.size and show_median:
            ax.plot(
                [x - 0.17, x + 0.17],
                [np.median(values)] * 2,
                color=COLORS["ink"],
                linewidth=1.8,
                solid_capstyle="butt",
                zorder=6,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(labels))
    ax.set_xlim(-0.35, 1.35)
    tidy(ax)


def bracket(
    ax,
    i: int,
    j: int,
    y: float,
    text: str,
    *,
    height: float = 0.03,
    color: str = "#17202A",
    fontsize: float = 5.1,
) -> None:
    """A significance bracket that states the number, never only a glyph."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    h = height * span
    ax.plot([i, i, j, j], [y, y + h, y + h, y], color=color, linewidth=0.8, clip_on=False, zorder=6)
    ax.text(
        (i + j) / 2,
        y + h * 1.05,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        fontweight="semibold",
        clip_on=False,
        zorder=6,
    )


def trajectory(
    ax,
    long: pd.DataFrame,
    x: str,
    y: str,
    group: str,
    order: Sequence[str],
    *,
    colors: Mapping | None = None,
    unit: str = "animal_id",
    band: str = "sd",
    thin_alpha: float = 0.38,
    bin_width: float | None = None,
) -> None:
    """Individual traces under a group mean with an SD or SEM band.

    The thin lines are the individual animals. Drawing them is not decoration:
    with n of 4 to 16 per cell the reader has to be able to see how much of the
    band is one animal.

    `bin_width` groups the x axis before averaging. Animals in this study were
    weighed on their own schedule, so at any single exact age only a handful
    contribute; averaging on the raw axis makes the group line jump between
    subsets of animals rather than tracking growth. Binning averages within
    each animal first, then across animals, so the band is always between
    animals.
    """
    colors = colors or COLORS
    for level in order:
        sub = long[long[group] == level]
        if sub.empty:
            continue
        color = colors.get(level, "#7F8C8D")
        for _, trace in sub.groupby(unit, observed=True):
            trace = trace.sort_values(x)
            ax.plot(trace[x], trace[y], color=color, linewidth=0.5, alpha=thin_alpha, zorder=2)
        if bin_width:
            sub = sub.assign(_bin=(sub[x] // bin_width) * bin_width + bin_width / 2)
            sub = (
                sub.groupby([unit, "_bin"], observed=True)[y]
                .mean()
                .reset_index()
                .rename(columns={"_bin": x})
            )
        agg = sub.groupby(x)[y].agg(["mean", "std", "count"]).reset_index()
        agg = agg[agg["count"] >= 2]
        agg["sem"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
        spread = agg["std"] if band == "sd" else agg["sem"]
        ax.plot(agg[x], agg["mean"], color=color, linewidth=1.7, zorder=4, label=level)
        ax.fill_between(
            agg[x],
            agg["mean"] - spread,
            agg["mean"] + spread,
            color=color,
            alpha=0.20,
            linewidth=0,
            zorder=3,
        )
    tidy(ax)


def scale_bar(ax, um_per_px: float, length_um: float = 100.0, **_ignored) -> None:
    """A white scale bar, paper-wide.

    White everywhere rather than picked per image: a bar that changes colour
    between panels reads as if it meant something. A thin dark stroke sits under
    the white so it survives the occasional bright corner without the bar
    itself ever stopping being white.
    """
    import matplotlib.patheffects as pe

    px = length_um / um_per_px
    x1, y1 = ax.get_xlim()[1], ax.get_ylim()[0]
    x0, y0 = x1 * 0.045, y1 * 0.955
    stroke = [pe.withStroke(linewidth=1.4, foreground="black")]
    ax.plot(
        [x0, x0 + px],
        [y0, y0],
        color="white",
        linewidth=1.8,
        solid_capstyle="butt",
        zorder=6,
        path_effects=stroke,
    )
    ax.text(
        x0 + px / 2,
        y0 - y1 * 0.012,
        f"{length_um:.0f} µm",
        color="white",
        fontsize=4.6,
        ha="center",
        va="bottom",
        zorder=6,
        fontweight="bold",
        path_effects=stroke,
    )


def render_panels(
    builders: Mapping[str, callable],
    out_dir: Path,
    stem: str,
    size_mm: tuple[float, float] = (52.0, 40.0),
    sizes: Mapping[str, tuple[float, float]] | None = None,
) -> list[Path]:
    """Re-draw each panel alone, at panel size, into its own English-only file.

    The same builder function draws the panel inside the combined figure and
    here, so an isolated panel cannot drift from the figure it came from.
    `sizes` overrides `size_mm` for the panels it names, for a panel whose
    rows need the height of its cell in the combined figure.
    """
    ensure(out_dir)
    # Clear this figure's panels first. A panel left behind by an earlier
    # layout looks current and is silently stale, and the output validator
    # treats one as an error for exactly that reason.
    for stale in out_dir.glob(f"{stem}_panel_*"):
        stale.unlink()
    written = []
    for letter, builder in builders.items():
        width, height = (sizes or {}).get(letter, size_mm)
        fig, ax = plt.subplots(figsize=(width * MM, height * MM))
        builder(ax)
        written.extend(save_figure(fig, out_dir / f"{stem}_panel_{letter}"))
        plt.close(fig)
    return written
