#!/usr/bin/env python3
"""Figure 2, stage 00: quantify every transverse retinal section, layer by layer.

Use the supplied layer masks after checking the DAPI projection. Reviewer
decisions, including exclusions, take precedence over automated proposals.
Stage 01 restricts layer and profile estimates to complete saline-eye maps.
Depth is measured within each layer from distances to both boundaries.
Whole-section area and intensity summaries do not require a layer map.

Each animal and antibody panel has a separate Otsu threshold per channel.
Pool positive background-corrected tissue pixels from all available eyes
in that panel before measuring either eye. Thus the fellow eye can influence
thresholds even though it contributes no independent animal-level estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage import morphology
from skimage.filters import apply_hysteresis_threshold, threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "shared"))
import paper_common as pc  # noqa: E402

FIG = "Fig2"
DIR = pc.figure_dir(FIG)
OUT = DIR / "source_data"
OVERLAY = DIR / "qc_overlays"
RAW = DIR / "representatives"
REGISTRY = (
    pc.PAPER_ROOT
    / "supplementary_tables"
    / "Supplementary_Table_1_consolidated_imaging_registry.csv"
)

#: The two four-marker panels on transverse sections. Both carry DAPI, Na/K-
#: ATPase and GFAP; they differ in which glucose transporter they stain, so
#: they are different endpoints measured in different sections of the same
#: animals and are never pooled.
PANELS = {"GLUT1_ATP_GFAP": "glut1", "GLUT8_ATP_GFAP": "glut8"}
MARKERS = ("dapi", "transporter", "atpase", "gfap")

#: Acquisitions present on the pendrive that no registry names. They are
#: admitted only when the file name resolves the animal, the eye and the panel
#: unambiguously AND the animal exists in DATA_BASE.csv; the channel map is
#: taken from the other acquisitions of the same session, and the row is
#: flagged `registered = False` everywhere it appears.
UNREGISTERED = {
    "4A3_G8_OD_63X": dict(
        animal_id="4A3",
        eye_code="OD",
        session="21_08_2026",
        relpath="21_08_2026/4A3_G8_OD_63X.lif",
        panel="GLUT8_ATP_GFAP",
    ),
    "4A3_G8_OI_63X": dict(
        animal_id="4A3",
        eye_code="OI",
        session="21_08_2026",
        relpath="21_08_2026/4A3_G8_OI_63X.lif",
        panel="GLUT8_ATP_GFAP",
    ),
}

PROFILE_BINS = 120
SMOOTH_BINS = 2.5
TOPHAT_UM = 12.0  # background scale, several nuclear diameters
MASK_SMOOTH_UM = 2.0
MASK_LOW_RATIO = 0.35  # hysteresis floor, as a fraction of the Otsu level
MASK_CLOSE_UM = 12.0  # wider than a plexiform gap, narrower than the slab
MIN_MASK_COVERAGE = 0.02  # below this there is no section in the frame
MAX_MASK_COVERAGE = 0.97  # above this there is no background to measure from
MIN_BAND_PROMINENCE = 0.15
MIN_BAND_WIDTH_UM = 6.0
MIN_SIDE_FRACTION = 0.03  # smallest acceptable second background component
#: The GFAP peak must sit this far from the mid-depth for the landmark to have
#: resolved the orientation; below it the section is flagged ambiguous.
MIN_POLARITY_CONFIDENCE = 0.30
#: Depth within which GFAP counts as endfoot signal at the inner limiting
#: membrane rather than as radial extension into the retina.
ILM_BAND_DEPTH = 0.10
#: The outermost slice of the depth range is discarded from every
#: depth-resolved statistic. At the mask boundary a bin holds very few pixels
#: and the nerve fibre layer is bright in all four channels, so the last bins
#: carry a spike in every marker at once that is an edge effect and not a
#: layer. Trimming it is what makes the band detection and the polarity rule
#: behave.
EDGE_TRIM = 0.04
MIN_NUCLEUS_UM2 = 4.0
MAX_NUCLEUS_UM2 = 400.0

#: The layer maps (Fig2/layer_hil). A reviewer's accepted map is in masks/; a
#: picture no reviewer decided has the machine's in auto/masks/. In that order:
#: the reviewer's map always wins.
LAYER_HIL = DIR / "layer_hil"
MAP_SOURCES = (
    ("reviewer", LAYER_HIL / "masks", LAYER_HIL / "annotations", "accepted"),
    ("machine", LAYER_HIL / "auto" / "masks", LAYER_HIL / "auto" / "annotations", "machine"),
)
LAYER_CODES = {1: "GCL", 2: "IPL", 3: "INL", 4: "OPL", 5: "ONL"}
NUCLEAR_LAYERS = ("GCL", "INL", "ONL")
#: A layer counts as reached from this much of it in the map: a strip 2 um
#: deep across a 150 um field.
MIN_LAYER_UM2 = 300.0
#: Bins per layer along the laminar position; a bin with fewer pixels than
#: this is left empty rather than drawn from a handful of pixels.
PROFILE_PER_LAYER = 10
MIN_PROFILE_PIXELS = 50


# --------------------------------------------------------------------------
# Image access
# --------------------------------------------------------------------------


def load_projections(path: Path, channels: dict) -> tuple[dict, dict]:
    """Maximum-intensity projections of several channels in ONE pass.

    `channels` maps a marker name to its channel index. Every channel is
    accumulated inside a single walk over the z planes, because these
    containers are one to three gigabytes on a USB drive and reading one four
    times costs four times as long for no benefit.
    """
    from readlif.reader import LifFile

    lif = LifFile(str(path))
    images = list(lif.get_iter_image())
    merged = [im for im in images if im.name.endswith("Merged") and not im.name.endswith("_Lng")]
    if not merged:
        merged = [im for im in images if not im.name.endswith("_Lng")]
    image = max(merged, key=lambda im: im.dims.x * im.dims.y)
    out: dict[str, np.ndarray] = {}
    for z in range(image.dims.z):
        for marker, channel in channels.items():
            plane = np.asarray(image.get_frame(z=z, c=int(channel)), dtype=np.uint16)
            out[marker] = plane if marker not in out else np.maximum(out[marker], plane)
    meta = {
        "series": image.name,
        "width": image.dims.x,
        "height": image.dims.y,
        "z_planes": image.dims.z,
        "channels": image.channels,
        "um_per_px": 1.0 / image.scale[0],
        "acquisition": acquisition_settings(lif, image, channels),
    }
    return out, meta


#: Scan settings that change what a pixel collects, from the image's master
#: setting, under the names the sections table gives them.
SCAN_SETTINGS = {
    "PinholeAiry": "pinhole_airy",
    "Zoom": "zoom",
    "ScanSpeed": "scan_speed_hz",
    "PixelDwellTime": "pixel_dwell_time",
    "LineAverage": "line_average",
    "FrameAverage": "frame_average",
    "Line_Accumulation": "line_accumulation",
    "FrameAccumulation": "frame_accumulation",
    "ObjectiveName": "objective",
    "BitSize": "bit_depth",
}


def acquisition_settings(lif, image, channels: dict) -> dict:
    """What the microscope did for this image, per marker, from the LIF metadata.

    Settings are retained to identify differences between acquisitions.
    Each channel here is one sequential
    setting with one active detector, so channel k is the k-th sequential
    setting; a detector's gain and offset are stored on the master setting.
    """
    out = {"z_step_um": float(1.0 / image.scale[2]) if image.scale[2] else np.nan}
    out["z_extent_um"] = out["z_step_um"] * image.dims.z
    elements = [e for e in lif.xml_root.iter("Element") if e.get("Name") == image.name]
    hardware = next(
        (
            a
            for e in elements[:1]
            for a in e.iter("Attachment")
            if a.get("Name") == "HardwareSetting"
        ),
        None,
    )
    if hardware is None:
        out["acquisition_note"] = "no hardware setting in the metadata"
        return out
    master = next(hardware.iter("ATLConfocalSettingDefinition"), None)
    for key, name in SCAN_SETTINGS.items():
        out[name] = (master.get(key) or "").strip() if master is not None else ""
    gains = {}
    for detector in hardware.iter("Detector"):
        if detector.get("Gain") is not None:
            gains.setdefault(detector.get("Name"), (detector.get("Gain"), detector.get("Offset")))
    listing = hardware.find(".//LDM_Block_Sequential_List")
    sequences = list(listing.iter("ATLConfocalSettingDefinition")) if listing is not None else []
    notes = [] if len(elements) == 1 else [f"{len(elements)} elements named {image.name}"]
    for marker, channel in channels.items():
        k = int(channel)
        if k >= len(sequences):
            notes.append(f"{marker}: channel {k} has no sequential setting")
            continue
        active = [d.get("Name") for d in sequences[k].iter("Detector") if d.get("IsActive") == "1"]
        lines = [
            (line.get("LaserLine"), float(line.get("IntensityDev") or 0))
            for line in sequences[k].iter("LaserLineSetting")
        ]
        out[f"{marker}_channel"] = k
        out[f"{marker}_detector"] = ";".join(active)
        out[f"{marker}_detector_gain"] = ";".join(gains.get(d, ("", ""))[0] for d in active)
        out[f"{marker}_detector_offset"] = ";".join(gains.get(d, ("", ""))[1] for d in active)
        out[f"{marker}_laser"] = ";".join(
            f"{nm} nm {power:.4g}%" for nm, power in lines if power > 0
        )
        if len(active) != 1:
            notes.append(f"{marker}: {len(active)} active detectors in its sequential setting")
    out["acquisition_note"] = "; ".join(notes)
    return out


def tissue_mask(channels: dict, um_per_px: float) -> tuple[np.ndarray, dict]:
    """Section footprint, by hysteresis on the summed channels.

    Two earlier attempts failed in opposite directions. A triangle threshold on
    an 8 um blur swallowed most of the frame, which is harmless for a
    whole-field area fraction and fatal for a depth axis, because the axis then
    measures the frame rather than the retina. A plain Otsu threshold went the
    other way: the plexiform layers are dim, Otsu cuts them out, and the mask
    falls apart into the bright nuclear bands with the dark gaps between them
    counted as background. Keeping the largest piece then measures one band.

    Hysteresis solves both. The Otsu level seeds the mask on the bright nuclear
    layers; the mask then grows down to a third of that level, but only into
    territory connected to a seed. The dim plexiform layers are connected and
    join; the true background is not and does not.
    """
    total = np.zeros(next(iter(channels.values())).shape, dtype=np.float32)
    for image in channels.values():
        image = image.astype(np.float32)
        lo, hi = np.percentile(image, (1, 99.5))
        total += np.clip((image - lo) / max(hi - lo, 1.0), 0, 1)
    smooth = ndi.gaussian_filter(total, sigma=max(MASK_SMOOTH_UM / um_per_px, 1.0))
    high = threshold_otsu(smooth)
    mask = apply_hysteresis_threshold(smooth, high * MASK_LOW_RATIO, high)
    mask = morphology.binary_closing(
        mask, morphology.disk(max(int(round(MASK_CLOSE_UM / um_per_px)), 2))
    )
    mask = ndi.binary_fill_holes(mask)
    # The smallest object worth keeping is a scale in micrometres, but a 1024
    # square crop is smaller than that scale, and an absolute minimum then
    # deletes the whole section. It is therefore capped as a share of the frame.
    min_size = int(min(2e4 / um_per_px**2, 0.02 * mask.size))
    mask = morphology.remove_small_objects(mask, min_size=max(min_size, 64))
    labels, n = ndi.label(mask)
    if n > 1:
        sizes = ndi.sum(mask, labels, range(1, n + 1))
        mask = labels == (1 + int(np.argmax(sizes)))
    mask = ndi.binary_fill_holes(mask)
    coverage = float(mask.mean())
    info = {"mask_frame_fraction": coverage, "mask_note": ""}
    if coverage > MAX_MASK_COVERAGE:
        info["mask_note"] = (
            f"the mask covers {coverage:.2f} of the frame: there "
            "is no resolvable background, so the section has no "
            "two faces and no depth axis"
        )
    elif coverage < MIN_MASK_COVERAGE:
        info["mask_note"] = (
            f"the mask covers only {coverage:.3f} of the frame: " "too little tissue to measure"
        )
    return mask, info


# --------------------------------------------------------------------------
# Depth coordinate
# --------------------------------------------------------------------------


def depth_field(mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Normalised depth u and local thickness across the slab.

    Returns (u, thickness_px, info). `u` is 0 on one face and 1 on the other,
    measured along the local normal; `thickness_px` is dA + dB, the slab
    thickness at that pixel.
    """
    info = {"depth_axis": False, "depth_note": "", "minor_side_fraction": np.nan}
    background = ~mask
    labels, n = ndi.label(background)
    if n < 2:
        info["depth_note"] = (
            "the section does not span the frame: its "
            "background is one connected region, so the two "
            "faces cannot be told apart"
        )
        return None, None, info
    sizes = ndi.sum(background, labels, range(1, n + 1))
    order = np.argsort(sizes)[::-1] + 1
    minor = float(sizes[order[1] - 1] / background.sum())
    info["minor_side_fraction"] = minor
    if minor < MIN_SIDE_FRACTION:
        info["depth_note"] = (
            f"the smaller background side is only {minor:.3f} "
            "of the background, which is a notch rather than "
            "a face"
        )
        return None, None, info
    side_a = ndi.distance_transform_edt(labels != order[0])
    side_b = ndi.distance_transform_edt(labels != order[1])
    thickness = side_a + side_b
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(thickness > 0, side_a / thickness, np.nan)
    info["depth_axis"] = True
    info["depth_note"] = f"two faces, smaller side {minor:.2f} of the background"
    return u, thickness, info


def binned_profile(
    u: np.ndarray, mask: np.ndarray, values: np.ndarray, bins: int = PROFILE_BINS
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of `values` in each depth bin, and the pixel count per bin."""
    uu = u[mask]
    vv = values[mask].astype(np.float64)
    keep = np.isfinite(uu)
    index = np.clip((uu[keep] * bins).astype(int), 0, bins - 1)
    total = np.bincount(index, weights=vv[keep], minlength=bins)
    count = np.bincount(index, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean, count


def nuclear_objects(
    dapi_positive: np.ndarray, um_per_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label the DAPI-positive mask into nuclei and return their positions.

    Densely packed photoreceptor somata merge under a plain threshold, so an
    object here is a nucleus or a small clump, not reliably one cell. That is
    enough for the two things it is used for: counting nuclei per unit area,
    which separates the outer nuclear layer from everything else, and the
    typical object size, which is smallest there for the same reason.
    """
    labels, n = ndi.label(dapi_positive)
    if n == 0:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int))
    # Centroids by bincount rather than `ndi.center_of_mass`: a dense retinal
    # section holds tens of thousands of objects and that function costs the
    # number of labels TIMES the number of pixels, which turns a one-second
    # step into a twenty-minute one.
    flat = labels.ravel()
    counts = np.bincount(flat)
    rows, cols = np.indices(labels.shape)
    sum_r = np.bincount(flat, weights=rows.ravel(), minlength=counts.size)
    sum_c = np.bincount(flat, weights=cols.ravel(), minlength=counts.size)
    areas = counts[1:] * um_per_px**2
    keep = np.flatnonzero((areas >= MIN_NUCLEUS_UM2) & (areas <= MAX_NUCLEUS_UM2)) + 1
    if keep.size == 0:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int))
    centroids = np.column_stack([sum_r[keep] / counts[keep], sum_c[keep] / counts[keep]])
    return centroids, areas[keep - 1], keep


def packing_profile(
    centroids: np.ndarray,
    u: np.ndarray,
    mask: np.ndarray,
    um_per_px: float,
    bins: int = PROFILE_BINS,
) -> np.ndarray:
    """Nuclei per square millimetre in each depth bin."""
    out = np.full(bins, np.nan)
    if centroids.size == 0:
        return out
    rows = np.clip(np.round(centroids[:, 0]).astype(int), 0, u.shape[0] - 1)
    cols = np.clip(np.round(centroids[:, 1]).astype(int), 0, u.shape[1] - 1)
    depths = u[rows, cols]
    finite = np.isfinite(depths)
    index = np.clip((depths[finite] * bins).astype(int), 0, bins - 1)
    counts = np.bincount(index, minlength=bins)
    area = (
        np.bincount(np.clip((u[mask] * bins).astype(int), 0, bins - 1), minlength=bins)
        * um_per_px**2
        / 1e6
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(area > 0, counts / np.maximum(area, 1e-9), np.nan)
    return out


def detect_bands(density: np.ndarray, thickness_um: float) -> list[dict]:
    """Nuclear bands along the depth profile, as fractional depth intervals.

    A band is a peak in the DAPI-positive area fraction. Its extent is taken at
    half prominence, which is where the nuclear layer gives way to the
    plexiform gap on either side. Bands narrower than MIN_BAND_WIDTH_UM are
    noise at this pixel size and are dropped.
    """
    bins = density.size
    filled = np.nan_to_num(density, nan=float(np.nanmin(density)))
    smooth = ndi.gaussian_filter1d(filled, SMOOTH_BINS)
    span = smooth.max() - smooth.min()
    if span <= 0:
        return []
    normalised = (smooth - smooth.min()) / span
    peaks, props = find_peaks(
        normalised, prominence=MIN_BAND_PROMINENCE, distance=max(int(0.04 * bins), 3)
    )
    if peaks.size == 0:
        return []
    bands = []
    for k, peak in enumerate(peaks):
        height = normalised[peak] - props["prominences"][k] / 2.0
        lo = peak
        while lo > 0 and normalised[lo] > height:
            lo -= 1
        hi = peak
        while hi < bins - 1 and normalised[hi] > height:
            hi += 1
        u_lo, u_hi = lo / bins, (hi + 1) / bins
        width_um = (u_hi - u_lo) * thickness_um
        if width_um < MIN_BAND_WIDTH_UM:
            continue
        bands.append(
            {
                "u_peak": (peak + 0.5) / bins,
                "u_lo": u_lo,
                "u_hi": u_hi,
                "width_um": width_um,
                "peak_density": float(density[peak]),
                "mass": float(np.nansum(density[lo : hi + 1]) / bins),
            }
        )
    return bands


def dapi_polarity_cues(
    density: np.ndarray, thickness_um: float, packing: np.ndarray | None
) -> dict:
    """Every DAPI-only orientation cue, recorded and not acted on.

    Each returns True when it says the OUTER face is at high u, which is the
    orientation the section is already in. They are kept so that the agreement
    between DAPI geometry and the anatomical landmark can be measured rather
    than assumed, and that agreement is reported in the figure.

      gap     of the two cell-poor gaps between three nuclear bands, the inner
              one -- the IPL -- is two to four times thicker than the OPL, so
              the wider gap is the IPL and the band beyond it is the GCL.
      packing photoreceptor somata are small and stacked many deep, so the
              outer nuclear layer carries far more nuclei per unit area.
      mass    the half of the section carrying more DAPI is the outer half.
    """
    cues = {
        "cue_gap": None,
        "cue_packing": None,
        "cue_mass": None,
        "cue_gap_margin": np.nan,
        "cue_packing_margin": np.nan,
        "cue_mass_margin": np.nan,
    }
    bands = detect_bands(density, thickness_um)
    if len(bands) >= 3:
        ordered = sorted(bands, key=lambda b: b["u_peak"])
        widths = [
            max(ordered[i + 1]["u_lo"] - ordered[i]["u_hi"], 0.0) for i in range(len(ordered) - 1)
        ]
        inner_gap, outer_gap = widths[0], widths[-1]
        total = inner_gap + outer_gap
        if total > 0:
            cues["cue_gap"] = bool(inner_gap > outer_gap)
            cues["cue_gap_margin"] = float(abs(inner_gap - outer_gap) / total)
    if packing is not None and np.isfinite(packing).sum() >= 10:
        half = packing.size // 2
        inner = float(np.nanmean(packing[:half]))
        outer = float(np.nanmean(packing[half:]))
        if inner + outer > 0:
            cues["cue_packing"] = bool(outer > inner)
            cues["cue_packing_margin"] = float(abs(outer - inner) / (inner + outer))
    half = density.size // 2
    inner = float(np.nanmean(density[:half]))
    outer = float(np.nanmean(density[half:]))
    if inner + outer > 0:
        cues["cue_mass"] = bool(outer > inner)
        cues["cue_mass_margin"] = float(abs(outer - inner) / (inner + outer))
    return cues


def choose_polarity(gfap_density: np.ndarray) -> tuple[bool, float, str]:
    """Decide which end of u is the INNER (vitreal) face, from the GFAP band.

    GFAP forms a dense band at the inner limiting membrane, where the Muller
    endfeet and the astrocytes of the nerve fibre layer sit, so the face
    carrying more GFAP is the inner face.

    The rule compares the two FACES rather than locating a single maximum.
    Several sections carry GFAP at both edges -- a gliotic retina has endfeet
    at the inner face and some signal in the outer plexiform layer -- and the
    position of the largest peak then flips with the smoothing width, which is
    not a property of the retina. The mean density over the outermost tenth of
    the depth at each face is stable, and the normalised difference between
    the two is both the decision and an honest confidence in it: near zero
    means the two faces carry the same amount of GFAP and the landmark has not
    resolved the section, which is what flags it.
    """
    density = np.nan_to_num(gfap_density)
    if density.max() <= 0:
        return False, 0.0, "GFAP absent: orientation not resolved"
    edge = max(int(round(ILM_BAND_DEPTH * density.size)), 1)
    low = float(np.mean(density[:edge]))
    high = float(np.mean(density[-edge:]))
    total = low + high
    if total <= 0:
        return False, 0.0, "no GFAP at either face: orientation not resolved"
    confidence = abs(high - low) / total
    # GFAP must end up at LOW u, which is the inner face.
    return high > low, float(confidence), "GFAP band at the inner limiting membrane"


# --------------------------------------------------------------------------
# Layer maps
# --------------------------------------------------------------------------


def hil_pictures() -> pd.DataFrame:
    """Every picture the layer HIL extracted, with the hash of its DAPI projection."""
    return pd.read_csv(LAYER_HIL / "PICTURES.csv", dtype=str, keep_default_na=False)


def find_layer_map(idname: str, series: str, dapi: np.ndarray, pictures: pd.DataFrame) -> dict:
    """The layer map of the image measured here, and where it came from.

    The picture is the one the layer HIL extracted from the same image of the
    same container -- its first tile, for the one tile scan LAS X never merged,
    which is also the tile read here. Its DAPI projection must be this one, bit
    for bit, or the map would index other pixels, and it is then refused.
    """
    out = {
        "layer_map_source": "none",
        "layer_map_picture": "",
        "layer_map_sha256": "",
        "layer_map_note": "",
    }
    tile = pd.to_numeric(pictures["tile"], errors="coerce").fillna(0)
    rows = pictures[(pictures["idname"] == idname) & (pictures["series"] == series) & (tile == 0)]
    if len(rows) != 1:
        out["layer_map_note"] = f"{len(rows)} layer-HIL pictures match {idname} / {series}"
        return out
    row = rows.iloc[0]
    pid = row["picture_id"]
    out["layer_map_picture"] = pid
    digest = hashlib.sha256(np.ascontiguousarray(dapi).tobytes()).hexdigest()
    if digest != row["dapi_sha256"]:
        out["layer_map_note"] = (
            "the DAPI projection measured here differs from the one " "the map was drawn on"
        )
        return out
    for source, masks, records, decision in MAP_SOURCES:
        record_path, mask_path = records / f"{pid}.json", masks / f"{pid}_layers.npy"
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if source == "reviewer" and record.get("decision") == "excluded":
            out["layer_map_note"] = "excluded by reviewer: " + str(
                record.get("exclusion_reason") or "unspecified"
            )
            return out
        if record.get("decision") == decision and not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        if record.get("decision") != decision:
            continue
        if source == "machine" and not record.get("usable", False):
            # A machine map in pieces is not a lamination (layer HIL step 03
            # says which); the section then has no map rather than a wrong one.
            out["layer_map_note"] = (
                f"the machine's map is not usable: {record.get('fragmented_share', float('nan')):.0%} "
                "of its layer area lies outside each layer's main piece"
            )
            return out
        labels = np.load(mask_path)
        if labels.shape != dapi.shape:
            out["layer_map_note"] = (
                f"the {source}'s map is {labels.shape}, the " f"projection {dapi.shape}"
            )
            return out
        out.update(
            layer_map_source=source,
            labels=labels.astype(np.uint8),
            record=record,
            layer_map_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest(),
        )
        return out
    out["layer_map_note"] = "no map: neither a reviewer's nor the machine's"
    return out


def layers_present(labels: np.ndarray, um_per_px: float) -> list[int]:
    """The layer codes the map holds at least MIN_LAYER_UM2 of."""
    counts = np.bincount(labels.ravel(), minlength=6)
    return [k for k in LAYER_CODES if counts[k] * um_per_px**2 >= MIN_LAYER_UM2]


def laminar_geometry(labels: np.ndarray, present: list[int]) -> dict:
    """Position across its layer, and the layer's local thickness, for every pixel.

    For a pixel of layer k, d_in is its distance to what lies inside the layer
    -- the layers of lower index or, for the innermost layer the map holds, the
    background on its vitreal side -- and d_out its distance to what lies
    outside it. Background is vitreal where the layer it touches is the
    innermost the map holds and scleral where it is the outermost. The position
    across the layer is t = d_in / (d_in + d_out), and the layer's local
    thickness is d_in + d_out - 1 pixels, each distance running to the centre of
    the first pixel beyond the boundary. A pixel nearer the edge of the frame
    than to either boundary gets neither, because its boundary may lie beyond
    the frame. Returns the laminar position (k - 1 + t, 0 at the vitreal edge
    of the GCL, 5 at the scleral edge of the ONL), the local thickness in
    pixels, and the retina's median thickness in pixels where the map holds
    both of its edges.
    """
    h, w = labels.shape
    position = np.full(labels.shape, np.nan, dtype=np.float32)
    thickness = np.full(labels.shape, np.nan, dtype=np.float32)
    out = {"position": position, "thickness": thickness, "retina_thickness_px": np.nan}
    if not present:
        return out
    retina = labels > 0
    rows = np.arange(h, dtype=np.float32)[:, None]
    cols = np.arange(w, dtype=np.float32)[None, :]
    to_edge = np.minimum(np.minimum(rows + 1, h - rows), np.minimum(cols + 1, w - cols))
    _, (iy, ix) = ndi.distance_transform_edt(~retina, return_indices=True)
    touching = labels[iy, ix]
    del iy, ix
    vitreal = ~retina & (touching == min(present))
    scleral = ~retina & (touching == max(present))
    del touching
    for k in present:
        inner = retina & (labels < k)
        if k == min(present):
            inner = inner | vitreal
        outer = labels > k
        if k == max(present):
            outer = outer | scleral
        if not inner.any() or not outer.any():
            continue
        layer = labels == k
        d_in = ndi.distance_transform_edt(~inner)[layer]
        d_out = ndi.distance_transform_edt(~outer)[layer]
        seen = to_edge[layer] > np.maximum(d_in, d_out)
        total = d_in + d_out
        across = np.clip(d_in / np.maximum(total, 1e-6), 0.0, 1.0)
        position[layer] = np.where(seen, (k - 1) + across, np.nan)
        thickness[layer] = np.where(seen, np.maximum(total - 1.0, 0.0), np.nan)
    if min(present) == 1 and max(present) == 5 and vitreal.any() and scleral.any():
        d_v = ndi.distance_transform_edt(~vitreal)[retina]
        d_s = ndi.distance_transform_edt(~scleral)[retina]
        seen = to_edge[retina] > np.maximum(d_v, d_s)
        if seen.any():
            out["retina_thickness_px"] = float(np.median(d_v[seen] + d_s[seen] - 1.0))
    return out


def map_layer_rows(
    labels: np.ndarray,
    geometry: dict,
    present: list[int],
    channels: dict,
    above: dict,
    um: float,
    centroids: np.ndarray,
    areas: np.ndarray,
    corrected: dict | None = None,
) -> list[dict]:
    """Every endpoint, inside each layer of the map.

    `corrected` is the background-corrected signal the thresholds were applied
    to; with it, each marker also gets the two intensity endpoints, the mean
    signal of its positive pixels and the integrated intensity.
    """
    thickness = {}
    for k in present:
        local = geometry["thickness"][labels == k]
        local = local[np.isfinite(local)]
        thickness[k] = float(np.median(local) * um) if local.size else np.nan
    complete = [thickness.get(k, np.nan) for k in LAYER_CODES]
    retina_sum = float(np.sum(complete)) if np.all(np.isfinite(complete)) else np.nan
    if centroids.size:
        rows_c = np.clip(np.round(centroids[:, 0]).astype(int), 0, labels.shape[0] - 1)
        cols_c = np.clip(np.round(centroids[:, 1]).astype(int), 0, labels.shape[1] - 1)
        nucleus_layer = labels[rows_c, cols_c]
    out = []
    for k in present:
        name = LAYER_CODES[k]
        region = labels == k
        area = int(region.sum())
        row = {
            "layer": name,
            "kind": "nuclear" if name in NUCLEAR_LAYERS else "plexiform",
            "pixels": area,
            "area_um2": float(area * um**2),
            # The fraction is the primary thickness endpoint: an oblique cut
            # inflates every layer by the same factor, so the share of the
            # retina a layer occupies is invariant to obliquity where the
            # value in micrometres is not. It needs every layer measured.
            "thickness_um": thickness[k],
            "thickness_fraction": (
                thickness[k] / retina_sum if np.isfinite(retina_sum) else np.nan
            ),
            "thickness_pixels_measured": int(np.isfinite(geometry["thickness"][region]).sum()),
        }
        for marker in MARKERS:
            if marker not in channels:
                continue
            row[f"{marker}_area_fraction"] = float((above[marker] & region).sum() / area)
            row[f"{marker}_mean_intensity"] = float(channels[marker][region].mean())
            if corrected is not None and marker in corrected:
                # Intensity AND area: the background-corrected signal summed
                # over the layer's positive pixels, per pixel of layer. It is
                # the area fraction times the mean signal of the positive
                # pixels -- ImageJ's integrated density per unit area. It is in
                # camera units, so it is compared only within a pair (one
                # session, one gain), as a ratio.
                signal = corrected[marker][above[marker] & region].astype(np.float64)
                row[f"{marker}_positive_intensity"] = (
                    float(signal.mean()) if signal.size else np.nan
                )
                row[f"{marker}_integrated_intensity"] = float(signal.sum() / area)
        # Colocalisation of the transporter with the ion pump, as for the
        # whole section: shares of two masks of the same layer, unaffected by
        # the section's gain.
        if "transporter" in above and "atpase" in above:
            t = above["transporter"] & region
            a = above["atpase"] & region
            both = int((t & a).sum())
            row["transporter_on_atpase"] = both / int(t.sum()) if t.any() else np.nan
            row["atpase_on_transporter"] = both / int(a.sum()) if a.any() else np.nan
            union = int((t | a).sum())
            row["transporter_atpase_jaccard"] = both / union if union else np.nan
        if "gfap" in above and "dapi" in above:
            g = above["gfap"] & region
            row["gfap_on_dapi"] = float((g & above["dapi"]).sum() / g.sum()) if g.any() else np.nan
        if centroids.size:
            inside = nucleus_layer == k
            area_mm2 = area * um**2 / 1e6
            row["n_nuclei"] = int(inside.sum())
            row["nuclear_density_per_mm2"] = float(inside.sum() / area_mm2)
            row["median_nucleus_area_um2"] = (
                float(np.median(areas[inside])) if inside.any() else np.nan
            )
        out.append(row)
    return out


def map_profile(
    geometry: dict, channels: dict, above: dict, corrected: dict | None = None
) -> pd.DataFrame:
    """Every marker along the laminar position, PROFILE_PER_LAYER bins per layer.

    With `corrected`, each marker also gets its integrated intensity per bin:
    the background-corrected signal of the positive pixels, zero elsewhere,
    averaged over the bin. Normalised to its own total over the section it is
    the marker's laminar DISTRIBUTION, which weighs intensity and area together
    after thresholding. Normalisation does not correct for acquisition differences.
    """
    bins = len(LAYER_CODES) * PROFILE_PER_LAYER
    position = geometry["position"]
    seen = np.isfinite(position)
    index = np.clip((position[seen] * PROFILE_PER_LAYER).astype(int), 0, bins - 1)
    count = np.bincount(index, minlength=bins)
    enough = count >= MIN_PROFILE_PIXELS

    def mean(values):
        total = np.bincount(index, weights=values[seen].astype(np.float64), minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(enough, total / np.maximum(count, 1), np.nan)

    frame = {
        "laminar_position": (np.arange(bins) + 0.5) / PROFILE_PER_LAYER,
        "layer": [LAYER_CODES[1 + i // PROFILE_PER_LAYER] for i in range(bins)],
        "pixels": count.astype(float),
    }
    for marker in MARKERS:
        if marker in channels:
            frame[f"{marker}_area_fraction"] = mean(above[marker])
            frame[f"{marker}_intensity"] = mean(channels[marker])
            if corrected is not None and marker in corrected:
                frame[f"{marker}_integrated"] = mean(
                    np.where(above[marker], corrected[marker], 0.0)
                )
    return pd.DataFrame(frame)


def map_section_fields(
    found: dict,
    labels: np.ndarray | None,
    geometry: dict | None,
    present: list[int],
    above: dict,
    um: float,
) -> dict:
    """What the map says about the whole section, and where the map came from."""
    record = found.get("record") or {}
    out = {
        k: found.get(k, "")
        for k in ("layer_map_source", "layer_map_picture", "layer_map_sha256", "layer_map_note")
    }
    out.update(
        layers_present=";".join(LAYER_CODES[k] for k in present),
        n_layers_present=len(present),
        map_complete=present == list(LAYER_CODES),
    )
    if found.get("layer_map_source") == "reviewer":
        # A v1 record (the reference map) names its channels `channels_used`.
        viewed = record.get("channels_viewed") or record.get("channels_used") or []
        names = [str(c.get("name", c)) if isinstance(c, dict) else str(c) for c in viewed]
        dapi_only = record.get("dapi_only")
        if dapi_only is None and names:
            dapi_only = names == ["DAPI"]
        out.update(
            layer_map_reviewer=record.get("reviewer", ""),
            layer_map_channels_viewed=";".join(names),
            layer_map_dapi_only=dapi_only,
        )
    elif found.get("layer_map_source") == "machine":
        out.update(
            layer_map_confidence=record.get("mean_confidence", np.nan),
            layer_map_model=record.get("model_sha256", ""),
        )
    complete = out["map_complete"]
    out["map_retinal_thickness_um"] = (
        geometry["retina_thickness_px"] * um if geometry is not None else np.nan
    )
    if labels is None or not complete:
        out["gfap_beyond_gcl_fraction"] = np.nan
        for marker in MARKERS:
            out[f"{marker}_laminar_centroid"] = np.nan
        return out
    # This spatial fraction does not identify a cell type.
    gfap = above["gfap"] & (labels > 0)
    out["gfap_beyond_gcl_fraction"] = (
        float((gfap & (labels >= 2)).sum() / gfap.sum()) if gfap.any() else np.nan
    )
    position = geometry["position"]
    for marker in MARKERS:
        sel = above[marker] & np.isfinite(position)
        # 0 at the vitreal edge of the GCL, 1 at the scleral edge of the ONL.
        out[f"{marker}_laminar_centroid"] = (
            float(position[sel].mean() / len(LAYER_CODES)) if sel.any() else np.nan
        )
    return out


# --------------------------------------------------------------------------
# Per-section quantification
# --------------------------------------------------------------------------


def background_corrected(image: np.ndarray, um_per_px: float) -> np.ndarray:
    """Remove the smooth background, keeping structure at marker scale.

    A morphological white top-hat is the textbook choice, but at 0.18 um/px
    the structuring element is a 66-pixel disk over a 1940-square mosaic and
    takes minutes per channel. A Gaussian high-pass at the same scale removes
    the same smooth component in linear time; the residual is clipped at zero
    so that the result is a top-hat in behaviour as well as in intent.
    """
    values = image.astype(np.float32)
    sigma = max(TOPHAT_UM / um_per_px, 1.0)
    return np.clip(values - ndi.gaussian_filter(values, sigma=sigma), 0.0, None)


def region_metrics(
    name: str,
    region: np.ndarray,
    u: np.ndarray,
    thickness_um: float,
    channels: dict,
    positive: dict,
    u_lo: float,
    u_hi: float,
) -> dict:
    """Every endpoint, inside one depth interval of one section."""
    area = int(region.sum())
    out = {
        "layer": name,
        "u_lo": float(u_lo),
        "u_hi": float(u_hi),
        # The fraction is the primary thickness endpoint. An oblique cut
        # inflates every layer by the same factor, 1 / cos of the cut angle,
        # so the fraction of the slab a layer occupies is invariant to
        # obliquity where the value in micrometres is not.
        "thickness_fraction": float(u_hi - u_lo),
        "thickness_um": float((u_hi - u_lo) * thickness_um),
        "pixels": area,
    }
    if area == 0:
        return out
    for marker in MARKERS:
        if marker not in channels:
            continue
        mask_m = positive[marker] & region
        out[f"{marker}_area_fraction"] = float(mask_m.sum() / area)
        out[f"{marker}_mean_intensity"] = float(channels[marker][region].mean())
        values = u[region]
        weights = channels[marker][region].astype(np.float64)
        total = weights.sum()
        out[f"{marker}_depth_centroid"] = (
            float((values * weights).sum() / total) if total > 0 else np.nan
        )
    # Colocalisation of the transporter with the ion pump: the share of
    # transporter-positive pixels that are also ATPase-positive (Manders M1).
    # It is a ratio of two masks derived from the same section and is therefore
    # unaffected by that section's gain.
    if "transporter" in positive and "atpase" in positive:
        t = positive["transporter"] & region
        a = positive["atpase"] & region
        out["transporter_on_atpase"] = float((t & a).sum() / t.sum()) if t.sum() else np.nan
        out["atpase_on_transporter"] = float((t & a).sum() / a.sum()) if a.sum() else np.nan
        union = (t | a).sum()
        out["transporter_atpase_jaccard"] = float((t & a).sum() / union) if union else np.nan
    if "gfap" in positive and "dapi" in positive:
        g = positive["gfap"] & region
        out["gfap_on_dapi"] = float((g & positive["dapi"]).sum() / g.sum()) if g.sum() else np.nan
    return out


def quantify_pair(
    rows: pd.DataFrame,
    panel: str,
    overlays: bool,
    verbose: bool,
    pictures: pd.DataFrame,
    representatives: set[str] | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Quantify the one or two eyes of one animal in one antibody panel.

    Both eyes are loaded together so that one threshold per channel, derived
    from their pooled tissue pixels, can be applied to both. They were acquired
    in the same session. Raw intensity summaries are exploratory.

    Returns the section records, the layer rows (each layer of the map, and the
    WHOLE row of the slab) and the laminar profiles.
    """
    transporter = PANELS[panel]
    loaded = {}
    for _, row in rows.iterrows():
        path = pc.imaging_path(row["source_relpath"])
        index = {
            "dapi": row.get("index_dapi"),
            "gfap": row.get("index_gfap"),
            "atpase": row.get("index_atpase"),
            "transporter": row.get(f"index_{transporter}"),
        }
        if any(pd.isna(v) for v in index.values()):
            if verbose:
                print(f"    {row['idname']}: incomplete channel map, skipped")
            continue
        channels, meta = load_projections(path, index)
        um = meta["um_per_px"]
        mask, mask_info = tissue_mask(channels, um)
        hat = {m: background_corrected(img, um) for m, img in channels.items()}
        loaded[row["idname"]] = {
            "row": row,
            "channels": channels,
            "hat": hat,
            "mask": mask,
            "meta": meta,
            "um": um,
            "mask_info": mask_info,
        }
        if verbose:
            print(
                f"    {row['idname']}: {meta['width']}x{meta['height']} "
                f"z={meta['z_planes']} {um:.4f} um/px"
            )

    if not loaded:
        return [], [], []

    thresholds = {}
    for marker in MARKERS:
        pooled = np.concatenate([d["hat"][marker][d["mask"]].ravel() for d in loaded.values()])
        pooled = pooled[pooled > 0]
        thresholds[marker] = float(threshold_otsu(pooled)) if pooled.size else np.inf

    sections, layer_rows, profiles = [], [], []
    for idname, d in loaded.items():
        row, mask, um = d["row"], d["mask"], d["um"]
        positive = {m: (d["hat"][m] > thresholds[m]) & mask for m in MARKERS}
        u, thick_px, info = depth_field(mask)
        if d["mask_info"]["mask_note"]:
            u, thick_px = None, None
            info = {
                "depth_axis": False,
                "depth_note": d["mask_info"]["mask_note"],
                "minor_side_fraction": np.nan,
            }

        record = {
            "idname": idname,
            "animal_id": row["animal_id"],
            "sex": row.get("sex"),
            "stage": row.get("stage"),
            "eye": row["eye_code"],
            "therapy": row.get("therapy_allocated"),
            "panel": panel,
            "transporter": transporter.upper(),
            "session": row.get("folder"),
            "source_relpath": row["source_relpath"],
            "registered": bool(row.get("registered", True)),
            "um_per_px": um,
            "z_planes": d["meta"]["z_planes"],
            "mosaic_series": d["meta"]["series"],
            "section_area_mm2": float(mask.sum() * um**2 / 1e6),
            **{f"threshold_{m}": thresholds[m] for m in MARKERS},
            **d["mask_info"],
            **info,
            **d["meta"].get("acquisition", {}),
        }
        for marker in MARKERS:
            record[f"{marker}_area_fraction_section"] = float(
                positive[marker].sum() / max(mask.sum(), 1)
            )
            record[f"{marker}_mean_intensity_section"] = float(d["channels"][marker][mask].mean())
            # The whole field's integrated intensity, as in the layers: the
            # corrected signal of the positive pixels over the tissue's pixels,
            # which is the positive area times their mean signal (whole-section intensity).
            signal = d["hat"][marker][positive[marker]].astype(np.float64)
            record[f"{marker}_integrated_intensity_section"] = float(
                signal.sum() / max(mask.sum(), 1)
            )
            record[f"{marker}_positive_intensity_section"] = (
                float(signal.mean()) if signal.size else np.nan
            )

        # The layers, from the section's map. They need no slab axis, so a
        # section without one still has its layers. Positivity uses the same
        # thresholds as the whole section, over the layers the map draws.
        found = find_layer_map(idname, d["meta"]["series"], d["channels"]["dapi"], pictures)
        labels = found.get("labels")
        above = {m: d["hat"][m] > thresholds[m] for m in MARKERS}
        present = layers_present(labels, um) if labels is not None else []
        geometry = laminar_geometry(labels, present) if labels is not None else None
        record.update(map_section_fields(found, labels, geometry, present, above, um))
        if labels is not None:
            centroids_map, areas_map, _ = nuclear_objects(above["dapi"] & (labels > 0), um)
            for metrics in map_layer_rows(
                labels,
                geometry,
                present,
                d["channels"],
                above,
                um,
                centroids_map,
                areas_map,
                corrected=d["hat"],
            ):
                metrics.update(
                    idname=idname,
                    animal_id=row["animal_id"],
                    eye=row["eye_code"],
                    therapy=row.get("therapy_allocated"),
                    panel=panel,
                    stage=row.get("stage"),
                    transporter=transporter.upper(),
                    layer_map_source=found["layer_map_source"],
                )
                layer_rows.append(metrics)
            profile = map_profile(geometry, d["channels"], above, corrected=d["hat"])
            profile["idname"] = idname
            profile["animal_id"] = row["animal_id"]
            profile["eye"] = row["eye_code"]
            profile["therapy"] = row.get("therapy_allocated")
            profile["panel"] = panel
            profile["stage"] = row.get("stage")
            profile["layer_map_source"] = found["layer_map_source"]
            profiles.append(profile)
            if overlays:
                write_overlay(idname, d, labels, geometry, found["layer_map_source"])
            if (found["layer_map_source"] == "reviewer" and record["map_complete"]) or (
                representatives and idname in representatives
            ):
                write_representative(
                    idname,
                    d,
                    labels,
                    found["layer_map_source"],
                    record["map_complete"],
                    found.get("record") or {},
                )
        if verbose:
            source = found["layer_map_source"]
            print(
                f"    {idname}: "
                + (f"map by the {source}" if source != "none" else "no layer map")
                + f" ({found['layer_map_picture'] or '-'}), layers "
                f"{record['layers_present'] or 'none'}"
                + (f"; {found['layer_map_note']}" if found["layer_map_note"] else ""),
                flush=True,
            )

        if not info["depth_axis"]:
            record.update(n_nuclear_bands=0)
            sections.append(record)
            continue

        thickness_um = float(np.median(thick_px[mask & (u > 0.4) & (u < 0.6)]) * um)
        # Rescale u so that the trimmed core spans the full 0..1 range. The
        # bins that are dropped are the ones at the mask boundary, where the
        # bin population collapses and the bright nerve fibre layer produces a
        # simultaneous spike in all four channels that is an edge effect.
        core = mask & (u > EDGE_TRIM) & (u < 1.0 - EDGE_TRIM)
        u = (u - EDGE_TRIM) / (1.0 - 2 * EDGE_TRIM)
        mask = core
        for marker in MARKERS:
            positive[marker] = positive[marker] & mask
        thickness_um *= 1.0 - 2 * EDGE_TRIM

        centroids, areas, _ = nuclear_objects(positive["dapi"], um)
        packing_raw = packing_profile(centroids, u, mask, um)
        density_raw, _ = binned_profile(u, mask, positive["dapi"].astype(float))
        gfap_raw, _ = binned_profile(u, mask, positive["gfap"].astype(float))
        cues = dapi_polarity_cues(density_raw, thickness_um, packing_raw)
        flip, confidence, rule = choose_polarity(gfap_raw)
        if flip:
            u = 1.0 - u
            # A cue says "the outer face is at high u". Flipping reverses that.
            for key in ("cue_gap", "cue_packing", "cue_mass"):
                if cues[key] is not None:
                    cues[key] = not cues[key]
        # The nuclear bands along the slab axis are no longer named as layers
        # (the maps do that); their count is kept as a fact about the DAPI.
        density, _ = binned_profile(u, mask, positive["dapi"].astype(float))
        bands = detect_bands(density, thickness_um)

        gfap_profile, _ = binned_profile(u, mask, positive["gfap"].astype(float))
        gfap_peak_u = (
            float((np.nanargmax(gfap_profile) + 0.5) / gfap_profile.size)
            if np.isfinite(gfap_profile).any()
            else np.nan
        )
        # The quantity the orientation rule actually used, recorded after the
        # flip so that a reader can check it: GFAP density at the inner face
        # against the outer one. It must come out positive.
        edge_bins = max(int(round(ILM_BAND_DEPTH * gfap_profile.size)), 1)
        inner_edge = float(np.nanmean(gfap_profile[:edge_bins]))
        outer_edge = float(np.nanmean(gfap_profile[-edge_bins:]))
        edge_total = inner_edge + outer_edge
        # The share of GFAP lying OUTSIDE the endfoot band at the inner face.
        # Fixing where that band is says nothing about how much signal lies
        # beyond it, so this endpoint survives the orientation rule where the
        # absolute centroid does not. It is the standard index of Muller
        # gliosis extending radially into the retina.
        gfap_pos = positive["gfap"] & mask
        beyond = (
            float((u[gfap_pos] > ILM_BAND_DEPTH).sum() / gfap_pos.sum())
            if gfap_pos.sum()
            else np.nan
        )
        nucleus_area_um2 = float(np.median(areas)) if areas.size else np.nan
        agree = [
            v for v in (cues["cue_gap"], cues["cue_packing"], cues["cue_mass"]) if v is not None
        ]

        record.update(
            slab_thickness_um=thickness_um,
            polarity_flipped=bool(flip),
            polarity_margin=float(confidence),
            polarity_rule=rule,
            polarity_ambiguous=bool(confidence < MIN_POLARITY_CONFIDENCE),
            gfap_peak_depth=gfap_peak_u,
            gfap_inner_edge_density=inner_edge,
            gfap_outer_edge_density=outer_edge,
            gfap_edge_contrast=(
                float((inner_edge - outer_edge) / edge_total) if edge_total > 0 else np.nan
            ),
            gfap_beyond_ilm_fraction=beyond,
            dapi_cues_agreeing=int(sum(agree)),
            dapi_cues_available=int(len(agree)),
            **cues,
            n_nuclei=int(areas.size),
            nuclear_density_per_mm2=float(areas.size / max(mask.sum() * um**2 / 1e6, 1e-9)),
            median_nucleus_area_um2=nucleus_area_um2,
            n_nuclear_bands=len(bands),
        )
        for marker in MARKERS:
            values = u[mask]
            weights = d["channels"][marker][mask].astype(np.float64)
            total = weights.sum()
            record[f"{marker}_depth_centroid"] = (
                float((values * weights).sum() / total) if total > 0 else np.nan
            )
            pos = positive[marker] & mask
            record[f"{marker}_inner_fraction"] = (
                float((u[pos] < 0.5).sum() / pos.sum()) if pos.sum() else np.nan
            )
            record[f"{marker}_positive_depth_centroid"] = (
                float(np.nanmean(u[pos])) if pos.sum() else np.nan
            )

        whole = region_metrics("WHOLE", mask, u, thickness_um, d["channels"], positive, 0.0, 1.0)
        whole.update(
            idname=idname,
            animal_id=row["animal_id"],
            eye=row["eye_code"],
            therapy=row.get("therapy_allocated"),
            panel=panel,
            stage=row.get("stage"),
            transporter=transporter.upper(),
        )
        layer_rows.append(whole)
        sections.append(record)

    return sections, layer_rows, profiles


def write_representative(
    idname: str,
    d: dict,
    labels: np.ndarray,
    source: str,
    complete: bool,
    record: dict,
    max_side: int = 1400,
) -> None:
    """Store one section's channels and layer map for the figure's micrograph.

    The figure needs a micrograph, and re-reading a two-gigabyte container at
    render time would tie the drawing stage to the pendrive. A compressed
    archive of the already-projected channels is a few megabytes and makes the
    renderer independent of the raw data.
    """
    pc.ensure(RAW)
    height, width = labels.shape
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    payload = {
        "um_per_px": d["um"] * step,
        "step": step,
        "labels": labels[::step, ::step].astype(np.uint8),
        "layer_map_source": np.array(source),
        "map_complete": np.array(bool(complete)),
        # The reviewer's depth axis, vitreal to scleral, in image (x, y);
        # the figure turns the micrograph so that the vitreous is up.
        "direction": np.array(
            record.get("direction_vitreal_to_scleral") or [np.nan, np.nan], dtype=float
        ),
    }
    for marker, image in d["channels"].items():
        payload[marker] = image[::step, ::step]
    np.savez_compressed(RAW / f"representative_{idname}.npz", **payload)


def write_overlay(idname: str, d: dict, labels: np.ndarray, geometry: dict, source: str) -> None:
    """A per-section QC picture: DAPI, its layer map, and the laminar position."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pc.ensure(OVERLAY)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    dapi = d["channels"]["dapi"].astype(float)
    base = np.clip(dapi / max(np.percentile(dapi, 99.5), 1), 0, 1)
    axes[0].imshow(base, cmap="gray")
    axes[0].set_title(f"{idname}  DAPI", fontsize=8)
    paint = np.dstack([base * 0.45] * 3)
    for code, name in LAYER_CODES.items():
        colour = np.array(matplotlib.colors.to_rgb(pc.LAYER_COLORS[name]))
        region = labels == code
        paint[region] = 0.45 * paint[region] + 0.55 * colour
    axes[1].imshow(paint)
    present = [LAYER_CODES[k] for k in LAYER_CODES if (labels == k).any()]
    axes[1].set_title(f"map by the {source}: " + (" ".join(present) or "no layer"), fontsize=8)
    axes[2].imshow(geometry["position"], cmap="turbo", vmin=0, vmax=len(LAYER_CODES))
    axes[2].set_title("laminar position (0 GCL edge, 5 ONL edge)", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OVERLAY / f"{idname}_laminar.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------


def build_registry() -> pd.DataFrame:
    """Every transverse section carrying one of the two four-marker panels.

    The therapy comes from DATA_BASE.csv, not from the imaging registry: the
    audit finds them disagreeing on one eye, and the allocation record is what
    says which agent was instilled. The registry value is kept beside it so the
    disagreement stays visible.
    """
    import metabolic_data as md

    registry = pd.read_csv(REGISTRY)
    allocation, _ = md.load_animal_registry()

    wanted = registry[
        (registry["preparation"] == "transverse_section")
        & (registry["antibody_panel"].isin(PANELS))
        & (~registry["is_negative_control"])
        & registry["lif_readable"]
    ].copy()
    wanted["registered"] = True
    wanted["panel"] = wanted["antibody_panel"]

    extra = []
    for idname, spec in UNREGISTERED.items():
        if (wanted["idname"] == idname).any():
            continue
        path = pc.imaging_path(spec["relpath"])
        if not path.exists():
            continue
        sibling = wanted[
            (wanted["folder"] == spec["session"]) & (wanted["antibody_panel"] == spec["panel"])
        ]
        if sibling.empty:
            continue
        template = sibling.iloc[0]
        row = {c: np.nan for c in wanted.columns}
        row.update(
            {
                "idname": idname,
                "animal_id": spec["animal_id"],
                "animal_uid": spec["animal_id"],
                "eye_code": spec["eye_code"],
                "preparation": "transverse_section",
                "antibody_panel": spec["panel"],
                "panel": spec["panel"],
                "folder": spec["session"],
                "source_relpath": spec["relpath"],
                "lif_readable": True,
                "is_negative_control": False,
                "registered": False,
                "magnification_class": template["magnification_class"],
                "index_dapi": template["index_dapi"],
                "index_gfap": template["index_gfap"],
                "index_atpase": template["index_atpase"],
                "index_glut1": template["index_glut1"],
                "index_glut8": template["index_glut8"],
            }
        )
        extra.append(row)
    if extra:
        wanted = pd.concat([wanted, pd.DataFrame(extra)], ignore_index=True)

    allocation = allocation.rename(columns={"ANIMAL_ID": "animal_id"})
    keep = [
        "animal_id",
        "stage",
        "stage_label",
        "SEX",
        "therapy_od",
        "therapy_oi",
        "eye_design",
        "is_contrast_pair",
        "is_symmetry_control",
    ]
    wanted = wanted.merge(allocation[keep], on="animal_id", how="left", suffixes=("", "_alloc"))
    wanted["therapy_code_allocated"] = np.where(
        wanted["eye_code"] == "OD", wanted["therapy_od"], wanted["therapy_oi"]
    )
    wanted["therapy_allocated"] = wanted["therapy_code_allocated"].map(
        {"TRE": "treated", "SF": "vehicle_saline", "NO": "untreated"}
    )
    wanted["therapy_registry"] = wanted["therapy"]
    wanted["therapy_conflict"] = wanted["therapy_registry"].notna() & (
        wanted["therapy_registry"] != wanted["therapy_allocated"]
    )
    wanted["sex"] = wanted["SEX"].map(pc.SEX).fillna(wanted["sex"])
    return wanted.sort_values(["panel", "animal_id", "eye_code"])


def quantify_group(job: tuple) -> tuple[list[dict], list[dict], list[dict]]:
    """One animal in one panel; a pool worker runs this with nothing shared."""
    rows, panel, overlays, verbose, pictures, representatives = job
    return quantify_pair(rows, panel, overlays, verbose, pictures, representatives=representatives)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--limit", type=int, default=0, help="quantify only the first N animal-panel groups"
    )
    ap.add_argument("--no-overlays", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--only", nargs="*", default=None, help="quantify only these acquisitions, by idname"
    )
    ap.add_argument(
        "--representative",
        nargs="*",
        default=None,
        help="also store these acquisitions as .npz for the figure",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="animal-panel groups quantified in parallel; each group is "
        "independent (its thresholds are its own), so the tables do "
        "not depend on this",
    )
    args = ap.parse_args()

    if args.workers < 1:
        ap.error("--workers must be positive")
    pc.ensure(OUT, OVERLAY, RAW)
    registry = build_registry()
    if len(registry) != 27 or not registry.idname.is_unique:
        raise ValueError(
            "Expected 27 distinct paper acquisitions. Check the registry and raw files."
        )
    pictures = hil_pictures()
    if args.only:
        registry = registry[registry["idname"].isin(args.only)]
    representatives = set(args.representative or [])
    verbose = not args.quiet
    print(f"transverse sections with a four-marker panel: {len(registry)}")
    print(registry.groupby(["panel", "therapy_allocated"]).size().to_string())
    if registry["therapy_conflict"].any():
        conflicts = registry.loc[
            registry["therapy_conflict"], ["idname", "therapy_registry", "therapy_allocated"]
        ]
        print("\ntherapy taken from DATA_BASE.csv where the registry disagrees:")
        print(conflicts.to_string(index=False))

    started = time.time()
    sections, layers, profiles = [], [], []
    groups = list(registry.groupby(["panel", "animal_id"]))
    if args.limit:
        groups = groups[: args.limit]
    jobs = []
    for i, ((panel, animal), rows) in enumerate(groups, start=1):
        if verbose:
            print(
                f"[{i}/{len(groups)}] {animal} {panel} "
                f"({len(rows)} eye{'s' if len(rows) > 1 else ''})",
                flush=True,
            )
        jobs.append((rows, panel, not args.no_overlays, verbose, pictures, representatives))
    if args.workers > 1:
        from multiprocessing import get_context

        with get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(quantify_group, jobs, chunksize=1)
    else:
        results = [quantify_group(job) for job in jobs]
    for s, l, p in results:
        sections.extend(s)
        layers.extend(l)
        profiles.extend(p)

    sections = pd.DataFrame(sections)
    layers = pd.DataFrame(layers)
    profiles = pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame()

    if args.only or args.limit:
        print("\nsubset run: the summary tables were NOT rewritten")
        return 0

    if set(sections["idname"]) != set(registry["idname"]):
        raise ValueError("Some registered sections were not quantified")
    written = [
        pc.save_table(registry, OUT / "Figure_2_analysed_registry.csv"),
        pc.save_table(sections, OUT / "Figure_2_laminar_sections.csv"),
        pc.save_table(layers, OUT / "Figure_2_layer_values.csv"),
        pc.save_table(profiles, OUT / "Figure_2_laminar_profiles.csv"),
    ]
    for r in sections.itertuples():
        if r.layer_map_source == "reviewer" and r.map_complete:
            written.append(RAW / f"representative_{r.idname}.npz")
    sources = sections["layer_map_source"].value_counts().to_dict() if len(sections) else {}
    pc.write_receipt(
        FIG,
        __file__,
        inputs={
            "registry": str(REGISTRY),
            "imaging": str(pc.IMAGING_MAP),
            "layer_maps": str(LAYER_HIL),
        },
        outputs=written,
        notes={
            "sections": len(sections),
            "with_depth_axis": int(sections["depth_axis"].sum()) if len(sections) else 0,
            "layer_maps": {str(k): int(v) for k, v in sources.items()},
            "seconds": round(time.time() - started, 1),
        },
    )

    print(f"\nsections quantified   {len(sections)}")
    if len(sections):
        print(f"  with a slab axis    {int(sections['depth_axis'].sum())}")
        print(
            "  layer maps          "
            + ", ".join(
                f"{v} by the {k}" if k != "none" else f"{v} without a usable map"
                for k, v in sources.items()
            )
        )
        print("\nlayers per section, from the maps:")
        print(
            sections[
                [
                    "idname",
                    "panel",
                    "eye",
                    "therapy",
                    "stage",
                    "layer_map_source",
                    "layers_present",
                    "map_retinal_thickness_um",
                    "layer_map_note",
                ]
            ].to_string(index=False)
        )
    print(f"\nelapsed {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
