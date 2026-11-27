"""Inspection of master calibration frames and the raw frames behind them.

Statistics and checks for master darks, biases, dark flats and flats, and
for every raw calibration frame against the rest of its group, to find frames
that saw light, were taken at another temperature or setting, through the
wrong filter, under- or over-exposed, or with a shadow or moved dust. Writes
``<output>/calibration_qc/report.json`` and preview PNGs; the masters and the
raw frames are only read.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
import warnings

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from PIL import Image, ImageDraw
from scipy import ndimage

from .calibration import (
    BAD_PIXEL_HIGH_RESPONSE,
    BAD_PIXEL_HOT,
    BAD_PIXEL_LOW_RESPONSE,
    DARK_DOUBLING_C,
    DARK_LEAK_MAX_TEMP_DIFF,
    DARK_LEAK_MIN_RATE,
    DARK_LEAK_MIN_STRUCTURE,
    DARK_LEAK_RATE_RATIO,
    DARK_LEAK_STRUCTURE_SIGMA,
    FLAT_HIGH_RESPONSE,
    FLAT_LOW_RESPONSE,
    HOT_PIXEL_SIGMA,
    HOT_PIXEL_SPATIAL_SIGMA,
    _exposure,
    _local_level,
    _temperature,
    bias_matches,
    observing_night,
)
from .fitsio import frame_sort_key, open_fits
from .imaging import CHANNEL_MAPS, FILTER_ALIASES, infer_filter_name, normalize_filter_name


REPORT_DIR = "calibration_qc"
REPORT_NAME = "report.json"
REPORT_VERSION = 1
CACHE_VERSION = 1
LEVELS = ("ok", "info", "warn", "bad")
KIND_ORDER = {"dark": 0, "bias": 1, "dark_flat": 2, "flat": 3, "mask": 4}
ROLES = (("darks", "dark"), ("flats", "flat"), ("dark_flats", "dark_flat"), ("biases", "bias"))

# Block sizes (px) for large-scale maps: 64 for darks (the light-leak test in
# calibration.py uses the same), 32 for flats so 100-px dust donuts show.
DARK_BLOCK = 64
FLAT_BLOCK = 32
PREVIEW_MAX = 1024
FRAME_WORKERS = 3

# Masters.
DARK_MIN_FRAMES = 10         # fewer: the master's own noise adds visibly to every light
FLAT_MIN_FRAMES = 10
BIAS_MIN_FRAMES = 10
HOT_WARN_FRACTION = 0.001
HOT_BAD_FRACTION = 0.01
GLOW_MIN_ADU = 5.0
FLAT_NOISE_WARN = 0.01       # master-flat noise (relative): SNR below 100
# Dust shadows counted are at least this much below the local illumination. Shallower
# donuts (often 0.5-1%) show in the map, but cannot be told reliably from the model's
# own residuals, and need no attention: the flat divides them out like the deep ones.
DUST_DEPTH = 0.015
DUST_MAP_MIN = 0.005         # the map's colour range is at least +-0.5%
DUST_BACKGROUND_PX = 576     # running-median scale of the illumination model
DUST_MERGE_PX = 24           # ring fragments closer than this are one donut
DUST_MIN_DIAMETER = 20       # px
DUST_LIST = 25
VIGNETTE_PEAK_OFFSET = 0.2   # fraction of the centre-to-corner distance
FLAT_GRADIENT_WARN = 0.03

# Raw frames against their group.
TEMPERATURE_TOLERANCE = 1.0  # C
DARK_LEVEL_SIGMA = 6.0
DARK_LEVEL_MIN_ADU = 3.0
FLAT_LEVEL_LOW = 0.10        # fraction of full scale
FLAT_LEVEL_VERY_LOW = 0.03
FLAT_LEVEL_HIGH = 0.80
FLAT_LEVEL_SPREAD = 0.15     # level more than 15% from the group's
FLAT_SHAPE_WARN = 0.015
FLAT_SHAPE_BAD = 0.04
SATURATION_FRACTION = 0.98
SATURATED_PIXELS_BAD = 1e-4
DARK_SATURATED_WARN = 1e-3
MAP_TEXT = {"swap_rg": "swap R ↔ G", "swap_gb": "swap G ↔ B", "swap_rb": "swap R ↔ B"}
FIRST_FRAME_NOTE = ("It is the first frame of its sequence: some capture programs (SGPro among them) record the "
                    "first frame after a filter or exposure change with the previous filter or exposure.")


# ---------------------------------------------------------------- helpers ---

def _level(*checks: dict) -> str:
    """The worst level among checks (ok < info < warn < bad)."""
    worst = "ok"
    for check in checks:
        if LEVELS.index(check["level"]) > LEVELS.index(worst):
            worst = check["level"]
    return worst


def _check(level: str, title: str, text: str = "") -> dict:
    return {"level": level, "title": title, "text": text}


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value: float | None, digits: int = 4, unit: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "–"
    text = f"{value:.{digits}g}" if abs(value) < 10 ** digits else f"{value:,.0f}"
    return f"{text} {unit}".strip()


def _pct(value: float | None, digits: int = 2) -> str:
    return "–" if value is None or not math.isfinite(value) else f"{100 * value:.{digits}g}%"


def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _sample_median(image: np.ndarray) -> float:
    sample = image[::2, ::2]
    sample = sample[np.isfinite(sample)]
    return float(np.median(sample)) if sample.size else float("nan")


def _midmean(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Mean of the middle half (interquartile mean): robust to hot pixels like a median, but not
    stuck on the coarse ADU steps of quantized raw data (a 12-bit camera stores multiples of 16)."""
    ordered = np.sort(values, axis=axis)
    count = ordered.shape[axis]
    low, high = count // 4, count - count // 4
    return np.take(ordered, np.arange(low, max(high, low + 1)), axis=axis).mean(axis=axis)


def _robust_level(image: np.ndarray) -> float:
    sample = image[::2, ::2]
    sample = sample[np.isfinite(sample)]
    return float(_midmean(sample)) if sample.size else float("nan")


def _pixel_noise(image: np.ndarray) -> float:
    """Per-pixel noise from neighbouring-pixel differences, blind to smooth structure."""
    rows = image[::4] if image.shape[0] >= 64 else image
    differences = np.diff(rows, axis=1)[:, ::2].ravel()
    differences = differences[np.isfinite(differences)]
    if differences.size < 10:
        return 0.0
    return float(1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2.0))


def _block_size(shape: tuple[int, int], preferred: int) -> int:
    """``preferred``, or smaller for small images so the map keeps at least 8 blocks a side."""
    return int(max(4, min(preferred, min(shape) // 8)))


def _block_map(image: np.ndarray, block: int) -> np.ndarray:
    """Interquartile mean of each block x block tile (the remainder rows/columns are left out)."""
    height, width = image.shape
    rows, columns = height // block, width // block
    if rows < 1 or columns < 1:
        return np.full((1, 1), np.nanmedian(image), dtype=np.float32)
    tiles = (np.asarray(image[:rows * block, :columns * block], dtype=np.float32)
             .reshape(rows, block, columns, block).swapaxes(1, 2).reshape(rows, columns, -1))
    if np.isnan(tiles).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(tiles, axis=2).astype(np.float32)
    return _midmean(tiles, axis=2).astype(np.float32)


def _downsample(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(image, dtype=np.float32)
    height, width = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.asarray(image[:height, :width], dtype=np.float32)
                          .reshape(height // factor, factor, width // factor, factor), axis=(1, 3)).astype(np.float32)


def _preview_factor(shape: tuple[int, int]) -> int:
    return max(1, math.ceil(max(shape) / PREVIEW_MAX))


def _plane_residual(values: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Values minus their least-squares plane, and the plane's level and slopes per frame width/height."""
    rows, columns = values.shape
    yy, xx = np.mgrid[0:rows, 0:columns]
    u = (xx + 0.5) / columns - 0.5
    v = (yy + 0.5) / rows - 0.5
    good = np.isfinite(values)
    if good.sum() < 3:
        return values - np.nanmedian(values), float(np.nanmedian(values)), 0.0, 0.0
    design = np.column_stack([np.ones(good.sum()), u[good], v[good]])
    coefficients, *_ = np.linalg.lstsq(design, values[good].astype(np.float64), rcond=None)
    plane = coefficients[0] + coefficients[1] * u + coefficients[2] * v
    return values - plane, float(coefficients[0]), float(coefficients[1]), float(coefficients[2])


_PLACES = {(0, 0): "bottom-left corner", (0, 1): "bottom edge", (0, 2): "bottom-right corner",
           (1, 0): "left edge", (1, 1): "centre", (1, 2): "right edge",
           (2, 0): "top-left corner", (2, 1): "top edge", (2, 2): "top-right corner"}


def _place(row: float, column: float, rows: int, columns: int) -> str:
    """Where a block lies, as the app displays images (FITS row 0 at the bottom)."""
    def third(value: float, size: int) -> int:
        fraction = (value + 0.5) / max(size, 1)
        return 0 if fraction < 1 / 3 else 2 if fraction > 2 / 3 else 1
    return _PLACES[(third(row, rows), third(column, columns))]


def _direction(dx: float, dy: float) -> str:
    """Compass-like words for an offset in display orientation (+y up)."""
    if math.hypot(dx, dy) == 0:
        return "centre"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    names = ("right", "upper right", "top", "upper left", "left", "lower left", "bottom", "lower right")
    return names[int(((angle + 22.5) % 360) // 45)]


def _lut(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    positions = np.array([stop[0] for stop in stops])
    colours = np.array([stop[1] for stop in stops], dtype=np.float64)
    x = np.linspace(0.0, 1.0, 256)
    return np.stack([np.interp(x, positions, colours[:, channel]) for channel in range(3)], axis=1).astype(np.uint8)


# One hue, dark to light, for magnitude (dark signal); two hues around a grey
# midpoint for the flat's relative response (blue below, orange above).
SEQUENTIAL = _lut([(0.0, (10, 18, 32)), (0.55, (42, 120, 214)), (1.0, (232, 241, 253))])
DIVERGING = _lut([(0.0, (31, 92, 184)), (0.5, (128, 128, 128)), (1.0, (222, 118, 38))])


def _display_rows(image: np.ndarray) -> np.ndarray:
    return np.flipud(image)  # FITS row 0 at the bottom, as the app shows images


def _grey_png(path: Path, image: np.ndarray, low: float, high: float, asinh: float = 0.0) -> None:
    scaled = np.clip((np.asarray(image, dtype=np.float64) - low) / max(high - low, 1e-12), 0.0, 1.0)
    if asinh > 0:
        scaled = np.arcsinh(asinh * scaled) / np.arcsinh(asinh)
    scaled = np.nan_to_num(scaled, nan=0.0)
    Image.fromarray(np.uint8(np.round(_display_rows(scaled) * 255))).save(path, optimize=True)


def _colour_image(values: np.ndarray, low: float, high: float, lut: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """``values`` mapped through ``lut`` and resized (bilinear) to ``size`` (width, height), display orientation."""
    scaled = np.clip((np.asarray(values, dtype=np.float64) - low) / max(high - low, 1e-12), 0.0, 1.0)
    indices = np.uint8(np.round(np.nan_to_num(scaled, nan=0.5) * 255))
    image = Image.fromarray(lut[_display_rows(indices)])
    return image.resize(size, Image.BILINEAR) if image.size != size else image


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False, default=_json_default), encoding="utf-8")
    os.replace(temporary, path)


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


def _clean(value: object) -> object:
    """JSON-safe copy: NaN/inf become None, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _header_value(header: fits.Header, key: str) -> object:
    value = header.get(key)
    return value.strip() if isinstance(value, str) else value


def _settings(header: fits.Header) -> dict[str, object]:
    return {
        "gain": _number(header.get("GAIN")),
        "offset": _number(header.get("OFFSET")),
        "binning": _number(header.get("XBINNING")),
        "readmode": _header_value(header, "READMODE"),
        "width": int(header.get("NAXIS1", 0) or header.get("ZNAXIS1", 0) or 0) or None,
        "height": int(header.get("NAXIS2", 0) or header.get("ZNAXIS2", 0) or 0) or None,
    }


# ---------------------------------------------------------------- masters ---

def _master_entries(output_dir: Path, manifest: dict) -> list[dict]:
    masters = output_dir / "masters"
    if not masters.is_dir():
        return []
    flat_keys = {}
    for key, path in (manifest.get("master_flats") or {}).items():
        try:
            flat_keys[Path(path).resolve()] = key
        except (OSError, TypeError):
            continue
    flats = sorted(masters.glob("master_flat*.fits"))
    entries = []
    for path in sorted(masters.glob("*.fits")):
        stem = path.stem
        if stem == "bad_pixel_mask":
            entries.append({"kind": "mask", "path": path, "label": "Bad-pixel mask"})
        elif stem.startswith("master_dark_flat_"):
            entries.append({"kind": "dark_flat", "path": path, "label": "Master dark flat"})
        elif stem.startswith("master_dark"):
            note = (" · original that saw light" if stem.endswith("_light_leaked")
                    else " · offset-shifted for the lights" if stem.endswith("_offset_shifted") else "")
            entries.append({"kind": "dark", "path": path, "label": "Master dark", "note": note})
        elif stem.startswith("master_bias"):
            # master_bias_<mode tag>.fits: one per camera mode when the run had several.
            tag = stem[len("master_bias"):].lstrip("_")
            entries.append({"kind": "bias", "path": path, "label": "Master bias" + (f" · {tag}" if tag else "")})
        elif stem.startswith("master_flat"):
            # master_flat.fits is a compatibility copy of the first filter's flat when there are several.
            if stem == "master_flat" and len(flats) > 1 and path.resolve() not in flat_keys:
                continue
            key = flat_keys.get(path.resolve())
            if key is None:
                suffix = stem[len("master_flat"):].lstrip("_")
                key = suffix.split("_", 1)[0].upper() if suffix else "DEFAULT"
                night = suffix.split("_", 1)[1] if "_" in suffix else None
                key = f"{key}@{night}" if night else key
            filter_name, _, night = key.partition("@")
            label = "Master flat" + ("" if filter_name == "DEFAULT" else f" · {filter_name}") + (f" · night {night}" if night else "")
            entries.append({"kind": "flat", "path": path, "label": label, "filter": filter_name})
    entries.sort(key=lambda entry: (KIND_ORDER[entry["kind"]], entry["path"].name))
    return entries


def _read_master(path: Path) -> tuple[np.ndarray, fits.Header]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=False) as hdul:
            return np.asarray(hdul[0].data, dtype=np.float32), hdul[0].header.copy()


def _hot_pixels(dark: np.ndarray, dark_noise: float | None) -> tuple[int, float, str]:
    """Hot pixels as the bad-pixel mask counts them: count, threshold (ADU) and its reference."""
    excess = dark - _local_level(dark)
    if dark_noise:
        threshold, reference = HOT_PIXEL_SIGMA * dark_noise, f"{HOT_PIXEL_SIGMA:g} × single-frame noise"
    else:
        threshold = HOT_PIXEL_SPATIAL_SIGMA * _robust_sigma(excess[::4, ::4])
        reference = f"{HOT_PIXEL_SPATIAL_SIGMA:g} × the master's pixel spread"
    threshold = max(threshold, 1e-3)
    with np.errstate(invalid="ignore"):
        return int(np.count_nonzero(excess > threshold)), float(threshold), reference


def _line_pattern(image: np.ndarray, block: int) -> tuple[float, float]:
    """Row and column pattern amplitude (ADU): spread of row/column medians after removing smooth structure."""
    sample = image[:, ::2] if image.shape[1] > 2000 else image
    smooth_rows = ndimage.median_filter(np.median(sample, axis=1), size=max(3, block | 1), mode="nearest")
    rows = np.median(sample, axis=1) - smooth_rows
    sample = image[::2] if image.shape[0] > 2000 else image
    columns = np.median(sample, axis=0)
    columns = columns - ndimage.median_filter(columns, size=max(3, block | 1), mode="nearest")
    return _robust_sigma(rows), _robust_sigma(columns)


def _structure(blocks: np.ndarray, pixel_noise: float, block: int) -> dict[str, object]:
    """Interior range, edge glow and noise of a block-median map (ADU)."""
    noise = 1.2533 * pixel_noise / block
    rows, columns = blocks.shape
    if rows >= 4 and columns >= 4:
        interior = blocks[1:-1, 1:-1]
        ring = np.ones_like(blocks, dtype=bool)
        ring[1:-1, 1:-1] = False
    else:
        interior, ring = blocks, np.zeros_like(blocks, dtype=bool)
    low, high = np.percentile(interior, [2, 98])
    centre = float(np.median(interior))
    glow, where = 0.0, ""
    if ring.any():
        excess = np.where(ring, blocks - centre, -np.inf)
        row, column = np.unravel_index(int(np.argmax(excess)), excess.shape)
        glow, where = float(excess[row, column]), _place(row, column, rows, columns)
    return {"range": float(high - low), "noise": float(noise), "glow": glow, "glow_place": where, "centre": centre}


def _inspect_dark(entry: dict, data: np.ndarray, header: fits.Header, bias: tuple | None, qc_dir: Path) -> dict:
    kind = entry["kind"]
    name = "dark flat" if kind == "dark_flat" else "dark"
    exposure, temperature = _exposure(header), _temperature(header)
    frames = int(header.get("NCOMBINE", 0) or 0)
    dark_noise = _number(header.get("DARKNOIS"))
    if exposure is not None:
        entry["label"] += f" · {exposure:g} s"
    entry["label"] += entry.pop("note", "")
    bias_data = None
    if bias is not None and bias[0].shape == data.shape and bias_matches(header, bias[1]):
        bias_data = bias[0]
    signal = data - bias_data if bias_data is not None else data - _sample_median(data)
    level = _sample_median(data)
    thermal = _sample_median(signal) if bias_data is not None else None
    rate = thermal / exposure if thermal is not None and exposure else None
    spread = _pixel_noise(signal)
    block = _block_size(data.shape, DARK_BLOCK)
    blocks = _block_map(signal, block)
    structure = _structure(blocks, spread, block)
    hot, hot_threshold, hot_reference = _hot_pixels(data, dark_noise)
    hot_fraction = hot / data.size
    row_pattern, column_pattern = _line_pattern(signal, block)
    added_noise = dark_noise / math.sqrt(frames) if dark_noise and frames else None

    checks = []
    if frames and frames < DARK_MIN_FRAMES:
        checks.append(_check("warn", f"Only {frames} {name}s",
                             f"The master's own noise ({_fmt(added_noise, 3, 'ADU')}) is added to every frame it calibrates; "
                             f"{max(20, DARK_MIN_FRAMES)}+ frames keep it well below the single-frame noise."))
    elif frames:
        checks.append(_check("ok", f"{frames} frames combined",
                             f"Adds about {_fmt(added_noise, 3, 'ADU')} of noise to each frame it calibrates."
                             if added_noise else ""))
    if header.get("DARKLEAK") is not None:
        checks.append(_check("warn", "Built from darks that saw light",
                             f"Their signal grew at {_fmt(_number(header['DARKLEAK']), 3, 'ADU/s')} above bias; the run took the "
                             f"smooth light out ({header.get('DARKSRC', '')}). Retake these darks capped, covered and in the dark."))
    if entry["path"].stem.endswith("_light_leaked"):
        checks.append(_check("info", "Kept for reference",
                             "This is the leaked original; lights were calibrated with the cleaned master of the same name."))
    limit = max(DARK_LEAK_MIN_STRUCTURE, DARK_LEAK_STRUCTURE_SIGMA * structure["noise"])
    if structure["range"] >= limit:
        checks.append(_check("bad" if structure["range"] >= 4 * limit else "warn", "Uneven signal across the sensor",
                             f"The interior varies by {_fmt(structure['range'], 3, 'ADU')} (2–98% of {block}-px blocks; "
                             f"noise {_fmt(structure['noise'], 2, 'ADU')}). Thermal signal is nearly uniform, so lumpy structure "
                             "means light reached the sensor (cap, filter-wheel or focuser gap, a lit room)"
                             + ("" if bias_data is not None else " or a bias pattern (no master bias to separate it)")
                             + ". Check the map and the per-frame table to see which frames carry it."))
    else:
        checks.append(_check("ok", "Even signal", f"Interior range {_fmt(structure['range'], 3, 'ADU')}, "
                                                  f"below the {_fmt(limit, 3, 'ADU')} light-leak threshold."))
    glow_limit = max(GLOW_MIN_ADU, DARK_LEAK_STRUCTURE_SIGMA * structure["noise"])
    if structure["glow"] >= glow_limit:
        checks.append(_check("info", f"Amp glow at the {structure['glow_place']}",
                             f"+{_fmt(structure['glow'], 3, 'ADU')} above the interior. Dark subtraction removes it when the darks "
                             "match the lights' exposure, gain and temperature; scaled darks can leave some behind."))
    hot_level = "bad" if hot_fraction >= HOT_BAD_FRACTION else "warn" if hot_fraction >= HOT_WARN_FRACTION else "ok"
    checks.append(_check(hot_level, f"{hot:,} hot pixels ({_pct(hot_fraction, 2)})",
                         f"Above {_fmt(hot_threshold, 3, 'ADU')} over the local level ({hot_reference}), as the bad-pixel mask counts them."
                         + (" Many hot pixels point to a warm sensor (check the cooler set point) or a long exposure."
                            if hot_level != "ok" else "")))
    if temperature is None:
        checks.append(_check("info", "No sensor temperature", "CCD-TEMP is missing, so temperature matching with the lights cannot be checked."))
    if rate is not None:
        checks.append(_check("info", "Dark current",
                             f"{_fmt(rate, 3, 'ADU/s')} above bias"
                             + (f" at {temperature:+.1f} °C" if temperature is not None else "")
                             + f"; it roughly doubles every {DARK_DOUBLING_C:g} °C."))

    stats = [
        ["Exposure", _fmt(exposure, 4, "s")],
        ["Frames", str(frames or "–")],
        ["Sensor temperature", f"{temperature:+.1f} °C" if temperature is not None else "–"],
        ["Gain / offset", f"{_fmt(_number(header.get('GAIN')))} / {_fmt(_number(header.get('OFFSET')))}"],
        ["Median level", _fmt(level, 5, "ADU")],
        ["Above bias", _fmt(thermal, 4, "ADU") if thermal is not None else "no matching master bias"],
        ["Dark current", _fmt(rate, 3, "ADU/s")],
        ["Single-frame noise", _fmt(dark_noise, 4, "ADU")],
        ["Noise the master adds", _fmt(added_noise, 3, "ADU")],
        ["Pixel spread", _fmt(spread, 4, "ADU")],
        ["Hot pixels", f"{hot:,} ({_pct(hot_fraction, 2)})"],
        ["Interior range", _fmt(structure["range"], 3, "ADU")],
        ["Edge glow", f"{_fmt(structure['glow'], 3, 'ADU')} ({structure['glow_place']})" if structure["glow_place"] else "–"],
        ["Row / column pattern", f"{_fmt(row_pattern, 2)} / {_fmt(column_pattern, 2)} ADU"],
    ]
    images = _dark_images(entry, data, blocks, qc_dir)
    low, high = np.percentile(blocks, [2, 98])
    reference = "bias" if bias_data is not None else "its median"
    return {
        "stats": stats,
        "checks": checks,
        "images": images,
        "map_caption": f"Signal above {reference} in {block}-px blocks: {_fmt(float(low), 3)} (dark) to {_fmt(float(high), 3)} ADU (light).",
        "values": {"exposure": exposure, "temperature": temperature, "frames": frames, "level": level,
                   "thermal": thermal, "rate": rate, "dark_noise": dark_noise, "pixel_spread": spread, "hot_pixels": hot,
                   "hot_fraction": hot_fraction, "structure": structure["range"], "structure_noise": structure["noise"],
                   "glow": structure["glow"], "glow_place": structure["glow_place"], "row_pattern": row_pattern,
                   "column_pattern": column_pattern},
    }


def _dark_images(entry: dict, data: np.ndarray, blocks: np.ndarray, qc_dir: Path) -> dict[str, str]:
    stem = entry["path"].stem
    factor = _preview_factor(data.shape)
    small = _downsample(data, factor)
    finite = small[np.isfinite(small)]
    low, high = np.percentile(finite, [0.5, 99.8]) if finite.size else (0.0, 1.0)
    preview, map_path = qc_dir / f"{stem}.png", qc_dir / f"{stem}_map.png"
    _grey_png(preview, small, float(low), float(high), asinh=10.0)
    low, high = np.percentile(blocks, [2, 98])
    _colour_image(blocks, float(low), float(high), SEQUENTIAL, (small.shape[1], small.shape[0])).save(map_path, optimize=True)
    return {"preview": str(preview.resolve()), "map": str(map_path.resolve())}


def _inspect_bias(entry: dict, data: np.ndarray, header: fits.Header, qc_dir: Path) -> dict:
    frames = int(header.get("NCOMBINE", 0) or 0)
    level = _sample_median(data)
    spread = _pixel_noise(data)
    block = _block_size(data.shape, DARK_BLOCK)
    blocks = _block_map(data - level, block)
    structure = _structure(blocks, spread, block)
    row_pattern, column_pattern = _line_pattern(data, block)
    checks = []
    if frames and frames < BIAS_MIN_FRAMES:
        checks.append(_check("warn", f"Only {frames} biases", "Bias frames take no time; 30+ make a master whose noise is negligible."))
    elif frames:
        checks.append(_check("ok", f"{frames} frames combined"))
    limit = max(DARK_LEAK_MIN_STRUCTURE, DARK_LEAK_STRUCTURE_SIGMA * structure["noise"])
    if structure["range"] >= limit:
        checks.append(_check("warn", "Uneven bias",
                             f"The interior varies by {_fmt(structure['range'], 3, 'ADU')}. A bias is normally flat apart from "
                             "fixed row/column patterns; large-scale structure suggests light or a too-long 'bias' exposure."))
    else:
        checks.append(_check("ok", "Even bias", f"Interior range {_fmt(structure['range'], 3, 'ADU')}."))
    stats = [
        ["Frames", str(frames or "–")],
        ["Gain / offset", f"{_fmt(_number(header.get('GAIN')))} / {_fmt(_number(header.get('OFFSET')))}"],
        ["Median level", _fmt(level, 5, "ADU")],
        ["Pixel spread", _fmt(spread, 4, "ADU")],
        ["Interior range", _fmt(structure["range"], 3, "ADU")],
        ["Row / column pattern", f"{_fmt(row_pattern, 2)} / {_fmt(column_pattern, 2)} ADU"],
    ]
    images = _dark_images(entry, data, blocks, qc_dir)
    low, high = np.percentile(blocks, [2, 98])
    return {"stats": stats, "checks": checks, "images": images,
            "map_caption": f"Level about the median in {block}-px blocks: {_fmt(float(low), 3)} to {_fmt(float(high), 3)} ADU.",
            "values": {"frames": frames, "level": level, "pixel_spread": spread, "structure": structure["range"]}}


def _illumination(flat: np.ndarray) -> dict[str, object]:
    """Vignetting, the illumination peak and the gradient, from the flat's block-median map."""
    block = _block_size(flat.shape, 64)
    blocks = ndimage.gaussian_filter(_block_map(flat, block), 1.0, mode="nearest")
    rows, columns = blocks.shape
    height, width = rows * block, columns * block
    centre = float(np.median(blocks[max(0, rows // 2 - 1):rows // 2 + 2, max(0, columns // 2 - 1):columns // 2 + 2]))
    k = max(1, min(rows, columns) // 8)
    corners = {"bottom-left": blocks[:k, :k], "bottom-right": blocks[:k, -k:],
               "top-left": blocks[-k:, :k], "top-right": blocks[-k:, -k:]}
    corners = {name: float(np.median(values)) / centre for name, values in corners.items()}
    weakest = min(corners, key=corners.get)
    yy, xx = np.mgrid[0:rows, 0:columns]
    u = ((xx + 0.5) * block - width / 2) / (width / 2)
    v = ((yy + 0.5) * block - height / 2) / (height / 2)
    design = np.column_stack([np.ones(blocks.size), u.ravel(), v.ravel(), (u * u).ravel(), (v * v).ravel(), (u * v).ravel()])
    a, b, c, d, e, g = np.linalg.lstsq(design, blocks.ravel().astype(np.float64), rcond=None)[0]
    peak = None
    hessian = np.array([[2 * d, g], [g, 2 * e]])
    if d < 0 and e < 0 and np.linalg.det(hessian) > 0:
        pu, pv = np.linalg.solve(hessian, [-b, -c])
        if abs(pu) <= 1.5 and abs(pv) <= 1.5:
            dx, dy = pu * width / 2, pv * height / 2
            peak = {"x": float(width / 2 + dx), "y": float(height / 2 + dy),
                    "offset": float(math.hypot(dx, dy) / math.hypot(width / 2, height / 2)), "towards": _direction(dx, dy)}
    _, level, slope_x, slope_y = _plane_residual(blocks)
    return {"centre": centre, "corners": corners, "weakest_corner": weakest, "falloff": 1.0 - corners[weakest],
            "peak": peak, "gradient_x": slope_x / level, "gradient_y": slope_y / level,
            "min": float(blocks.min() / centre), "max": float(blocks.max() / centre)}


def _poly_terms(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    """2D polynomial terms u^i v^j (i + j <= order), stacked on the last axis."""
    return np.stack([u ** i * v ** j for i in range(order + 1) for j in range(order + 1 - i)], axis=-1)


def _dust(flat: np.ndarray, factor: int) -> tuple[np.ndarray, list[dict]]:
    """The flat relative to its smooth illumination (smoothed, preview grid), and the dust shadows in it.

    The illumination is a running median of block levels about DUST_BACKGROUND_PX across, so donuts up
    to about that size stand out. Ring fragments are merged into one shadow; thin bands along the frame
    edge (sensor edge fall-off) are not counted.
    """
    small = _downsample(flat, factor)
    block = _block_size(flat.shape, 64)
    coarse = _block_map(flat, block)
    blocks_y, blocks_x = coarse.shape
    # Vignetting first, as a smooth polynomial (robust to dust dips), so the running median
    # below works on a nearly flat residual: smoothing a curved dome would lower its centre.
    order = 4 if min(coarse.shape) >= 6 else 2
    by, bx = np.mgrid[0:blocks_y, 0:blocks_x]
    terms = _poly_terms((bx + 0.5) / blocks_x * 2 - 1, (by + 0.5) / blocks_y * 2 - 1, order)
    good = np.isfinite(coarse) & (coarse > 0)
    coefficients = None
    for _ in range(4):
        coefficients = np.linalg.lstsq(terms[good], coarse[good].astype(np.float64), rcond=None)[0]
        relative = coarse / (terms @ coefficients) - 1.0
        spread = max(_robust_sigma(relative[good]), 0.002)
        good = np.isfinite(relative) & (np.abs(relative - np.median(relative[good])) < 3 * spread)
    residual = coarse / (terms @ coefficients)
    size = max(3, int(round(DUST_BACKGROUND_PX / block)) | 1)
    size = min(size, max(3, (min(coarse.shape) // 2) | 1))
    residual = ndimage.median_filter(residual, size=size, mode="nearest")
    residual = ndimage.gaussian_filter(residual, 1.0, mode="nearest")  # no block steps in the map
    rows, columns = small.shape
    # Preview-pixel centres in block units: (i + 0.5) * factor / block - 0.5.
    ry = ((np.arange(rows) + 0.5) * factor / block - 0.5)
    rx = ((np.arange(columns) + 0.5) * factor / block - 0.5)
    grid_y, grid_x = np.meshgrid(ry, rx, indexing="ij")
    vignetting = _poly_terms((grid_x + 0.5) / blocks_x * 2 - 1, (grid_y + 0.5) / blocks_y * 2 - 1, order) @ coefficients
    smooth = vignetting * ndimage.map_coordinates(residual, [grid_y, grid_x], order=3, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = small / smooth
    ratio = np.where(np.isfinite(ratio), ratio, 1.0).astype(np.float32)
    smoothed = ndimage.gaussian_filter(ratio, max(1.0, 8.0 / factor), mode="nearest")
    reach = max(1, int(round(DUST_MERGE_PX / factor)))
    disk = np.hypot(*np.mgrid[-reach:reach + 1, -reach:reach + 1]) <= reach
    dips = ndimage.binary_fill_holes(ndimage.binary_closing(smoothed < 1.0 - DUST_DEPTH, structure=disk))
    labels, _ = ndimage.label(dips)
    shadows = []
    min_area = math.pi * (DUST_MIN_DIAMETER / 2 / factor) ** 2
    margin = max(2, block // factor)  # the illumination model is unreliable within a block of the edge
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        inside = labels[region] == index
        area = int(inside.sum())
        height, width = region[0].stop - region[0].start, region[1].stop - region[1].start
        ys, xs = np.nonzero(inside)
        cy, cx = ys.mean() + region[0].start, xs.mean() + region[1].start
        near_edge = (region[0].start < margin or region[1].start < margin
                     or region[0].stop > rows - margin or region[1].stop > columns - margin)
        if area < min_area or near_edge:
            continue
        values = smoothed[region][inside]
        shadows.append({"x": float((cx + 0.5) * factor), "y": float((cy + 0.5) * factor),
                        "diameter": int(max(height, width) * factor), "depth": float(1.0 - values.min())})
    shadows.sort(key=lambda item: item["depth"], reverse=True)
    return smoothed, shadows


def _inspect_flat(entry: dict, data: np.ndarray, header: fits.Header, qc_dir: Path) -> dict:
    if header.get("NEONSKIP"):
        return {"stats": [["Flat correction", "skipped (no flats selected)"]],
                "checks": [_check("info", "No flat correction", "No flats were selected for this run.")],
                "images": {}, "map_caption": "", "values": {"skipped": True}}
    frames = int(header.get("NCOMBINE", 0) or 0)
    correction = str(header.get("FLATDCOR", "") or "").upper()
    source = str(header.get("FLATDSRC", "") or "")
    spread = _pixel_noise(data) / max(_sample_median(data), 1e-6)
    response = data / _local_level(data)
    with np.errstate(invalid="ignore"):
        low = int(np.count_nonzero(~np.isfinite(response) | (response < FLAT_LOW_RESPONSE)))
        high = int(np.count_nonzero(response > FLAT_HIGH_RESPONSE))
    light = _illumination(data)
    factor = _preview_factor(data.shape)
    ratio, shadows = _dust(data, factor)
    checks = []
    flat_map = str(header.get("FLATMAP", "labelled") or "labelled")
    recorded = str(header.get("FLATFREC", "") or "")
    if flat_map != "labelled" and recorded and recorded != entry.get("filter"):
        entry["label"] += f" (from flats recorded {recorded})"
        checks.append(_check("info", f"Built from flats recorded as {recorded}",
                             f"Flat filter labels were set to {MAP_TEXT.get(flat_map, flat_map)}: these flats calibrate "
                             f"the {entry.get('filter')} lights."))
    if frames and frames < FLAT_MIN_FRAMES:
        checks.append(_check("warn", f"Only {frames} flats", "20–50 flats keep the master's noise out of the lights."))
    elif frames:
        checks.append(_check("ok", f"{frames} frames combined"))
    if correction == "NONE":
        checks.append(_check("warn", "Flat not dark- or bias-subtracted",
                             "The camera's pedestal is still in the flat, so it divides out vignetting and dust too weakly "
                             "(bright or dark corners, faint dust rings). Add dark flats, or biases with the flats' gain and offset."))
    elif correction == "PARTIAL":
        checks.append(_check("warn", "Only some flats were dark-subtracted",
                             "Some flats had no matching dark flat, dark or bias; add dark flats for every flat exposure."))
    elif correction:
        checks.append(_check("ok", "Pedestal removed", {"DARKFLAT": "with dark flats", "LIGHTDARK": "with the matching light darks",
                                                         "BIAS": "with the master bias"}.get(source.split("+")[0], source)))
    if shadows:
        deepest = shadows[0]
        checks.append(_check("info", f"{len(shadows)} dust shadow{'s' if len(shadows) != 1 else ''}",
                             f"Deepest {_pct(deepest['depth'], 2)} at x {deepest['x']:.0f}, y {deepest['y']:.0f} "
                             f"(about {deepest['diameter']} px across). The flat divides these out as long as the camera was "
                             "not rotated, refocused or removed between the flats and the lights."))
    else:
        checks.append(_check("ok", f"No dust shadows deeper than {_pct(DUST_DEPTH, 2)}",
                             "Shallower ones show in the map; the flat divides them out too."))
    peak = light["peak"]
    if peak and peak["offset"] > VIGNETTE_PEAK_OFFSET and light["falloff"] >= 0.03:
        checks.append(_check("warn", "Illumination peak off-centre",
                             f"It sits {_pct(peak['offset'], 2)} of the way to the corner, towards the {peak['towards']}. "
                             "Common causes: an uneven or tilted flat panel, twilight sky gradient, or a reflection or light leak. "
                             "Lights taken through the same optics are still corrected, but an uneven panel leaves a gradient."))
    elif not peak and max(abs(light["gradient_x"]), abs(light["gradient_y"])) > FLAT_GRADIENT_WARN:
        checks.append(_check("warn", "Gradient without a central peak",
                             f"Left→right {_pct(light['gradient_x'], 2)}, bottom→top {_pct(light['gradient_y'], 2)}. "
                             "An uneven panel or sky puts this gradient into every light (background extraction removes most of it)."))
    checks.append(_check("info", "Vignetting",
                         f"Corners at {_pct(min(light['corners'].values()), 3)}–{_pct(max(light['corners'].values()), 3)} of the centre "
                         f"(weakest {light['weakest_corner']})."))
    checks.append(_check("info", "Pixel spread",
                         f"{_pct(spread, 2)} pixel to pixel: the sensor's response pattern plus noise. The per-frame table "
                         "estimates the noise alone."))
    total_bad = low + high
    if total_bad / data.size > 0.001:
        checks.append(_check("warn", f"{total_bad:,} pixels with extreme response",
                             f"{low:,} below {FLAT_LOW_RESPONSE:g} and {high:,} above {FLAT_HIGH_RESPONSE:g} of their surroundings."))
    stats = [
        ["Frames", str(frames or "–")],
        ["Pedestal removed", {"MATCHED": "yes", "PARTIAL": "some flats", "NONE": "no"}.get(correction, correction or "–")
         + (f" ({source})" if source and source != "NONE" else "")],
        ["Night(s)", str(header.get("FLATNITE", "–"))],
        ["Recorded filter", recorded or "–"],
        ["Response range", f"{light['min']:.3f} – {light['max']:.3f} (centre 1)"],
        ["Corner response", ", ".join(f"{name.replace('-', ' ')} {value:.3f}" for name, value in light["corners"].items())],
        ["Illumination peak", f"{_pct(peak['offset'], 2)} from centre, towards the {peak['towards']}" if peak else "no central peak"],
        ["Gradient", f"left→right {_pct(light['gradient_x'], 2)}, bottom→top {_pct(light['gradient_y'], 2)}"],
        ["Pixel spread", _pct(spread, 2)],
        [f"Dust shadows over {_pct(DUST_DEPTH, 2)} deep", f"{len(shadows)}" + (f", deepest {_pct(shadows[0]['depth'], 2)}" if shadows else "")],
        ["Low / high response pixels", f"{low:,} / {high:,}"],
        ["Pixels reset to 1", f"{int(header.get('FLATNBAD', 0) or 0):,}"],
    ]
    images, bound = _flat_images(entry, data, ratio, shadows, factor, qc_dir)
    return {
        "stats": stats, "checks": checks, "images": images,
        "map_caption": f"Response against the smooth illumination: blue {_pct(-bound, 2)} (dust shadows, circled), "
                       f"grey 0, orange +{_pct(bound, 2)}.",
        "dust": shadows[:DUST_LIST],
        "values": {"frames": frames, "correction": correction, "pixel_spread": spread, "low_response": low,
                   "high_response": high, "dust_count": len(shadows), "falloff": light["falloff"],
                   "peak_offset": peak["offset"] if peak else None, "gradient_x": light["gradient_x"],
                   "gradient_y": light["gradient_y"]},
    }


def _flat_images(entry: dict, data: np.ndarray, ratio: np.ndarray, shadows: list[dict], factor: int,
                 qc_dir: Path) -> tuple[dict[str, str], float]:
    stem = entry["path"].stem
    small = _downsample(data, factor)
    finite = small[np.isfinite(small)]
    low, high = np.percentile(finite, [1.0, 99.5]) if finite.size else (0.0, 1.0)
    preview, map_path = qc_dir / f"{stem}.png", qc_dir / f"{stem}_map.png"
    _grey_png(preview, small, float(low), float(high))
    deviation = np.abs(ratio - 1.0)
    bound = float(np.clip(np.percentile(deviation, 99.5), DUST_MAP_MIN, 0.05))
    image = _colour_image(ratio - 1.0, -bound, bound, DIVERGING, (ratio.shape[1], ratio.shape[0]))
    draw = ImageDraw.Draw(image)
    height = ratio.shape[0]
    for shadow in shadows[:DUST_LIST]:
        x, y = shadow["x"] / factor, height - shadow["y"] / factor
        radius = max(4.0, shadow["diameter"] / factor / 2 + 3)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(255, 255, 255), width=2)
    image.save(map_path, optimize=True)
    return {"preview": str(preview.resolve()), "map": str(map_path.resolve())}, bound


def _inspect_mask(entry: dict, data: np.ndarray, header: fits.Header) -> dict:
    mask = np.asarray(data, dtype=np.uint8)
    counts = {name: int(np.count_nonzero(mask & bit)) for name, bit in
              (("hot", BAD_PIXEL_HOT), ("low", BAD_PIXEL_LOW_RESPONSE), ("high", BAD_PIXEL_HIGH_RESPONSE))}
    total = int(np.count_nonzero(mask))
    fraction = total / max(mask.size, 1)
    level = "bad" if fraction >= HOT_BAD_FRACTION else "warn" if fraction >= HOT_WARN_FRACTION else "ok"
    return {
        "stats": [["Masked pixels", f"{total:,} ({_pct(fraction, 2)})"], ["Hot (dark)", f"{counts['hot']:,}"],
                  ["Low response (flat)", f"{counts['low']:,}"], ["High response (flat)", f"{counts['high']:,}"],
                  ["Hot threshold", _fmt(_number(header.get("BPMHADU")), 4, "ADU")]],
        "checks": [_check(level, f"{_pct(fraction, 2)} of pixels masked",
                          "Cosmetic correction replaces these with a neighbour median; photometry flags apertures that touch them.")],
        "images": {}, "map_caption": "", "values": {"total": total, **counts},
    }


def inspect_masters(output_dir: Path, manifest: dict, qc_dir: Path, log=print, progress=lambda _: None) -> list[dict]:
    entries = _master_entries(output_dir, manifest)
    # One master bias per camera mode (master_bias.fits, master_bias_<tag>.fits); each dark uses its own mode's.
    biases = []
    for bias_path in sorted((output_dir / "masters").glob("master_bias*.fits")):
        try:
            biases.append(_read_master(bias_path))
        except (OSError, ValueError, TypeError):
            continue
    results = []
    for index, entry in enumerate(entries):
        path = entry["path"]
        log(f"Inspecting {path.name}")
        try:
            data, header = _read_master(path)
            if data.ndim != 2:
                raise ValueError("not a 2D image")
            if entry["kind"] in ("dark", "dark_flat"):
                if header.get("NEONSKIP"):
                    result = {"stats": [], "checks": [_check("info", "No dark correction", "No darks were selected for this run.")],
                              "images": {}, "map_caption": "", "values": {"skipped": True}}
                else:
                    bias = next((item for item in biases if item[0].shape == data.shape
                                 and bias_matches(header, item[1])), None)
                    result = _inspect_dark(entry, data, header, bias, qc_dir)
            elif entry["kind"] == "bias":
                result = _inspect_bias(entry, data, header, qc_dir)
            elif entry["kind"] == "flat":
                result = _inspect_flat(entry, data, header, qc_dir)
            else:
                result = _inspect_mask(entry, data, header)
        except Exception as exc:  # one unreadable master must not hide the others
            result = {"stats": [], "checks": [_check("bad", "Could not inspect", str(exc))], "images": {},
                      "map_caption": "", "values": {}}
        entry.pop("note", None)
        results.append(_clean({"id": path.stem, "kind": entry["kind"], "label": entry["label"], "name": path.name,
                               "path": str(path.resolve()), "level": _level(*result["checks"]), **result}))
        progress((index + 1) / max(len(entries), 1))
    return results


# ----------------------------------------------------------- raw frames ---

def _file_identity(path: str) -> tuple[str, int, int]:
    location = Path(str(path).split("::", 1)[0])
    stat = location.stat()
    return str(path), int(stat.st_size), int(stat.st_mtime_ns)


def _cache_path(cache_dir: Path, path: str, kind: str) -> Path:
    digest = hashlib.sha1(f"{path}|{kind}".encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{digest}.npz"


def _full_scale(header: fits.Header) -> float | None:
    """Largest value the stored integers can hold (e.g. 65535 for unsigned 16-bit), or a declared saturation level."""
    for key in ("SATURATE", "DATAMAX"):
        value = _number(header.get(key))
        if value and value > 0:
            return value
    bitpix = int(header.get("ZBITPIX", header.get("BITPIX", 0)) or 0)
    raw = {8: 255, 16: 32767, 32: 2 ** 31 - 1}.get(bitpix)
    if raw is None:
        return None
    return raw * float(header.get("BSCALE", 1.0) or 1.0) + float(header.get("BZERO", 0.0) or 0.0)


def _read_raw(path: str) -> tuple[np.ndarray, fits.Header, float | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with open_fits(path) as hdul:
            primary = hdul[0].header
            for hdu in hdul:
                if int(hdu.header.get("NAXIS", 0)) != 2 and int(hdu.header.get("ZNAXIS", 0)) != 2:
                    continue
                header = hdu.header.copy()  # before the data is scaled: BITPIX/BZERO as stored
                full_scale = _full_scale(header)
                data = hdu.data
                if data is None or np.asarray(data).ndim != 2:
                    continue
                if hdu is not hdul[0]:
                    for key, value in primary.items():
                        if key not in header and key not in ("SIMPLE", "EXTEND", "NAXIS", "BITPIX", "COMMENT", "HISTORY", ""):
                            header[key] = value
                return np.asarray(data, dtype=np.float32), header, full_scale
    raise ValueError(f"No 2D image HDU found in {path}")


def _folder_filter(path: str) -> str | None:
    for part in reversed(Path(str(path).replace("::", "/")).parts[:-1]):
        normalized = normalize_filter_name(part)
        if normalized in FILTER_ALIASES.values():
            return normalized
    return None


def measure_frame(path: str, kind: str, cache_dir: Path | None = None) -> tuple[dict, np.ndarray]:
    """Statistics of one raw calibration frame and its block-median map (cached by path, size and time)."""
    identity = _file_identity(path)
    cache = _cache_path(cache_dir, path, kind) if cache_dir is not None else None
    if cache is not None and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as stored:
                stats = json.loads(str(stored["stats"]))
                if stats.get("_identity") == list(identity) and stats.get("_version") == CACHE_VERSION:
                    return stats, np.asarray(stored["blocks"], dtype=np.float32)
        except (OSError, ValueError, KeyError):
            pass
    data, header, full_scale = _read_raw(path)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError("no finite pixels")
    level = _robust_level(data)
    block = _block_size(data.shape, FLAT_BLOCK if kind == "flat" else DARK_BLOCK)
    blocks = _block_map(data, block)
    saturated = (float(np.count_nonzero(finite >= SATURATION_FRACTION * full_scale)) / finite.size
                 if full_scale else None)
    filter_name = infer_filter_name(Path(str(path).replace("::", "/")), header)
    stats = {
        "_identity": list(identity), "_version": CACHE_VERSION,
        "name": Path(str(path).replace("::", "/")).name, "path": str(path),
        "date": str(header.get("DATE-OBS", "") or "") or None,
        "night": observing_night(header),
        "exposure": _exposure(header), "temperature": _temperature(header),
        **_settings(header),
        "filter": filter_name if filter_name != "UNKNOWN" else None,
        "folder_filter": _folder_filter(path),
        "level": level, "mean": float(finite.mean()), "noise": _pixel_noise(data),
        "min": float(finite.min()), "max": float(finite.max()),
        "full_scale": full_scale, "level_fraction": level / full_scale if full_scale else None,
        "saturated": saturated, "block": block,
    }
    stats = _clean(stats)
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_name(f".{cache.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(temporary, stats=np.array(json.dumps(stats)), blocks=blocks)
            os.replace(temporary, cache)
        except OSError:
            pass
    return stats, blocks


def _time_key(stats: dict) -> tuple:
    return (stats.get("date") or "~", frame_sort_key(Path(stats["name"])))


def _group_key(kind: str, stats: dict) -> tuple:
    if kind == "flat":
        return (stats.get("filter") or "UNKNOWN",)
    if kind == "bias":
        return (stats.get("gain"), stats.get("offset"))
    exposure = stats.get("exposure")
    return (round(exposure, 3) if exposure is not None else None,)


def _group_label(kind: str, key: tuple, night: str | None = None) -> str:
    if kind == "flat":
        return f"Flats · {key[0]}" + (f" · night {night}" if night else "")
    if kind == "bias":
        parts = [f"gain {key[0]:g}" if key[0] is not None else "", f"offset {key[1]:g}" if key[1] is not None else ""]
        return "Biases" + "".join(f" · {part}" for part in parts if part)
    name = "Dark flats" if kind == "dark_flat" else "Darks"
    return f"{name} · {key[0]:g} s" if key[0] is not None else f"{name} · exposure unknown"


def _mode(values: list) -> object:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return Counter(present).most_common(1)[0][0]


def _flag(frame: dict, level: str, text: str) -> None:
    frame["flags"].append({"level": level, "text": text})


def _settings_flags(frames: list[dict]) -> None:
    for key, label in (("gain", "Gain"), ("offset", "Offset"), ("binning", "Binning"), ("readmode", "Read mode"),
                       ("width", "Width"), ("height", "Height")):
        expected = _mode([frame[key] for frame in frames])
        if expected is None:
            continue
        for frame in frames:
            if frame[key] is not None and frame[key] != expected:
                _flag(frame, "bad", f"{label} {frame[key]} where the rest of the group has {expected}.")


def _dark_group(kind: str, frames: list[dict], maps: list[np.ndarray]) -> list[dict]:
    checks = []
    levels = np.array([frame["level"] for frame in frames], dtype=np.float64)
    centre = float(np.median(levels))
    scatter = _robust_sigma(levels)
    pixel_noise = float(np.median([frame["noise"] for frame in frames]))
    limit = max(DARK_LEVEL_SIGMA * scatter, DARK_LEVEL_MIN_ADU, 0.25 * pixel_noise)
    temperatures = [frame["temperature"] for frame in frames if frame["temperature"] is not None]
    temperature = float(np.median(temperatures)) if temperatures else None
    reference_map = None
    shapes = Counter(item.shape for item in maps)
    common = shapes.most_common(1)[0][0] if maps else None
    if len(frames) >= 3 and common is not None:
        reference_map = np.median(np.stack([item for item in maps if item.shape == common]), axis=0)
    for frame, block_map in zip(frames, maps):
        difference = frame["level"] - centre
        frame["deviation"] = difference
        if len(frames) >= 3 and abs(difference) > limit:
            _flag(frame, "warn" if abs(difference) < 4 * limit else "bad",
                  f"Level {_fmt(difference, 3, 'ADU')} {'above' if difference > 0 else 'below'} the group median "
                  + ("(it saw light, or the sensor was warmer)." if difference > 0 else "(colder, or another offset)."))
        if temperature is not None and frame["temperature"] is not None:
            delta = frame["temperature"] - temperature
            if abs(delta) > TEMPERATURE_TOLERANCE:
                _flag(frame, "warn", f"Sensor at {frame['temperature']:+.1f} °C against {temperature:+.1f} °C for the rest "
                                     "(cooler still settling?); dark current changes about 2× per "
                                     f"{DARK_DOUBLING_C:g} °C.")
        frame["structure"] = None
        if reference_map is not None and block_map.shape == reference_map.shape:
            residual = block_map - reference_map
            residual = residual - np.median(residual)
            structure = float(np.subtract(*np.percentile(residual, [98, 2])))
            noise = 1.2533 * frame["noise"] / frame["block"]
            frame["structure"] = structure
            threshold = max(DARK_LEAK_MIN_STRUCTURE, DARK_LEAK_STRUCTURE_SIGMA * noise)
            if structure > threshold:
                _flag(frame, "bad" if structure > 4 * threshold else "warn",
                      f"Uneven by {_fmt(structure, 3, 'ADU')} against the other {kind.replace('_', ' ')}s: light reached the sensor "
                      "(a gap at the cap, filter wheel or focuser, or a lit room).")
        if frame["saturated"] is not None and frame["saturated"] > DARK_SATURATED_WARN:
            _flag(frame, "warn", f"{_pct(frame['saturated'], 2)} of pixels saturated: bright light reached the sensor.")
    if len(frames) == 1:
        checks.append(_check("warn", "Only one frame",
                             "A lone exposure is often the first frame after a change, recorded with the previous settings; "
                             "it also makes a noisy master."))
    elif len(frames) < DARK_MIN_FRAMES:
        checks.append(_check("info", f"{len(frames)} frames", f"{max(20, DARK_MIN_FRAMES)}+ make a quieter master."))
    if len(temperatures) > 1 and max(temperatures) - min(temperatures) > 2 * TEMPERATURE_TOLERANCE:
        checks.append(_check("warn", "Temperature drifted",
                             f"{min(temperatures):+.1f} to {max(temperatures):+.1f} °C across the group."))
    if not temperatures and kind != "bias":
        checks.append(_check("info", "No sensor temperature in the headers"))
    return checks, reference_map


def _flat_group(frames: list[dict], maps: list[np.ndarray]) -> list[dict]:
    checks = []
    levels = np.array([frame["level"] for frame in frames], dtype=np.float64)
    centre = float(np.median(levels))
    exposures = [frame["exposure"] for frame in frames]
    common_exposure = _mode([round(value, 4) if value is not None else None for value in exposures])
    fixed_exposure = common_exposure is not None and sum(
        1 for value in exposures if value is not None and round(value, 4) == common_exposure) >= 0.75 * len(frames)
    shapes = Counter(item.shape for item in maps)
    common = shapes.most_common(1)[0][0] if maps else None
    normalized = [item / max(frame["level"], 1e-6) if item.shape == common else None for frame, item in zip(frames, maps)]
    reference = (np.median(np.stack([item for item in normalized if item is not None]), axis=0)
                 if len(frames) >= 3 and common is not None else None)
    for frame, item in zip(frames, normalized):
        fraction = frame["level_fraction"]
        if fraction is not None:
            if fraction < FLAT_LEVEL_VERY_LOW:
                _flag(frame, "bad", f"Level only {_pct(fraction, 2)} of full scale: far too faint (noisy, and CMOS response "
                                    "can be non-linear this low).")
            elif fraction < FLAT_LEVEL_LOW:
                _flag(frame, "warn", f"Level {_pct(fraction, 2)} of full scale: underexposed; aim for about 30–50%.")
            elif fraction > FLAT_LEVEL_HIGH:
                _flag(frame, "warn", f"Level {_pct(fraction, 2)} of full scale: close to saturation, where the response "
                                     "is no longer linear; aim for about 30–50%.")
        if frame["saturated"] is not None and frame["saturated"] > SATURATED_PIXELS_BAD:
            _flag(frame, "bad", f"{_pct(frame['saturated'], 2)} of pixels saturated: these cannot be flat-fielded.")
        relative = frame["level"] / centre - 1.0 if centre else 0.0
        frame["deviation"] = relative
        if len(frames) >= 3 and abs(relative) > FLAT_LEVEL_SPREAD:
            _flag(frame, "warn", f"Level {_pct(relative, 2)} from the group median "
                                 + ("with the same exposure: another filter, or the panel/sky changed." if fixed_exposure
                                    else "(sky flats brighten or fade, which is fine if the shape matches)."))
        if fixed_exposure and frame["exposure"] is not None and round(frame["exposure"], 4) != common_exposure:
            _flag(frame, "warn", f"Exposure {frame['exposure']:g} s where the rest have {common_exposure:g} s.")
        if frame["folder_filter"] and frame["filter"] and frame["folder_filter"] != frame["filter"]:
            _flag(frame, "warn", f"The header says filter {frame['filter']} but the file is in a {frame['folder_filter']} folder.")
        frame["structure"] = None
        if reference is not None and item is not None:
            residual, _, slope_x, slope_y = _plane_residual(item / reference - 1.0)
            shape = float(np.percentile(np.abs(residual), 99))
            frame["structure"] = shape
            frame["gradient"] = float(math.hypot(slope_x, slope_y))
            if shape > FLAT_SHAPE_WARN:
                _flag(frame, "bad" if shape > FLAT_SHAPE_BAD else "warn",
                      f"Shape differs from the other flats by up to {_pct(shape, 2)} (after removing a gradient): a shadow, "
                      "moved dust, a cloud, or a flat taken through another filter.")
    if len(frames) == 1:
        checks.append(_check("warn", "Only one frame",
                             "A lone flat is often the first frame after a filter change, recorded with the previous filter; "
                             "it also makes a noisy master."))
    elif len(frames) < FLAT_MIN_FRAMES:
        checks.append(_check("info", f"{len(frames)} frames", "20–50 flats keep the master's noise out of the lights."))
    fractions = [frame["level_fraction"] for frame in frames if frame["level_fraction"] is not None]
    if fractions:
        checks.append(_check("info", "Exposure level",
                             f"{_pct(min(fractions), 2)}–{_pct(max(fractions), 2)} of full scale (median {_pct(float(np.median(fractions)), 2)})."))
    noise = _flat_noise(frames)
    if noise is not None:
        master = noise / math.sqrt(len(frames))
        level = "warn" if master > FLAT_NOISE_WARN else "ok"
        checks.append(_check(level, f"Master flat noise about {_pct(master, 2)}",
                             f"{_pct(noise, 2)} per flat / √{len(frames)}."
                             + (" More flats, or a brighter level, would lower it (dithering also hides it)." if level == "warn" else "")))
    return checks


def _flat_noise(frames: list[dict]) -> float | None:
    """Typical single-flat relative noise (photon + read), from the pixel noise at each flat's level."""
    values = [frame["noise"] / frame["level"] for frame in frames if frame["level"] and frame["level"] > 0]
    return float(np.median(values)) if values else None


def _group_stats(kind: str, frames: list[dict]) -> list[list[str]]:
    levels = np.array([frame["level"] for frame in frames], dtype=np.float64)
    noises = np.array([frame["noise"] for frame in frames], dtype=np.float64)
    level = float(np.median(levels))
    stats = [["Frames", str(len(frames))]]
    exposures = sorted({frame["exposure"] for frame in frames if frame["exposure"] is not None})
    if kind != "bias":
        stats.append(["Exposure", (", ".join(f"{value:g} s" for value in exposures[:4])
                                   + (f" … ({len(exposures)} values)" if len(exposures) > 4 else "")) or "–"])
    gain, offset = _mode([frame["gain"] for frame in frames]), _mode([frame["offset"] for frame in frames])
    stats.append(["Gain / offset", f"{_fmt(gain)} / {_fmt(offset)}"])
    temperatures = [frame["temperature"] for frame in frames if frame["temperature"] is not None]
    if temperatures:
        low, high = min(temperatures), max(temperatures)
        stats.append(["Sensor temperature", f"{low:+.1f} °C" if high - low < 0.05 else f"{low:+.1f} to {high:+.1f} °C"])
    if kind == "flat":
        fractions = [frame["level_fraction"] for frame in frames if frame["level_fraction"] is not None]
        stats.append(["Median level", _fmt(level, 5, "ADU")
                      + (f" ({_pct(float(np.median(fractions)), 2)} of full scale)" if fractions else "")])
        stats.append(["Level spread", _pct(_robust_sigma(levels) / level if level else None, 2)])
        noise = _flat_noise(frames)
        stats.append(["Noise per flat", _pct(noise, 2)])
        stats.append(["Master flat noise", _pct(noise / math.sqrt(len(frames)), 2) if noise is not None else "–"])
    else:
        stats.append(["Median level", _fmt(level, 5, "ADU")])
        stats.append(["Level spread", _fmt(_robust_sigma(levels), 3, "ADU")])
        stats.append(["Noise per frame", _fmt(float(np.median(noises)), 4, "ADU")])
    return stats


def _compatible(first: tuple, second: tuple) -> bool:
    return all(a is None or b is None or a == b for a, b in zip(first, second))


def _dark_group_light(groups: list[dict], internals: dict[str, dict]) -> None:
    """Light-leak tests on whole dark groups, which frame-to-frame comparison cannot see.

    Mirrors calibration.find_light_leaked_darks on the raw frames: a group's
    median map is uneven (light reached every frame), and, with biases, its
    signal above bias builds much faster than the cleanest group's.
    """
    biases = {(group["settings"].get("gain"), group["settings"].get("offset")): internals[group["id"]]
              for group in groups if group["kind"] == "bias"}
    measured = []
    for group in groups:
        if group["kind"] not in ("dark", "dark_flat"):
            continue
        info = internals[group["id"]]
        key = (group["settings"].get("gain"), group["settings"].get("offset"))
        bias = biases.get(key) or next((value for bias_key, value in biases.items() if _compatible(key, bias_key)), None)
        reference = info["reference"]
        structure = None
        if reference is not None:
            signal = reference
            if bias is not None and bias["reference"] is not None and bias["reference"].shape == reference.shape:
                signal = reference - bias["reference"]
            structure = _structure(signal, info["noise"] / math.sqrt(max(group["count"], 1)), info["block"])
            structure["limit"] = max(DARK_LEAK_MIN_STRUCTURE, DARK_LEAK_STRUCTURE_SIGMA * structure["noise"])
            group["structure"] = structure["range"]
        exposure = group["settings"].get("exposure")
        rate = None
        if bias is not None and exposure:
            above = info["level"] - bias["level"]
            rate = above / exposure
            group["stats"] += [["Above bias", _fmt(above, 4, "ADU")], ["Dark current", _fmt(rate, 3, "ADU/s")]]
        group["rate"] = rate
        measured.append((group, rate, structure, info["temperature"], bias is not None))
    for group, rate, structure, temperature, has_bias in measured:
        structured = structure is not None and structure["range"] >= structure["limit"]
        if not structured:
            continue
        cleaner = [item for item in measured if item[0]["kind"] == group["kind"] and item[1] is not None
                   and item[0] is not group and (temperature is None or item[3] is None
                                                 or abs(item[3] - temperature) <= DARK_LEAK_MAX_TEMP_DIFF)]
        clean = min(cleaner, key=lambda item: item[1]) if cleaner and rate is not None else None
        if clean is not None and rate >= DARK_LEAK_RATE_RATIO * max(clean[1], 0.0) and rate - clean[1] >= DARK_LEAK_MIN_RATE:
            times = f", {rate / clean[1]:.0f}× " if clean[1] > 0.05 else ", against "
            group["checks"].append(_check(
                "bad", "These darks saw light",
                f"Their signal above bias builds at {_fmt(rate, 3, 'ADU/s')}{times}the {clean[0]['settings']['exposure']:g} s "
                f"group's {_fmt(clean[1], 3, 'ADU/s')}, with a {_fmt(structure['range'], 3, 'ADU')} large-scale pattern in "
                "every frame. Dark current builds at one rate whatever the exposure, so the extra is light (a cap, "
                "filter-wheel or focuser gap, or a lit room). Calibration takes the smooth light out of such masters, "
                "but retaking them capped, covered and in the dark is better."))
        else:
            group["checks"].append(_check(
                "bad" if structure["range"] >= 4 * structure["limit"] else "warn",
                f"Every frame uneven by {_fmt(structure['range'], 3, 'ADU')}",
                "The pattern is in the whole group, so no single frame stands out: light reached the sensor throughout"
                + ("" if has_bias else ", or it is the camera's bias pattern (add biases to tell them apart)")
                + ". Amp glow at an edge or corner is normal; a lumpy pattern across the middle is not."))
    for group in groups:
        group["level"] = _level(*group["checks"])


def _calibrated_filter(frame: dict, flat_map: tuple[str, str | None, str | None]) -> str | None:
    """The filter a raw flat calibrates under the run's flat filter labels (preprocessing.flat_filter_name)."""
    name, start, end = flat_map
    recorded = frame.get("filter")
    mapping = CHANNEL_MAPS.get(name, {})
    if recorded not in mapping:
        return recorded
    night = frame.get("night")
    if (start or end) and (night is None or (start and night < start) or (end and night > end)):
        return recorded
    return mapping[recorded]


def analyse_frames(inputs: dict[str, list[str]], cache_dir: Path | None, log=print,
                   progress=lambda _: None, flat_map: tuple[str, str | None, str | None] = ("labelled", None, None)
                   ) -> list[dict]:
    """Group the raw calibration frames and flag the ones that differ from their group.

    Flats are grouped by the filter they were recorded under; with a flat
    filter-label swap the group says which lights it calibrates.
    """
    jobs = [(kind, str(path)) for role, kind in ROLES for path in inputs.get(role, []) or []]
    measured: list[tuple[str, dict, np.ndarray] | tuple[str, dict, None]] = []
    done = 0

    def measure(job: tuple[str, str]):
        kind, path = job
        try:
            stats, blocks = measure_frame(path, kind, cache_dir)
            return kind, stats, blocks
        except Exception as exc:  # unreadable frames are reported, not fatal
            return kind, {"name": Path(path.replace("::", "/")).name, "path": path, "error": str(exc)}, None

    with ThreadPoolExecutor(max_workers=FRAME_WORKERS) as executor:
        for result in executor.map(measure, jobs):
            measured.append(result)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                log(f"Measured {done}/{len(jobs)} calibration frame(s)")
            progress(done / max(len(jobs), 1))

    groups: dict[tuple, list[tuple[dict, np.ndarray | None]]] = {}
    unreadable = []
    for kind, stats, blocks in measured:
        if blocks is None:
            unreadable.append((kind, stats))
            continue
        groups.setdefault((kind, *_group_key(kind, stats)), []).append((stats, blocks))
    # Flats are split by night only when one filter has flats from several nights (as the masters are).
    split = {}
    for key, members in groups.items():
        if key[0] == "flat":
            nights = {stats.get("night") for stats, _ in members}
            if len(nights) > 1:
                for stats, blocks in members:
                    split.setdefault((*key, stats.get("night") or "unknown"), []).append((stats, blocks))
                continue
        split[key] = members

    report, internals = [], {}
    for key in sorted(split, key=lambda item: (KIND_ORDER[item[0]], tuple(str(part) for part in item[1:]))):
        kind = key[0]
        members = sorted(split[key], key=lambda member: _time_key(member[0]))
        frames, maps = [], []
        for index, (stats, blocks) in enumerate(members):
            frame = {name: value for name, value in stats.items() if not name.startswith("_")}
            frame.update(index=index, flags=[])
            frames.append(frame)
            maps.append(blocks)
        _settings_flags(frames)
        if kind == "flat":
            checks, reference = _flat_group(frames, maps), None
        else:
            checks, reference = _dark_group(kind, frames, maps)
        group_id = "-".join(str(part) for part in key)
        temperatures = [frame["temperature"] for frame in frames if frame["temperature"] is not None]
        internals[group_id] = {
            "reference": reference, "block": frames[0]["block"],
            "noise": float(np.median([frame["noise"] for frame in frames])),
            "level": float(np.median([frame["level"] for frame in frames])),
            "temperature": float(np.median(temperatures)) if temperatures else None,
        }
        for frame in frames:
            if frame["flags"] and frame["index"] == 0 and len(frames) > 2 and any(
                    flag["level"] in ("warn", "bad") for flag in frame["flags"]):
                _flag(frame, "info", FIRST_FRAME_NOTE)
            frame["level_flag"] = _level(*frame["flags"]) if frame["flags"] else "ok"
        flagged = sum(frame["level_flag"] in ("warn", "bad") for frame in frames)
        if flagged:
            checks.insert(0, _check("bad" if any(frame["level_flag"] == "bad" for frame in frames) else "warn",
                                    f"{flagged} of {len(frames)} frame{'s' if len(frames) != 1 else ''} flagged",
                                    "See the table: flagged frames are highlighted. Remove them from the calibration folders "
                                    "(or retake them) and run calibration again in a new output folder."))
        else:
            checks.insert(0, _check("ok", f"All {len(frames)} frame{'s' if len(frames) != 1 else ''} consistent"))
        night = key[2] if kind == "flat" and len(key) > 2 else None
        label = _group_label(kind, key[1:], night)
        if kind == "flat" and flat_map[0] != "labelled":
            used = sorted({str(_calibrated_filter(frame, flat_map)) for frame in frames})
            if used != [str(key[1])]:
                label += f" → calibrates {' and '.join(used)} lights"
                checks.append(_check("info", f"Used as {' and '.join(used)} flats",
                                     f"Recorded as {key[1]}; with flat filter labels {MAP_TEXT.get(flat_map[0], flat_map[0])} "
                                     f"these flats calibrate the {' and '.join(used)} lights. Their headers are unchanged."))
        settings = {name: _mode([frame[name] for frame in frames]) for name in ("gain", "offset", "binning", "exposure")}
        report.append(_clean({
            "id": group_id, "kind": kind, "label": label,
            "count": len(frames), "flagged": flagged, "level": _level(*checks), "checks": checks,
            "settings": settings, "stats": _group_stats(kind, frames),
            "temperature": [min(temperatures), max(temperatures)] if temperatures else None,
            "frames": frames,
        }))
    _dark_group_light(report, internals)
    if unreadable:
        frames = [{**stats, "index": index, "flags": [{"level": "bad", "text": f"Could not read: {stats['error']}"}],
                   "level_flag": "bad"} for index, (_, stats) in enumerate(unreadable)]
        report.append({"id": "unreadable", "kind": "unreadable", "label": "Unreadable frames", "count": len(frames),
                       "flagged": len(frames), "level": "bad",
                       "checks": [_check("bad", f"{len(frames)} frame(s) could not be read")], "settings": {}, "stats": [],
                       "temperature": None, "frames": frames})
    return report


# ---------------------------------------------------------------- driver ---

def _calibration_inputs(config: dict, manifest: dict) -> tuple[dict[str, list[str]], str]:
    from_manifest = {role: list(manifest.get(role) or []) for role, _ in ROLES}
    if any(from_manifest.values()):
        return from_manifest, "run"
    selection = {role: [str(path) for path in (config.get(role) or [])] for role, _ in ROLES}
    return selection, "selection" if any(selection.values()) else "none"


def _flat_map(config: dict, manifest: dict, source: str) -> tuple[str, str | None, str | None]:
    """The flat filter labels the run used (its manifest), or the ones selected for the next run."""
    options = manifest.get("calibration_options") if source == "run" else None
    if isinstance(options, dict):
        nights = options.get("flat_map_nights") or [None, None]
        name, start, end = options.get("flat_filter_map") or "labelled", nights[0], nights[1]
    else:
        name, start, end = config.get("flat_filter_map") or "labelled", config.get("flat_map_from"), config.get("flat_map_until")
    name = str(name).strip().lower()
    return (name if name in CHANNEL_MAPS else "labelled", start or None, end or None)


def _summary(masters: list[dict], groups: list[dict]) -> dict:
    issues = []
    for master in masters:
        for check in master["checks"]:
            if check["level"] in ("warn", "bad"):
                issues.append({"level": check["level"], "text": f"{master['label']}: {check['title']}"})
    for group in groups:
        for check in group["checks"]:
            if check["level"] in ("warn", "bad"):
                issues.append({"level": check["level"], "text": f"{group['label']}: {check['title']}"})
    issues.sort(key=lambda item: -LEVELS.index(item["level"]))
    levels = [item["level"] for item in masters] + [item["level"] for item in groups]
    worst = max(levels, key=LEVELS.index) if levels else "ok"
    return {"masters": len(masters), "groups": len(groups),
            "frames": sum(group["count"] for group in groups),
            "flagged_frames": sum(group["flagged"] for group in groups),
            "level": worst, "issues": issues}


def report_path(output_dir: Path) -> Path:
    return Path(output_dir) / REPORT_DIR / REPORT_NAME


def load_report(output_dir: Path) -> dict | None:
    path = report_path(output_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_calibration_inspection(config: dict, log=print, progress=lambda _: None) -> dict:
    """Inspect the run's masters and raw calibration frames; write and return the report."""
    text = str(config.get("output_dir", "") or "").strip()
    if not text:
        raise ValueError("Choose the output folder first.")
    output_dir = Path(text)
    started = time.monotonic()
    manifest = {}
    manifest_file = output_dir / "calibration_manifest.json"
    if manifest_file.exists():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
    inputs, source = _calibration_inputs(config, manifest)
    master_count = len(_master_entries(output_dir, manifest))
    frame_count = sum(len(paths) for paths in inputs.values())
    if not master_count and not frame_count:
        raise ValueError("Nothing to inspect: no masters in this output folder yet, and no darks, flats, dark flats or "
                         "biases are selected.")
    qc_dir = output_dir / REPORT_DIR
    qc_dir.mkdir(parents=True, exist_ok=True)
    log(f"Calibration inspection: {master_count} master(s), {frame_count} raw calibration frame(s) "
        f"({'this run' if source == 'run' else 'current selection'})")
    weight = master_count * 4 + frame_count
    masters = inspect_masters(output_dir, manifest, qc_dir, log,
                              lambda value: progress(value * master_count * 4 / max(weight, 1)))
    groups = analyse_frames(inputs, qc_dir / "cache", log,
                            lambda value: progress((master_count * 4 + value * frame_count) / max(weight, 1)),
                            flat_map=_flat_map(config, manifest, source))
    report = _clean({
        "kind": "calibration_inspection", "version": REPORT_VERSION,
        "output_dir": str(output_dir.resolve()), "created": datetime.now().isoformat(timespec="seconds"),
        "source": source, "summary": _summary(masters, groups), "masters": masters, "groups": groups,
        "elapsed": round(time.monotonic() - started, 1),
    })
    path = report_path(output_dir)
    _write_json_atomic(path, report)
    report["report"] = str(path.resolve())
    summary = report["summary"]
    log(f"Calibration inspection complete: {summary['flagged_frames']} of {summary['frames']} frame(s) flagged, "
        f"{len(summary['issues'])} issue(s); report {path}")
    for issue in summary["issues"][:12]:
        log(f"  {issue['level'].upper()}: {issue['text']}")
    return report
