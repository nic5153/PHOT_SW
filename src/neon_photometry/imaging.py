from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .fitsio import read_fits
from .native import native_core
from .variability import _looks_saturated, detect_stack_sources


FILTER_ALIASES = {
    "L": "L",
    "LUM": "L",
    "LUMINANCE": "L",
    "R": "R",
    "RED": "R",
    "G": "G",
    "GREEN": "G",
    "B": "B",
    "BLUE": "B",
}


def normalize_filter_name(value: object | None) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "", str(value or "")).upper()
    return FILTER_ALIASES.get(text, text or "UNKNOWN")


def infer_filter_name(path: Path, header: fits.Header | None = None) -> str:
    if header is not None:
        for key in ("FILTER", "FILTERNAME", "FILT"):
            if key in header and str(header[key]).strip():
                return normalize_filter_name(header[key])
    for part in reversed(path.parts):
        normalized = normalize_filter_name(part)
        if normalized in FILTER_ALIASES.values():
            return normalized
    return "UNKNOWN"


def _stretch(data: np.ndarray) -> np.ndarray:
    finite = np.asarray(data, dtype=np.float64)
    valid = finite[np.isfinite(finite)]
    if valid.size == 0:
        return np.zeros(finite.shape, dtype=np.float32)
    low, high = np.percentile(valid, (1.0, 99.7))
    if high <= low:
        return np.zeros(finite.shape, dtype=np.float32)
    scaled = np.clip((finite - low) / (high - low), 0.0, 1.0)
    return np.asarray(np.arcsinh(8.0 * scaled) / np.arcsinh(8.0), dtype=np.float32)


COLOR_FALLBACKS = ("synthetic", "bicolor", "none")
SKY_DISPLAY_LEVEL = 0.06


def _neutral_stretch(data: np.ndarray) -> np.ndarray:
    """Arcsinh stretch that maps the sky to the same display level in every channel."""
    data = np.asarray(data, dtype=np.float64)
    valid = data[np.isfinite(data)]
    if valid.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    sample = valid[:: max(1, valid.size // 2_000_000)]
    sky = float(np.median(sample))
    high = float(np.percentile(sample, 99.7))
    if high <= sky:
        return np.zeros(data.shape, dtype=np.float32)
    span = (high - sky) / (1.0 - SKY_DISPLAY_LEVEL)
    scaled = np.clip((data - sky) / span + SKY_DISPLAY_LEVEL, 0.0, 1.0)
    return np.asarray(np.arcsinh(8.0 * scaled) / np.arcsinh(8.0), dtype=np.float32)


def flatten_background(data: np.ndarray, order: int = 3, block: int = 64) -> np.ndarray:
    """Subtract a smooth sky surface (display only), leaving sky at about zero.

    Each filter carries its own light-pollution gradient, and stretching
    channels independently turns their differences into strong colour washes.
    A low-order polynomial fitted to block medians, with stars and nebulosity
    rejected as positive outliers, removes the gradient but not compact or
    moderately extended objects.
    """
    data = np.asarray(data, dtype=np.float32)
    height, width = data.shape
    rows, columns = height // block, width // block
    finite = np.isfinite(data)
    if rows < 3 or columns < 3 or not finite.any():
        values = data[finite]
        return data - np.float32(np.median(values)) if values.size else data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(data[:rows * block, :columns * block].reshape(rows, block, columns, block), axis=(1, 3))
    grid_y, grid_x = np.indices((rows, columns))
    u = ((grid_x + 0.5) * block - width / 2) / (width / 2)
    v = ((grid_y + 0.5) * block - height / 2) / (height / 2)
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]

    def design(x, y):
        return np.stack([x ** i * y ** j for i, j in terms], axis=-1)

    keep = np.isfinite(medians)
    coefficients = None
    for _ in range(8):
        if keep.sum() < 2 * len(terms):
            break
        coefficients = np.linalg.lstsq(design(u[keep], v[keep]), medians[keep], rcond=None)[0]
        residual = medians - design(u, v) @ coefficients
        sigma = 1.4826 * float(np.median(np.abs(residual[keep] - np.median(residual[keep])))) or 1e-6
        updated = np.isfinite(medians) & (residual < 2.0 * sigma) & (residual > -3.0 * sigma)
        if np.array_equal(updated, keep):
            break
        keep = updated
    if coefficients is None:
        return data - np.float32(np.nanmedian(medians))
    yy = ((np.arange(height, dtype=np.float32) + 0.5) - height / 2) / (height / 2)
    xx = ((np.arange(width, dtype=np.float32) + 0.5) - width / 2) / (width / 2)
    model = np.zeros((height, width), dtype=np.float32)
    for (i, j), coefficient in zip(terms, coefficients):
        model += np.float32(coefficient) * np.outer(yy ** j, xx ** i).astype(np.float32)
    return data - model


def _minus_sky(data: np.ndarray) -> np.ndarray:
    return flatten_background(data)


def complete_rgb_channels(
    channel_stacks: dict[str, np.ndarray],
    fallback: str = "synthetic",
) -> tuple[dict[str, np.ndarray], str | None]:
    """Fill a missing red channel for a progress preview; never for science.

    "synthetic": R = L - G - B after subtracting each channel's sky. A
    luminance filter passes roughly R + G + B, so with one camera and equal
    exposures the remainder approximates red; on the IC5146 stacks it was a
    stable ~51% of L for unsaturated stars. "bicolor": R = G, G = (G + B)/2.
    Returns the channels to display and a note describing what was done.
    """
    if fallback not in COLOR_FALLBACKS:
        raise ValueError(f"Unsupported color fallback: {fallback}")
    if all(channel in channel_stacks for channel in ("R", "G", "B")):
        return channel_stacks, "true color from R, G and B stacks"
    if fallback == "none" or "R" in channel_stacks or not {"G", "B"} <= set(channel_stacks):
        return channel_stacks, None
    green, blue = _minus_sky(channel_stacks["G"]), _minus_sky(channel_stacks["B"])
    completed = dict(channel_stacks)
    if fallback == "synthetic" and "L" in channel_stacks:
        completed["R"] = np.clip(_minus_sky(channel_stacks["L"]) - green - blue, 0.0, None)
        return completed, "SYNTHETIC red = L - G - B (progress preview only, not true color)"
    completed["R"], completed["G"], completed["B"] = green, 0.5 * (green + blue), blue
    return completed, "BICOLOR map R = G, G = (G + B) / 2, B = B (progress preview only, not true color)"


def write_lrgb_preview(
    channel_stacks: dict[str, np.ndarray],
    path: Path,
) -> tuple[Path | None, np.ndarray | None]:
    """Write an RGB preview, optionally modulated by a luminance channel."""
    if not all(channel in channel_stacks for channel in ("R", "G", "B")):
        return None, None
    # Remove each channel's sky gradient, then stretch every channel from its
    # own sky level so the background comes out neutral; display only, the
    # FITS channel stacks are unchanged.
    rgb = np.stack([_neutral_stretch(flatten_background(channel_stacks[channel])) for channel in ("R", "G", "B")], axis=-1)
    covered = np.all([np.isfinite(channel_stacks[channel]) for channel in channel_stacks], axis=0)
    if "L" in channel_stacks:
        luminance = _neutral_stretch(flatten_background(channel_stacks["L"]))
        rgb_luminance = np.maximum(np.mean(rgb, axis=-1), 0.06)
        rgb = rgb * ((0.25 + 0.75 * luminance) / rgb_luminance)[..., None]
    rgb = np.nan_to_num(np.clip(rgb, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    # Edges covered by only some filters (different nights and camera angles)
    # would show false colour; keep the common footprint.
    rgb[~covered] = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb * 255.0, dtype=np.uint8), "RGB").save(path)
    return path, np.moveaxis(rgb, -1, 0)


# Per-frame normalization of aligned lights before they are combined:
#   normalized = scale * frame + background(x, y)
# scale is the median matched-star flux ratio reference/frame (transparency,
# airmass); background is a constant or plane fitted to reference - scale *
# frame over 8x8-pixel block means, so nebulosity common to both cancels.
STACK_NORMALIZATION_VERSION = 1
BACKGROUND_MODELS = ("offset", "plane")
NOISE_BLOCK = 8
NORMALIZATION_STARS = 150
NORMALIZATION_MIN_STARS = 5
NORMALIZATION_WORKERS = 2


@dataclass(frozen=True)
class StackReference:
    """Matched-star catalogue and sky block means of one stack reference frame."""
    name: str
    shape: tuple[int, int]
    stars: np.ndarray
    fluxes: np.ndarray
    fwhm: float | None
    radii: tuple[float, float, float]
    blocks: np.ndarray


def _block_means(data: np.ndarray, size: int = NOISE_BLOCK) -> np.ndarray:
    height, width = data.shape
    rows, columns = height // size, width // size
    if rows == 0 or columns == 0:
        return np.full((max(rows, 1), max(columns, 1)), np.nan, dtype=np.float32)
    trimmed = data[:rows * size, :columns * size]
    return trimmed.reshape(rows, size, columns, size).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values)[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def block_sky_noise(blocks: np.ndarray, size: int = NOISE_BLOCK) -> float:
    """Per-pixel sky noise from differences of neighbouring block means.

    Resampling only moves noise within a pixel or two, so a block mean barely
    changes. Per-pixel scatter of an aligned frame would instead depend on its
    sub-pixel shift (bilinear halves the noise at half-pixel phase) and bias
    inverse-variance weights toward arbitrary frames.
    """
    differences = np.concatenate([(blocks[:, 1:] - blocks[:, :-1]).ravel(),
                                  (blocks[1:] - blocks[:-1]).ravel()])
    return _robust_sigma(differences) / np.sqrt(2.0) * size


def _aperture_fluxes(data: np.ndarray, stars: np.ndarray, radii: tuple[float, float, float]) -> np.ndarray:
    return np.asarray([native_core.aperture_photometry(data, float(x), float(y), *radii)[0] for x, y in stars],
                      dtype=np.float64)


def _median_fwhm(data: np.ndarray, stars: np.ndarray) -> float | None:
    values = np.asarray([native_core.source_fwhm(data, float(x), float(y)) for x, y in stars[:40]], dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if values.size else None


def prepare_stack_reference(data: np.ndarray, name: str = "",
                            max_stars: int = NORMALIZATION_STARS) -> StackReference:
    """Detect isolated, unsaturated stars and keep their reference fluxes."""
    data = np.asarray(data, dtype=np.float32)
    blocks = _block_means(data)
    finite = np.isfinite(data)
    empty = StackReference(name, data.shape, np.empty((0, 2)), np.empty(0), None, (4.0, 7.0, 12.0), blocks)
    if not finite.any():
        return empty
    detection = np.where(finite, data, np.float32(np.median(data[finite][::7])))
    detection = detection - gaussian_filter(detection, sigma=12.0)
    sources = detect_stack_sources(detection, limit=2000, threshold_sigma=6.0)
    if len(sources) < NORMALIZATION_MIN_STARS:
        return empty
    positions = np.asarray([(source["x"], source["y"]) for source in sources], dtype=np.float64)
    fwhm = _median_fwhm(data, positions)
    radius = float(np.clip(2.5 * (fwhm or 3.0), 4.0, 15.0))
    inner, outer = radius + 3.0, radius + 3.0 + max(5.0, radius)
    nearest = cKDTree(positions).query(positions, k=2)[0][:, 1]
    ceiling = 0.85 * float(np.nanmax(data))
    height, width = data.shape
    chosen = []
    for (x, y), separation in zip(positions, nearest):
        if (separation <= outer + radius or x < outer or y < outer
                or x >= width - 1 - outer or y >= height - 1 - outer
                or data[int(round(y)), int(round(x))] >= ceiling or _looks_saturated(data, x, y)):
            continue
        chosen.append((x, y))
        if len(chosen) == max_stars:
            break
    stars = np.asarray(chosen, dtype=np.float64).reshape(-1, 2)
    fluxes = _aperture_fluxes(data, stars, (radius, inner, outer))
    good = np.isfinite(fluxes) & (fluxes > 0)
    return StackReference(name, data.shape, stars[good], fluxes[good], fwhm, (radius, inner, outer), blocks)


def _fit_background(difference: np.ndarray, shape: tuple[int, int], model: str) -> tuple[float, float, float]:
    """Robust constant or plane a + b*u + c*v over block centres (u, v in image widths from the centre)."""
    rows, columns = np.indices(difference.shape)
    height, width = shape
    u = ((columns + 0.5) * NOISE_BLOCK - 0.5 - (width - 1) / 2) / width
    v = ((rows + 0.5) * NOISE_BLOCK - 0.5 - (height - 1) / 2) / height
    valid = np.isfinite(difference)
    if valid.sum() < 3:
        return 0.0, 0.0, 0.0
    keep = valid
    coefficients = np.zeros(3)
    for _ in range(6):
        if model == "plane" and keep.sum() >= 10:
            design = np.column_stack([np.ones(int(keep.sum())), u[keep], v[keep]])
            coefficients = np.linalg.lstsq(design, difference[keep].astype(np.float64), rcond=None)[0]
        else:
            coefficients = np.asarray([float(np.median(difference[keep])), 0.0, 0.0])
        residual = difference - (coefficients[0] + coefficients[1] * u + coefficients[2] * v)
        center, sigma = float(np.median(residual[keep])), _robust_sigma(residual[keep])
        updated = valid & (np.abs(residual - center) <= 3.0 * max(sigma, 1e-6))
        if updated.sum() < 3 or np.array_equal(updated, keep):
            break
        keep = updated
    return float(coefficients[0]), float(coefficients[1]), float(coefficients[2])


def measure_stack_frame(data: np.ndarray, reference: StackReference, background: str = "offset") -> dict[str, object]:
    """Scale, background model, sky noise and FWHM of one aligned frame vs the reference."""
    if background not in BACKGROUND_MODELS:
        raise ValueError(f"Unsupported background model: {background}")
    data = np.asarray(data, dtype=np.float32)
    if data.shape != reference.shape:
        raise ValueError("Frame and stack reference dimensions do not match")
    blocks = _block_means(data)
    scale, matched, scatter = 1.0, 0, None
    if len(reference.stars) >= NORMALIZATION_MIN_STARS:
        fluxes = _aperture_fluxes(data, reference.stars, reference.radii)
        good = np.isfinite(fluxes) & (fluxes > 0)
        if good.sum() >= NORMALIZATION_MIN_STARS:
            log_ratio = np.log(reference.fluxes[good] / fluxes[good])
            center, sigma = float(np.median(log_ratio)), _robust_sigma(log_ratio)
            keep = np.abs(log_ratio - center) <= 3.0 * max(sigma, 1e-4)
            scale, matched, scatter = float(np.exp(np.median(log_ratio[keep]))), int(keep.sum()), sigma
    plane = _fit_background(reference.blocks - scale * blocks, data.shape, background)
    finite_blocks = blocks[np.isfinite(blocks)]
    return {
        "scale": scale,
        "background_plane": list(plane),
        "background_offset": plane[0],
        "sky_level": float(np.median(finite_blocks)) if finite_blocks.size else None,
        "sky_noise": block_sky_noise(blocks),
        "fwhm": _median_fwhm(data, reference.stars) if len(reference.stars) else None,
        "matched_stars": matched,
        "scale_scatter": scatter,
        "scale_method": "matched_stars" if matched else "unscaled",
    }


def _quality_score(metrics: dict | None) -> float:
    """Point-source S/N proxy from alignment-time quality metrics."""
    try:
        flux = float(metrics["stellar_flux"])
        noise = float(metrics["background_std"])
        fwhm = float(metrics["median_fwhm"])
    except (KeyError, TypeError, ValueError):
        return float("-inf")
    value = flux / (noise * fwhm) if noise > 0 and fwhm > 0 else float("-inf")
    return value if np.isfinite(value) else float("-inf")


def compute_stack_normalization(
    paths: Sequence[Path],
    *,
    filter_names: Sequence[str] | None = None,
    quality: Sequence[dict | None] | None = None,
    background: str = "offset",
    fwhm_weighting: bool = False,
    workers: int = NORMALIZATION_WORKERS,
    log: Callable[[str], None] = lambda _: None,
    detail: Callable[[str], None] = lambda _: None,
) -> list[dict[str, object]]:
    """Normalization and inverse-variance weight for each aligned frame.

    Each filter is scaled to its own best frame (alignment-time quality), and
    when several filters share one stack their references are chained to the
    largest group's. Weights are 1 / (scale x sky noise)^2, optionally times
    FWHM^-2, normalized so the best frame has weight 1.
    """
    paths = [Path(path) for path in paths]
    if not paths:
        return []
    filter_names = list(filter_names) if filter_names is not None else ["ALL"] * len(paths)
    quality = list(quality) if quality is not None else [None] * len(paths)
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(filter_names):
        groups.setdefault(str(name), []).append(index)
    group_reference = {name: max(indexes, key=lambda i: (_quality_score(quality[i]), -i))
                       for name, indexes in groups.items()}
    references = {name: prepare_stack_reference(read_fits(paths[index])[0], paths[index].name)
                  for name, index in group_reference.items()}
    group_of = {index: name for name, indexes in groups.items() for index in indexes}

    def measure(index: int) -> dict[str, object]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return measure_stack_frame(read_fits(paths[index])[0], references[group_of[index]], background)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as executor:
        results = list(executor.map(measure, range(len(paths))))
    primary = max(groups, key=lambda name: (len(groups[name]), name))
    for name, indexes in groups.items():
        reference_name = references[name].name
        if len(groups) > 1 and name != primary:
            link = measure_stack_frame(read_fits(paths[group_reference[name]])[0], references[primary], background)
            reference_name = references[primary].name
            detail(f"stack normalization: {name} reference {references[name].name} chained to "
                   f"{reference_name}: scale {link['scale']:.4f}, offset {link['background_offset']:+.1f} ADU")
            for index in indexes:
                result = results[index]
                result["scale"] = float(link["scale"]) * float(result["scale"])
                result["background_plane"] = [float(link["scale"]) * own + chained for own, chained
                                              in zip(result["background_plane"], link["background_plane"])]
                result["background_offset"] = result["background_plane"][0]
        elif len(groups) > 1:
            reference_name = references[primary].name
        for index in indexes:
            results[index]["normalization_reference"] = reference_name
    raw_weights = []
    for result in results:
        noise = float(result["scale"]) * float(result["sky_noise"]) if result["sky_noise"] is not None else float("nan")
        result["normalized_noise"] = noise if np.isfinite(noise) else None
        weight = 1.0 / noise ** 2 if np.isfinite(noise) and noise > 0 else float("nan")
        if fwhm_weighting and result.get("fwhm"):
            weight /= float(result["fwhm"]) ** 2
        raw_weights.append(weight)
    finite = [weight for weight in raw_weights if np.isfinite(weight) and weight > 0]
    best = max(finite) if finite else None
    for result, weight in zip(results, raw_weights):
        result["stack_weight"] = float(weight / best) if best and np.isfinite(weight) and weight > 0 else 1.0
    for path, result in zip(paths, results):
        detail(f"stack normalization {path.name}: scale {result['scale']:.4f} from {result['matched_stars']} star(s), "
               f"background {result['background_offset']:+.1f} ADU, sky noise "
               f"{result['sky_noise'] if result['sky_noise'] is None else round(float(result['sky_noise']), 2)}, "
               f"FWHM {result['fwhm'] if result['fwhm'] is None else round(float(result['fwhm']), 2)}, "
               f"weight {result['stack_weight']:.3f}")
    unscaled = sum(result["scale_method"] == "unscaled" and path.name != result["normalization_reference"]
                   for path, result in zip(paths, results))
    scales = [float(result["scale"]) for result in results]
    weights = [float(result["stack_weight"]) for result in results]
    log(f"Stack normalization ({background}{', FWHM-weighted' if fwhm_weighting else ''}): {len(paths)} frame(s), "
        f"reference {', '.join(sorted({str(r['normalization_reference']) for r in results}))}; "
        f"scale {min(scales):.3f}-{max(scales):.3f}, weight {min(weights):.3f}-{max(weights):.3f}"
        + (f"; WARNING: {unscaled} frame(s) had fewer than {NORMALIZATION_MIN_STARS} matched stars and keep scale 1"
           if unscaled else ""))
    return results
