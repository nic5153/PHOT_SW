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
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter
from scipy.spatial import cKDTree

from .fitsio import read_fits
from .native import native_core
from .variability import _looks_saturated, detect_stack_sources


HA_FILTER = "HA"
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
    "HA": HA_FILTER,
    "HALPHA": HA_FILTER,
    "HYDROGENALPHA": HA_FILTER,
}
# "Ha 7nm", "H-alpha 3nm", "Ha6.5nm": the bandwidth suffix names the same filter.
HA_PATTERN = re.compile(r"^H(?:A|ALPHA|YDROGENALPHA)\d*(?:NM)?$")


def normalize_filter_name(value: object | None) -> str:
    text = str(value or "").replace("α", "a").replace("Α", "A")
    text = re.sub(r"[^A-Za-z0-9]+", "", text).upper()
    if HA_PATTERN.match(text):
        return HA_FILTER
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
SYNTHETIC_NAMES = {"R": "red", "G": "green", "B": "blue"}
# Which colour channel the frames recorded under each filter name feed. A
# filter wheel whose slot names do not match the filters in it records green
# frames as "Red" (and so on); the frames' own headers stay as captured.
CHANNEL_MAPS = {
    "labelled": {},
    "swap_rg": {"R": "G", "G": "R"},
    "swap_gb": {"G": "B", "B": "G"},
    "swap_rb": {"R": "B", "B": "R"},
}
SKY_DISPLAY_LEVEL = 0.06


def _neutral_stretch(data: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Arcsinh stretch that maps the sky to the same display level in every channel.

    Levels come from ``reference`` when given, so Hα added to a channel shows
    as extra signal instead of being stretched away.
    """
    data = np.asarray(data, dtype=np.float64)
    valid = np.asarray(data if reference is None else reference, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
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
    """Fill one missing colour channel for a progress preview; never for science.

    "synthetic": the missing channel = L minus the other two (R = L - G - B,
    G = L - R - B, ...) after subtracting each channel's sky. A luminance
    filter passes roughly R + G + B, so with one camera and equal exposures
    the remainder approximates the missing filter; on the IC5146 stacks it
    was a stable ~51% of L for unsaturated stars. Without L and R, an Hα
    stack becomes the red channel (scaled so stars match their G flux, false
    colour); otherwise "bicolor": R = G, G = (G + B)/2.
    Returns the channels to display and a note describing what was done.
    """
    if fallback not in COLOR_FALLBACKS:
        raise ValueError(f"Unsupported color fallback: {fallback}")
    if all(channel in channel_stacks for channel in ("R", "G", "B")):
        return channel_stacks, "true color from R, G and B stacks"
    if fallback == "none":
        return channel_stacks, None
    missing = [channel for channel in ("R", "G", "B") if channel not in channel_stacks]
    if fallback == "synthetic" and "L" in channel_stacks and len(missing) == 1:
        name, others = missing[0], [channel for channel in ("R", "G", "B") if channel != missing[0]]
        completed = dict(channel_stacks)
        completed[name] = np.clip(_minus_sky(channel_stacks["L"]) - sum(_minus_sky(channel_stacks[c]) for c in others),
                                  0.0, None)
        return completed, (f"SYNTHETIC {SYNTHETIC_NAMES[name]} = L - {others[0]} - {others[1]} "
                           "(progress preview only, not true color)")
    if "R" in channel_stacks or not {"G", "B"} <= set(channel_stacks):
        return channel_stacks, None
    green, blue = _minus_sky(channel_stacks["G"]), _minus_sky(channel_stacks["B"])
    completed = dict(channel_stacks)
    if HA_FILTER in channel_stacks:
        ha = _minus_sky(channel_stacks[HA_FILTER])
        ratio, _ = star_flux_ratio(channel_stacks[HA_FILTER], channel_stacks["G"])
        if ratio is None:
            # No matched stars: match the bright ends instead.
            ratio = _bright_level(ha) / max(_bright_level(green), 1e-6)
        completed["R"] = ha / np.float32(ratio if ratio > 0 else 1.0)
        return completed, ("HA-AS-RED map R = Hα (stars scaled to their G flux), G = G, B = B "
                           "(false colour, progress preview only, not true color)")
    completed["R"], completed["G"], completed["B"] = green, 0.5 * (green + blue), blue
    return completed, "BICOLOR map R = G, G = (G + B) / 2, B = B (progress preview only, not true color)"


def color_mode(note: str | None) -> str | None:
    """Short colour-mode name for a complete_rgb_channels note (FITS COLORMOD uses it upper-cased)."""
    if not note:
        return None
    if note.startswith("true color"):
        return "true"
    for channel, word in SYNTHETIC_NAMES.items():
        if note.startswith(f"SYNTHETIC {word}"):
            return f"synthetic_{channel.lower()}"
    for marker, mode in (("HA-AS-RED", "ha_red"), ("BICOLOR", "bicolor")):
        if marker in note:
            return mode
    return None


def _clipped_sky(values: np.ndarray) -> tuple[float, float]:
    """Sky level and noise of an emission image: iteratively drop pixels above sky + 2.5 sigma."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    sky, sigma = float(np.median(values)), _robust_sigma(values)
    for _ in range(8):
        kept = values[np.abs(values - sky) <= 2.5 * max(sigma, 1e-9)]
        if kept.size < 0.2 * values.size:
            break
        updated, sigma = float(np.median(kept)), _robust_sigma(kept)
        if abs(updated - sky) <= 1e-3 * max(sigma, 1e-9):
            sky = updated
            break
        sky = updated
    return sky, sigma


def _bright_level(data: np.ndarray) -> float:
    values = np.asarray(data)[np.isfinite(data)]
    return float(np.percentile(values[:: max(1, values.size // 2_000_000)], 99.5)) if values.size else 0.0


def star_flux_ratio(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float | None, int]:
    """Median flux ratio numerator / denominator of isolated, unsaturated stars of the denominator image.

    Sparse fields fall back to every unsaturated source whose aperture is clear
    of its neighbours; the median keeps the stars' ratio as long as they
    outnumber nebular knots.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reference = prepare_stack_reference(denominator)
        if len(reference.stars) < NORMALIZATION_MIN_STARS:
            reference = prepare_stack_reference(denominator, isolated=False)
        if len(reference.stars) < NORMALIZATION_MIN_STARS:
            return None, 0
        measured = measure_stack_frame(numerator, reference)
    if not measured["matched_stars"] or not np.isfinite(measured["scale"]) or measured["scale"] <= 0:
        return None, 0
    return 1.0 / float(measured["scale"]), int(measured["matched_stars"])


# HDR: frames of one filter taken at very different exposures (short ones keep
# bright star cores and their colour unsaturated) are stacked separately and
# merged. Exposures within HDR_MIN_RATIO of each other share one stack.
HDR_MODES = ("auto", "off")
HDR_MIN_RATIO = 1.5
# Long-stack level, as a fraction of its brightest core above sky, over which
# pixels switch to the scaled short stack.
HDR_LEVEL_RAMP = (0.5, 0.8)
# Bright pixels where the long stack falls this far below the scaled short
# stack are saturated or non-linear even below the level ramp (flat-field
# division lowers the saturation plateau in vignetted corners).
HDR_DEFICIT_RAMP = (0.1, 0.25)
HDR_BRIGHT_SIGMA = 50.0


def exposure_clusters(exposures: Sequence[float | None], min_ratio: float = HDR_MIN_RATIO) -> list[float | None]:
    """Representative exposure for each frame: exposures within ``min_ratio`` of a cluster's shortest share it.

    Frames without an exposure join the longest cluster.
    """
    known = sorted({float(value) for value in exposures if value is not None and np.isfinite(value) and value > 0})
    clusters: list[list[float]] = []
    for value in known:
        if clusters and value <= clusters[-1][0] * min_ratio:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    label = {value: float(np.median(cluster)) for cluster in clusters for value in cluster}
    longest = float(np.median(clusters[-1])) if clusters else None
    return [label.get(float(value), longest) if value is not None and np.isfinite(value) and value > 0 else longest
            for value in exposures]


def _ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hdr_merge(
    long: np.ndarray,
    short: np.ndarray,
    long_exposure: float | None,
    short_exposure: float | None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Replace saturated and non-linear cores of the long stack with the scaled short stack.

    The short stack is put on the long one's scale by the median flux ratio of
    stars unsaturated in both (the exposure ratio when too few match), and its
    sky is matched to the long one's. Pixels switch smoothly to it where the
    long stack nears its brightest level, or where a bright core falls short of
    the scaled short stack. Everywhere else the long stack, with its better
    signal-to-noise, is kept unchanged. The result is in the long stack's units.
    """
    long = np.asarray(long, dtype=np.float32)
    short = np.asarray(short, dtype=np.float32)
    if long.shape != short.shape:
        raise ValueError("HDR stacks must be on the same aligned pixel grid")
    ratio, matched = star_flux_ratio(short, long)
    if ratio is not None and ratio > 0:
        scale, method = 1.0 / ratio, "stars"
    elif long_exposure and short_exposure:
        scale, method = float(long_exposure) / float(short_exposure), "exposure"
    else:
        scale, method = 1.0, "none"
    stride = max(1, long.size // 2_000_000)
    sky_long, noise_long = _clipped_sky(long.ravel()[::stride])
    sky_short, noise_short = _clipped_sky(short.ravel()[::stride])
    scaled = ((short - np.float32(sky_short)) * np.float32(scale) + np.float32(sky_long)).astype(np.float32)
    filled = np.where(np.isfinite(long), long, np.float32(sky_long))
    peak = float(np.max(median_filter(filled, size=3)))
    span = max(peak - sky_long, 1e-6)
    weight = _ramp((filled - sky_long) / span, *HDR_LEVEL_RAMP)
    scaled_signal = np.where(np.isfinite(scaled), scaled - np.float32(sky_long), 0.0)
    bright = scaled_signal > HDR_BRIGHT_SIGMA * max(noise_short * scale, noise_long, 1e-6)
    deficit = np.where(bright, 1.0 - (filled - sky_long) / np.maximum(scaled_signal, 1e-6), 0.0)
    weight = np.maximum(weight, _ramp(deficit, *HDR_DEFICIT_RAMP))
    # Grow by a pixel and soften, so cores and their rims switch together.
    weight = np.clip(gaussian_filter(maximum_filter(weight, size=3), 1.0), 0.0, 1.0).astype(np.float32)
    weight[~np.isfinite(scaled)] = 0.0
    merged = (1.0 - weight) * long + weight * np.where(np.isfinite(scaled), scaled, 0.0)
    merged = np.where(np.isfinite(long), merged, np.nan).astype(np.float32)
    replaced = int(np.count_nonzero(weight > 0.5))
    return merged, {
        "long_exposure": long_exposure,
        "short_exposure": short_exposure,
        "scale": float(scale),
        "scale_method": method,
        "matched_stars": matched,
        "exposure_ratio": (float(long_exposure) / float(short_exposure)) if long_exposure and short_exposure else None,
        "long_peak": peak,
        "replaced_pixels": replaced,
    }


def hdr_combine(stacks: Sequence[tuple[float | None, np.ndarray]]) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Merge stacks of one filter from shortest to longest exposure; the result is in the longest one's units."""
    ordered = sorted(stacks, key=lambda item: item[0] or 0.0)
    exposure, merged = ordered[0]
    steps = []
    for longer_exposure, longer in ordered[1:]:
        merged, info = hdr_merge(longer, merged, longer_exposure, exposure)
        steps.append(info)
        exposure = longer_exposure
    return merged, steps


SATURATION_FRACTION = 0.85


def saturated_mask(stack: np.ndarray, plateau: float | None = None) -> np.ndarray:
    """Pixels at the saturation plateau (85% of ``plateau``, by default the stack's own brightest level)."""
    filled = np.where(np.isfinite(stack), stack, -np.inf)
    if plateau is None:
        plateau = float(np.max(median_filter(np.where(np.isfinite(stack), stack, 0.0), size=3)))
    mask = filled >= SATURATION_FRACTION * plateau
    return maximum_filter(mask, size=3)   # resampling smears plateau edges by a pixel


def repair_saturated_colour(
    channels: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    names: Sequence[str] = ("R", "G", "B"),
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Restore the colour of star cores that are clipped in some channel, from the star's own wings.

    A core saturated in one channel but not the others (a red star clipped in
    R) renders in the wrong hue: green or blue instead of orange. For each
    clipped region the colour of the unsaturated ring around it gives ratios
    rho_c (sky subtracted, G = 1). Every channel then implies a core brightness
    b = v_c / rho_c (exact where unsaturated, a lower bound where clipped); the
    largest b fills the clipped channels as rho_c x b, never lowering a value.
    Estimates, for display; the per-filter stacks are left unchanged.
    """
    from scipy.ndimage import binary_dilation, find_objects, label
    names = [name for name in names if name in channels and name in masks]
    if len(names) < 2:
        return channels, {"repaired": 0}
    planes = {name: np.asarray(channels[name], dtype=np.float32).copy() for name in names}
    clipped = {name: np.asarray(masks[name], dtype=bool) for name in names}
    union = np.any([clipped[name] for name in names], axis=0)
    skies = {name: _clipped_sky(planes[name][np.isfinite(planes[name])][::7])[0] for name in names}
    reference = "G" if "G" in names else names[0]
    labels, count = label(union)
    repaired = 0
    height, width = union.shape
    for index, box in enumerate(find_objects(labels), start=1):
        if box is None:
            continue
        size = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        margin = int(max(6, 1.5 * size))
        y0, y1 = max(0, box[0].start - margin), min(height, box[0].stop + margin)
        x0, x1 = max(0, box[1].start - margin), min(width, box[1].stop + margin)
        region = labels[y0:y1, x0:x1] == index
        inner = binary_dilation(region, iterations=2)
        ring = binary_dilation(region, iterations=max(4, size // 2 + 4)) & ~inner & ~union[y0:y1, x0:x1]
        values = {name: planes[name][y0:y1, x0:x1] - np.float32(skies[name]) for name in names}
        ring &= np.all([np.isfinite(values[name]) for name in names], axis=0)
        if ring.sum() < 8:
            continue
        totals = {name: float(np.sum(values[name][ring])) for name in names}
        if totals[reference] <= 0 or any(total <= 0 for total in totals.values()):
            continue
        rho = {name: totals[name] / totals[reference] for name in names}
        core = region
        brightness = np.max([values[name][core] / rho[name] for name in names], axis=0)
        changed = False
        for name in names:
            clip = clipped[name][y0:y1, x0:x1][core]
            if not clip.any():
                continue
            target = values[name][core]
            restored = np.where(clip, np.maximum(target, rho[name] * brightness), target)
            if np.any(restored > target):
                changed = True
            view = planes[name][y0:y1, x0:x1]
            view[core] = restored + np.float32(skies[name])
        repaired += int(changed)
    result = dict(channels)
    result.update(planes)
    return result, {"repaired": repaired, "regions": int(count)}


# Hα blended into a colour image (HaRGB / HaLRGB). Strength 1 adds the
# continuum-subtracted line once more to red, which already contains it; the
# colour viewer adjusts it live, 0 shows plain RGB.
HA_STRENGTH = 1.0
HA_MAX_STRENGTH = 5.0
# Hβ (486 nm, in the B filter) accompanies Hα in the fixed Balmer ratio: case B
# recombination gives I(Hα)/I(Hβ) = 2.86 in energy, i.e. 0.26 Hβ photons per
# Hα photon. Adding that share of the boosted line to blue keeps HII regions
# their natural pink-red instead of a flat pure red; 0 boosts red only.
HB_PHOTON_RATIO = 0.26
HA_STAR_MASK_SIGMA = 8.0


def _star_mask(continuum: np.ndarray, ha: np.ndarray, ratio: float) -> tuple[np.ndarray, int]:
    """Soft mask (0..1) over stars, whose continuum subtraction leaves rings and holes.

    Compact sources in the continuum image count as stars only when their Hα /
    continuum flux ratio is that of the stars (within a factor 2), so knots
    and filaments of real Hα emission are never masked. The disc grows with
    the star's flux, covering the wider wings and halos of bright stars.
    """
    finite = np.isfinite(continuum)
    filled = np.where(finite, continuum, np.float32(np.nanmedian(continuum[::7, ::7])))
    detection = filled - gaussian_filter(filled, 12.0)
    sources = detect_stack_sources(detection, limit=5000, threshold_sigma=HA_STAR_MASK_SIGMA, minimum_separation=5)
    mask = np.zeros(continuum.shape, dtype=np.float32)
    if not sources:
        return mask, 0
    positions = np.asarray([(source["x"], source["y"]) for source in sources], dtype=np.float64)
    fwhm = _median_fwhm(filled, positions) or 3.0
    radii = (max(2.0, 1.5 * fwhm), max(2.0, 1.5 * fwhm) + 3.0, max(2.0, 1.5 * fwhm) + 8.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        flux_c = _aperture_fluxes(filled, positions, radii)
        flux_ha = _aperture_fluxes(np.where(np.isfinite(ha), ha, 0.0).astype(np.float32), positions, radii)
    stellar = np.isfinite(flux_c) & (flux_c > 0) & np.isfinite(flux_ha)
    stellar &= np.abs(np.log(np.maximum(flux_ha, 1e-9 * flux_c) / (ratio * np.where(flux_c > 0, flux_c, 1.0)))) < np.log(2.0)
    # A star saturated in the continuum has its flux underestimated there, so
    # its ratio looks like emission; mask it anyway.
    plateau = float(np.max(median_filter(filled, size=3)))
    peaks = np.asarray([filled[int(round(y)), int(round(x))] for x, y in positions])
    stellar |= np.isfinite(flux_c) & (flux_c > 0) & (peaks >= 0.8 * plateau)
    if not stellar.any():
        return mask, 0
    typical = float(np.median(flux_c[stellar]))
    height, width = continuum.shape
    for (x, y), flux in zip(positions[stellar], flux_c[stellar]):
        radius = float(np.clip(1.5 * fwhm * (flux / typical) ** 0.25, 1.5 * fwhm, 8.0 * fwhm))
        x0, x1 = max(0, int(x - radius - 1)), min(width, int(x + radius + 2))
        y0, y1 = max(0, int(y - radius - 1)), min(height, int(y + radius + 2))
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2))
    return np.clip(gaussian_filter(mask, 0.5 * fwhm), 0.0, 1.0).astype(np.float32), int(stellar.sum())


def hydrogen_alpha_line(
    channel_stacks: dict[str, np.ndarray],
    exposures: dict[str, float | None],
    red_units: str = "R",
    balmer: float = HB_PHOTON_RATIO,
) -> dict[str, object] | None:
    """Continuum-subtracted Hα emission in the red channel's ADU, for HaRGB / HaLRGB.

    The Hα filter passes the line plus a narrow slice of continuum. Stars are
    almost pure continuum, so their flux ratio k = Hα / C (C = R, else L) scales
    the broadband image to the continuum Hα sees: line = Hα - k C, after each
    image's sky gradient is removed. C itself contains the line, so the result is
    divided by 1 - k t_C / t_Hα. With one camera a line photon gives the same ADU
    per second in either filter, so the line in red ADU is line x t_red / t_Hα
    (``red_units`` is "R", or "L" when red was synthesised from luminance).
    Stars are masked out of the line (their subtraction leaves rings where the
    two stacks' seeing differs) and remaining negative residuals are clipped at
    -3 sigma. ``blue_scale`` converts the line to the Hβ it implies in blue ADU
    (``balmer`` photons per Hα photon x t_B / t_red).
    """
    if HA_FILTER not in channel_stacks:
        return None
    continuum = "R" if "R" in channel_stacks else "L" if "L" in channel_stacks else None
    ha = flatten_background(channel_stacks[HA_FILTER])
    ratio, matched = star_flux_ratio(channel_stacks[HA_FILTER], channel_stacks[continuum]) if continuum else (None, 0)

    def seconds(name: str | None) -> float | None:
        value = exposures.get(name) if name else None
        return float(value) if value is not None and np.isfinite(value) and value > 0 else None

    t_ha, t_red, t_continuum = seconds(HA_FILTER), seconds(red_units), seconds(continuum)
    line = ha if ratio is None else ha - np.float32(ratio) * flatten_background(channel_stacks[continuum])
    line_fraction = ratio * t_continuum / t_ha if ratio is not None and t_continuum and t_ha else None
    if line_fraction is not None and 0.0 < line_fraction < 0.8:
        line = line / np.float32(1.0 - line_fraction)
    red_scale = t_red / t_ha if t_red and t_ha else 1.0
    line = np.asarray(line * np.float32(red_scale), dtype=np.float32)
    finite = np.isfinite(line)
    sky, sigma = _clipped_sky(line[finite][:: max(1, int(finite.sum()) // 2_000_000)]) if finite.any() else (0.0, 0.0)
    # Emission-free sky must add nothing to red, or the background takes a tint.
    line = line - np.float32(sky)
    masked_stars = 0
    if ratio is not None:
        mask, masked_stars = _star_mask(channel_stacks[continuum], channel_stacks[HA_FILTER], ratio)
        line = line * (1.0 - mask)
    if np.isfinite(sigma) and sigma > 0:
        line = np.where(finite, np.maximum(line, np.float32(-3.0 * sigma)), np.nan).astype(np.float32)
    luminance_scale = None
    if "L" in channel_stacks:
        t_l = seconds("L")
        luminance_scale = t_l / t_red if t_l and t_red else 1.0
    blue_scale = None
    if "B" in channel_stacks and balmer > 0:
        t_b = seconds("B")
        blue_scale = float(balmer) * (t_b / t_red if t_b and t_red else 1.0)
    return {
        "line": line,
        "continuum": continuum,
        "continuum_ratio": ratio,
        "matched_stars": matched,
        "masked_stars": masked_stars,
        "line_in_continuum": line_fraction,
        "red_units": red_units,
        "red_scale": float(red_scale),
        "luminance_scale": luminance_scale,
        "blue_scale": blue_scale,
        "balmer": float(balmer),
        "exposure_scaled": bool(t_red and t_ha),
    }


def write_lrgb_preview(
    channel_stacks: dict[str, np.ndarray],
    path: Path,
    ha: dict[str, object] | None = None,
    ha_strength: float = HA_STRENGTH,
) -> tuple[Path | None, np.ndarray | None]:
    """Write an RGB preview, optionally modulated by a luminance channel.

    ``ha`` (from hydrogen_alpha_line) adds ``ha_strength`` x the Hα line to red
    and luminance, stretched with the plain channels' levels.
    """
    if not all(channel in channel_stacks for channel in ("R", "G", "B")):
        return None, None
    # Remove each channel's sky gradient, then stretch every channel from its
    # own sky level so the background comes out neutral; display only, the
    # FITS channel stacks are unchanged.
    flat = {channel: flatten_background(channel_stacks[channel]) for channel in ("R", "G", "B")}
    line = np.asarray(ha["line"], dtype=np.float32) * np.float32(ha_strength) if ha and ha_strength > 0 else None
    red = _neutral_stretch(flat["R"] + line, reference=flat["R"]) if line is not None else _neutral_stretch(flat["R"])
    blue_scale = (ha.get("blue_scale") or 0.0) if line is not None else 0.0
    blue = (_neutral_stretch(flat["B"] + np.float32(blue_scale) * line, reference=flat["B"]) if blue_scale
            else _neutral_stretch(flat["B"]))
    rgb = np.stack([red, _neutral_stretch(flat["G"]), blue], axis=-1)
    covered = np.all([np.isfinite(channel_stacks[channel]) for channel in channel_stacks], axis=0)
    if "L" in channel_stacks:
        flat_l = flatten_background(channel_stacks["L"])
        if line is not None:
            luminance = _neutral_stretch(flat_l + np.float32(ha.get("luminance_scale") or 1.0) * line, reference=flat_l)
        else:
            luminance = _neutral_stretch(flat_l)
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
BACKGROUND_MODELS = ("offset", "plane", "quadratic")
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
                            max_stars: int = NORMALIZATION_STARS, isolated: bool = True) -> StackReference:
    """Detect isolated, unsaturated stars and keep their reference fluxes.

    ``isolated=False`` only requires that apertures do not overlap, for sparse
    fields where few stars are clear of their neighbours' annuli.
    """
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
    min_separation = outer + radius if isolated else 2.0 * radius
    for (x, y), separation in zip(positions, nearest):
        if (separation <= min_separation or x < outer or y < outer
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


BACKGROUND_TERMS = {"offset": 1, "plane": 3, "quadratic": 6}


def background_terms(u, v, count: int) -> list:
    """Terms of the frame-background surface: 1, u, v, u^2, uv, v^2 (u, v in image widths from the centre)."""
    return [np.ones_like(u) if hasattr(u, "shape") else 1.0, u, v, u * u, u * v, v * v][:count]


def evaluate_background(coefficients, u, v):
    """Background surface of stored coefficients (any length up to 6: offset, plane or quadratic)."""
    values = [float(value) for value in coefficients]
    terms = background_terms(u, v, len(values))
    return sum(value * term for value, term in zip(values, terms))


def _fit_background(difference: np.ndarray, shape: tuple[int, int], model: str) -> tuple[float, ...]:
    """Robust constant, plane or quadratic surface over block centres (u, v in image widths from the centre).

    Returns six coefficients (a, b, c, d, e, f) of a + b u + c v + d u^2 + e uv + f v^2;
    the terms a model does not use are zero.
    """
    rows, columns = np.indices(difference.shape)
    height, width = shape
    u = ((columns + 0.5) * NOISE_BLOCK - 0.5 - (width - 1) / 2) / width
    v = ((rows + 0.5) * NOISE_BLOCK - 0.5 - (height - 1) / 2) / height
    valid = np.isfinite(difference)
    count = BACKGROUND_TERMS[model]
    if valid.sum() < 3:
        return (0.0,) * 6
    keep = valid
    coefficients = np.zeros(count)
    for _ in range(6):
        if count > 1 and keep.sum() >= 4 * count:
            design = np.column_stack(background_terms(u[keep], v[keep], count))
            coefficients = np.linalg.lstsq(design, difference[keep].astype(np.float64), rcond=None)[0]
        else:
            coefficients = np.asarray([float(np.median(difference[keep]))] + [0.0] * (count - 1))
        residual = difference - evaluate_background(coefficients, u, v)
        center, sigma = float(np.median(residual[keep])), _robust_sigma(residual[keep])
        updated = valid & (np.abs(residual - center) <= 3.0 * max(sigma, 1e-6))
        if updated.sum() < 3 or np.array_equal(updated, keep):
            break
        keep = updated
    return tuple(float(value) for value in coefficients) + (0.0,) * (6 - count)


def measure_stack_frame(data: np.ndarray, reference: StackReference, background: str = "offset") -> dict[str, object]:
    """Scale, background model, sky noise and FWHM of one aligned frame vs the reference."""
    if background not in BACKGROUND_MODELS:
        raise ValueError(f"Unsupported background model: {background}")
    data = np.asarray(data, dtype=np.float32)
    if data.shape != reference.shape:
        raise ValueError("Frame and stack reference dimensions do not match")
    blocks = _block_means(data)
    scale, matched, scatter = 1.0, 0, None
    star_ratios = None
    if len(reference.stars) >= NORMALIZATION_MIN_STARS:
        fluxes = _aperture_fluxes(data, reference.stars, reference.radii)
        good = np.isfinite(fluxes) & (fluxes > 0)
        if good.sum() >= NORMALIZATION_MIN_STARS:
            log_ratio = np.log(reference.fluxes[good] / fluxes[good])
            center, sigma = float(np.median(log_ratio)), _robust_sigma(log_ratio)
            keep = np.abs(log_ratio - center) <= 3.0 * max(sigma, 1e-4)
            scale, matched, scatter = float(np.exp(np.median(log_ratio[keep]))), int(keep.sum()), sigma
            # Each reference star's ratio: a frame taken through another filter
            # changes them by each star's colour (see settings_mismatches).
            star_ratios = np.full(len(reference.stars), np.nan)
            star_ratios[good] = log_ratio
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
        "star_log_ratios": star_ratios,
    }


# A frame whose stars' brightness ratios to the reference spread this much more
# than its group's (ln units), or that is this much brighter than the group,
# was not taken with the group's filter or exposure.
MISMATCH_COLOUR_FACTOR = 4.0
MISMATCH_COLOUR_MIN = 0.06
MISMATCH_BRIGHTER = 1.6


def settings_mismatches(normalization: Sequence[dict | None],
                        modes: Sequence[object] | None = None) -> dict[int, str]:
    """Frames of one filter and exposure group that were taken with other settings, with the reason.

    Cameras and filter wheels sometimes deliver the first frame after a change
    with the previous filter or exposure. Another filter changes each star's
    brightness by its own colour, so the per-star ratios to the reference
    scatter about the group's typical pattern; a longer exposure makes the
    whole frame brighter than any change in transparency can. The group's own
    typical pattern is used, so a reference frame that is itself one of these
    does not hide them.

    ``modes`` gives each frame's camera mode (HCG/LCG...; None when the run
    has one). Frames of another conversion gain differ in ADU scale by design,
    so the brightness test compares each frame with its own mode only. The
    colour test removes each frame's overall scale and stays across modes.
    """
    vectors = [entry.get("star_log_ratios") if entry else None for entry in normalization]
    usable = [index for index, vector in enumerate(vectors) if vector is not None]
    reasons: dict[int, str] = {}
    if len(usable) >= 5:
        matrix = np.asarray([vectors[index] for index in usable], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            typical_pattern = np.nanmedian(matrix, axis=0)
        spreads = {}
        for index in usable:
            deviation = vectors[index] - typical_pattern
            deviation = deviation[np.isfinite(deviation)]
            if deviation.size >= NORMALIZATION_MIN_STARS:
                spreads[index] = _robust_sigma(deviation - np.median(deviation))
        if spreads:
            typical = float(np.median(list(spreads.values())))
            for index, spread in spreads.items():
                if spread > max(MISMATCH_COLOUR_FACTOR * typical, MISMATCH_COLOUR_MIN):
                    reasons[index] = (f"its stars' colours do not match the rest of its filter (scatter {spread:.2f} "
                                      f"against {typical:.2f}): taken through another filter")
    scales = [float(entry["scale"]) if entry and entry.get("matched_stars") else None for entry in normalization]
    modes = list(modes) if modes is not None else [None] * len(scales)
    for mode in dict.fromkeys(modes):
        members = [index for index in range(len(scales)) if modes[index] == mode]
        known = [scales[index] for index in members if scales[index]]
        if len(known) < 5:
            continue
        typical_scale = float(np.median(known))
        for index in members:
            value = scales[index]
            if value and value * MISMATCH_BRIGHTER < typical_scale and index not in reasons:
                reasons[index] = (f"{typical_scale / value:.1f}x brighter than the rest of its group"
                                  + (f" (camera mode {mode})" if mode else "") + ": a longer exposure than recorded")
    return reasons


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
