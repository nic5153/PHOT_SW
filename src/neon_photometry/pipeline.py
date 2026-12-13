from __future__ import annotations

import csv
import json
import re
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from . import star_detection
from .archive import sync_tree_to_archive
from .archives import RAW_EXTRACTION_DIR, extracted_inputs, is_member_path
from .archives import resolve as resolve_archive_path
from .alignment import ALIGNMENT_VERSION, FrameAlignment, apply_alignment, estimate_alignment, prepare_translation_reference
from .calibration import (
    calibrate_light,
    create_master_bias,
    create_master_dark,
    create_master_flat,
    validate_calibration_metadata,
    verbose_logger,
)
from .diagnostics import create_frame_diagnostic, create_light_curve_summary
from .fitsio import (
    barycentric_julian_dates,
    computed_airmass,
    header_has_wcs,
    header_has_wcs_hint,
    header_pointing,
    observation_jd,
    observation_site,
    pixel_sky_position,
    raw_aperture_peaks,
    read_fits,
    write_fits,
)
from .imaging import infer_filter_name
from .models import PhotometryMeasurement, PipelineConfig, StarPosition
from .native import native_core
from .photometry import (
    NoiseModel,
    StarMeasurement,
    aperture_flux_error,
    aperture_peak,
    aperture_photometry,
    frame_psf,
    measure_star,
    psf_fit,
    psf_photometry,
    ratio_error,
)
from .psf import PsfShape, empirical_psf, find_blend, fit_group, frame_psf_shape
from .noise_diagnostics import comparison_noise_report
from .quality_ai import quality_predictions
from .wcs_solver import ensure_wcs, propagate_celestial_wcs


Log = Callable[[str], None]
Progress = Callable[[float], None]
DiagnosticInput = tuple[str, Path | None, np.ndarray | None]


def _detector_stars(stars, header, shape):
    transform = FrameAlignment.from_header(header)
    return [StarPosition(star.label, *transform.detector_position(star.x, star.y, shape)) for star in stars]


def _archive_photometry_if_configured(
    config: PipelineConfig,
    result: dict[str, object],
    log: Log,
) -> dict[str, object]:
    if not config.archive_on_complete or config.archive_dir is None:
        return result
    source_dir = config.staging_root or config.output_dir
    result["archive_summary"] = sync_tree_to_archive(source_dir, config.archive_dir, log=log)
    return result


def _ratio(numerator: float, denominator: float | None) -> float | None:
    if (
        denominator is None
        or not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or abs(denominator) < 1e-12
    ):
        return None
    return float(numerator / denominator)


def _robust_sigma(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1e-6
    center = float(np.median(finite))
    return max(float(1.4826 * np.median(np.abs(finite - center))), 1e-6)


NEAR_SNAP_RADIUS = 3.5


def _snap_to_local_source(
    data: np.ndarray,
    star: StarPosition,
    search_radius: int = 18,
    edge_margin: int = 16,
    minimum_snr: float = 5.0,
) -> StarPosition:
    image = np.asarray(data, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError("Photometry source locking requires a two-dimensional image")
    height, width = image.shape
    requested_x, requested_y = float(star.x), float(star.y)
    if (
        not np.isfinite(requested_x)
        or not np.isfinite(requested_y)
        or requested_x < 0
        or requested_x >= width
        or requested_y < 0
        or requested_y >= height
    ):
        raise ValueError(f"{star.label} coordinate lies outside the aligned frame")
    if (
        requested_x < edge_margin
        or requested_x >= width - edge_margin
        or requested_y < edge_margin
        or requested_y >= height - edge_margin
    ):
        raise ValueError(f"{star.label} coordinate is too close to the frame edge")
    center_x, center_y = int(round(requested_x)), int(round(requested_y))
    left, right = max(0, center_x - search_radius), min(width, center_x + search_radius + 1)
    top, bottom = max(0, center_y - search_radius), min(height, center_y + search_radius + 1)
    patch = image[top:bottom, left:right]
    finite = patch[np.isfinite(patch)]
    if finite.size == 0:
        raise ValueError(f"No finite pixels found near {star.label}")
    background = float(np.median(finite))
    sigma = _robust_sigma(finite)
    search = np.where(np.isfinite(patch), patch, -np.inf)
    # A source right at the requested position wins over a brighter one
    # further out, so a faint star picked by RA/Dec or in the zoom view is
    # not swapped for its bright neighbour in a crowded field.
    yy, xx = np.indices(search.shape)
    close = np.hypot(xx + left - requested_x, yy + top - requested_y) <= NEAR_SNAP_RADIUS
    near = np.where(close, search, -np.inf)
    near_y, near_x = np.unravel_index(np.argmax(near), near.shape)
    near_peak = float(near[near_y, near_x])
    # Only a real local maximum, not the rising wing of a brighter star.
    window = search[max(0, near_y - 1):near_y + 2, max(0, near_x - 1):near_x + 2]
    if near_peak - background >= minimum_snr * sigma and near_peak >= float(np.max(window)):
        search = near
    peak_y_local, peak_x_local = np.unravel_index(np.argmax(search), search.shape)
    peak = float(search[peak_y_local, peak_x_local])
    if peak - background < minimum_snr * sigma:
        raise ValueError(f"No reliable source found near {star.label}")
    peak_x, peak_y = left + int(peak_x_local), top + int(peak_y_local)
    centroid_left, centroid_right = max(0, peak_x - 4), min(width, peak_x + 5)
    centroid_top, centroid_bottom = max(0, peak_y - 4), min(height, peak_y + 5)
    centroid_patch = image[centroid_top:centroid_bottom, centroid_left:centroid_right]
    centroid_background = float(np.nanmedian(centroid_patch))
    weights = np.clip(
        np.nan_to_num(centroid_patch, nan=centroid_background) - centroid_background,
        0.0,
        None,
    )
    if float(np.sum(weights)) <= 0:
        snapped_x, snapped_y = float(peak_x), float(peak_y)
    else:
        yy, xx = np.indices(weights.shape)
        snapped_x = centroid_left + float(np.sum(xx * weights) / np.sum(weights))
        snapped_y = centroid_top + float(np.sum(yy * weights) / np.sum(weights))
    if (
        snapped_x < edge_margin
        or snapped_x >= width - edge_margin
        or snapped_y < edge_margin
        or snapped_y >= height - edge_margin
    ):
        raise ValueError(f"{star.label} locked source is too close to the frame edge")
    return StarPosition(star.label, snapped_x, snapped_y)


def _resolve_photometry_sources(
    data: np.ndarray,
    targets: list[StarPosition],
    comparisons: list[StarPosition],
    log: Log,
) -> tuple[list[StarPosition], list[StarPosition]]:
    resolved_targets = [_snap_to_local_source(data, target) for target in targets]
    for target in resolved_targets:
        log(f"Locked target {target.label}: x={target.x:.2f}, y={target.y:.2f}")
    resolved_comparisons: list[StarPosition] = []
    for star in comparisons:
        try:
            resolved = _snap_to_local_source(data, star)
        except ValueError as exc:
            log(f"Skipping comparison {star.label}: {exc}")
            continue
        resolved_comparisons.append(resolved)
    return resolved_targets, resolved_comparisons


# Half-size of the single-star Moffat stamp (photometry.psf_fit default).
STAMP_RADIUS = 9
# Isolated field stars near the target that define each frame's PSF.
PSF_STAR_COUNT = 25


def _stack_psf_shape(
    residual: np.ndarray,
    detections: star_detection.StarList,
    near: StarPosition,
) -> tuple[PsfShape | None, list[StarPosition]]:
    """Median Moffat shape of isolated stars around ``near`` (the PSF varies
    across the field), and those stars."""
    if not len(detections):
        return None, []
    xy = detections.xy
    order = np.argsort(np.hypot(xy[:, 0] - near.x, xy[:, 1] - near.y))
    tree = cKDTree(xy)
    # Skip the very brightest (often saturated) and anything with a neighbour
    # above 5% of its flux inside the fit stamp.
    bright_cut = np.percentile(detections.flux, 98) if len(xy) > 50 else np.inf
    fits, used = [], []
    for index in order:
        if detections.flux[index] >= bright_cut:
            continue
        close = [k for k in tree.query_ball_point(xy[index], 15.0) if k != index]
        if any(detections.flux[k] > 0.05 * detections.flux[index] for k in close):
            continue
        star = StarPosition(f"psf{len(used) + 1}", *xy[index])
        fitted = psf_fit(residual, star)
        if fitted is not None and 1.0 < fitted.fwhm < 20.0:
            fits.append(fitted)
            used.append(star)
        if len(fits) >= PSF_STAR_COUNT:
            break
    return frame_psf_shape(fits), used


@dataclass
class _Blends:
    """Neighbours whose light overlaps each measured star (source-lock coordinates)."""
    neighbours: dict[str, list[StarPosition]]
    # Stars clean enough (no neighbour above 5% inside the Moffat stamp) to
    # define a frame's PSF shape; None means "stars without neighbours".
    shape_stars: set[str] | None = None
    summary: dict[str, list[dict[str, float]]] | None = None
    # Isolated field stars near the target that also define each frame's PSF.
    psf_stars: list[StarPosition] = field(default_factory=list)


def _blend_map(
    image: np.ndarray,
    targets: list[StarPosition],
    comparisons: list[StarPosition],
    log: Log,
) -> tuple[list[StarPosition], list[StarPosition], _Blends]:
    """Neighbours whose light overlaps each measured star, found on the source-lock image.

    Blended stars are re-centred by a joint PSF fit (a centroid is pulled
    toward the companion). Returns the targets, comparisons and the blends,
    all in source-lock coordinates.
    """
    sky, noise_map = star_detection.background(np.asarray(image, dtype=np.float32))
    residual = np.asarray(image, dtype=np.float64) - sky
    detections = star_detection.find_stars(residual, noise=noise_map, fwhm=3.0, threshold=5.0, max_stars=20000)
    shape, psf_stars = (_stack_psf_shape(residual, detections, (targets or comparisons)[0])
                        if (targets or comparisons) else (None, []))
    if shape is None:
        log("WARNING: blend check skipped: no isolated star gave a PSF shape on the source-lock image")
        return targets, comparisons, _Blends({})
    # Without the correction table, PSF asymmetry would be taken for companions.
    shape = empirical_psf(residual, [(star.x, star.y) for star in psf_stars], shape)
    correction = (f", with an empirical correction (peak {np.max(np.abs(shape.residual)):.0%} of the Moffat peak)"
                  if shape.residual is not None else "")
    log(f"Blend check: source-lock PSF FWHM {shape.fwhm:.2f} px from {shape.stars} isolated star(s){correction}")
    neighbours: dict[str, list[StarPosition]] = {}
    summary: dict[str, list[dict[str, float]]] = {}
    shape_stars: set[str] = set()

    def check(star: StarPosition, role: str) -> StarPosition:
        distance = np.hypot(detections.x - star.x, detections.y - star.y)
        near = distance <= max(2.0 * shape.fwhm, 6.0) + 3.0 * shape.fwhm
        hints = np.column_stack([detections.xy[near], detections.flux[near]])
        iy, ix = int(round(star.y)), int(round(star.x))
        noise = float(noise_map[min(max(iy, 0), noise_map.shape[0] - 1), min(max(ix, 0), noise_map.shape[1] - 1)])
        (x, y), found, ratios = find_blend(residual, star.x, star.y, shape, noise=noise, hints=hints)
        distances = [float(np.hypot(nx - x, ny - y)) for nx, ny in found]
        if all(d > STAMP_RADIUS + 1 or ratio < 0.05 for d, ratio in zip(distances, ratios)):
            shape_stars.add(star.label)
        if not found:
            return star
        neighbours[star.label] = [StarPosition(f"{star.label}#n{k + 1}", nx, ny) for k, (nx, ny) in enumerate(found)]
        summary[star.label] = [{"x": nx, "y": ny, "distance_px": d, "flux_ratio": ratio}
                               for (nx, ny), d, ratio in zip(found, distances, ratios)]
        parts = ", ".join(f"{d:.1f} px ({ratio:.0%} of its flux)"
                          for d, ratio in sorted(zip(distances, ratios)))
        moved = np.hypot(x - star.x, y - star.y)
        log(f"Blend check: {role} {star.label} has {len(found)} neighbour(s): {parts}; "
            f"PSF fluxes fit them together. Position refined by {moved:.2f} px")
        if role == "comparison" and max(ratios) >= 0.1:
            log(f"WARNING: comparison {star.label} is blended (>=10% neighbour light); "
                "an isolated comparison is better")
        return StarPosition(star.label, x, y)

    targets = [check(star, "target") for star in targets]
    comparisons = [check(star, "comparison") for star in comparisons]
    if not neighbours:
        log("Blend check: no measured star has a neighbour above 1% of its flux")
    return targets, comparisons, _Blends(neighbours, shape_stars, summary, psf_stars)


def _frame_neighbours(neighbours: dict[str, list[StarPosition]], header, shape) -> dict[str, list[StarPosition]]:
    return {label: _detector_stars(group, header, shape) for label, group in neighbours.items()}


DEFAULT_SATURATION_ADU = 65000.0
SATURATION_LOG_LIMIT = 5
# Header GAIN is usually the camera's gain *setting* (APT/NINA write e.g.
# 100); only small values can plausibly be electrons per ADU.
MAX_HEADER_GAIN_E_PER_ADU = 20.0


def _finite_or_none(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


class _RunNotes:
    """One-time photometry warnings, saturation counts and noise checks."""

    def __init__(self, log: Log) -> None:
        self.log = log
        self._seen: set[object] = set()
        self.target_saturated: dict[str, int] = {}
        self.comparison_excluded: dict[str, int] = {}
        self.sky_noise_ratios: list[float] = []
        self.sky_limited_gains: list[float] = []

    def once(self, key: object, message: str) -> None:
        if key not in self._seen:
            self._seen.add(key)
            self.log(message)

    def saturated(self, frame_name: str, label: str, role: str, peak: float, level: float) -> None:
        counts = self.target_saturated if role == "target" else self.comparison_excluded
        counts[label] = counts.get(label, 0) + 1
        if counts[label] <= SATURATION_LOG_LIMIT:
            action = "flagged" if role == "target" else "excluded from this frame's comparison ensemble"
            self.log(f"WARNING: {frame_name}: {role} {label} aperture peak {peak:.0f} ADU >= "
                     f"saturation level {level:.0f} ADU; {action}")
        elif counts[label] == SATURATION_LOG_LIMIT + 1:
            self.log(f"WARNING: further saturation messages for {label} suppressed; see the saturation summary")

    def record_sky_noise(self, measurements: list[StarMeasurement], noise: NoiseModel) -> None:
        for item in measurements:
            if not (np.isfinite(item.sky_sigma) and item.sky_sigma > 0 and np.isfinite(item.background)):
                continue
            self.sky_noise_ratios.append(item.sky_sigma / np.sqrt(noise.pixel_variance(item.background)))
            if item.background > 0:
                self.sky_limited_gains.append(item.background / item.sky_sigma**2)

    def summary(self, frames: int) -> None:
        for label, count in self.target_saturated.items():
            self.log(f"Saturation summary: target {label} flagged in {count}/{frames} frame(s)")
        for label, count in self.comparison_excluded.items():
            advice = "; replace this comparison star" if count > frames / 2 else ""
            self.log(f"Saturation summary: comparison {label} excluded in {count}/{frames} frame(s){advice}")
        if self.sky_noise_ratios:
            ratio = float(np.median(self.sky_noise_ratios))
            gain = float(np.median(self.sky_limited_gains)) if self.sky_limited_gains else float("nan")
            prefix = "WARNING: " if not 0.75 <= ratio <= 1.33 else ""
            self.log(
                f"{prefix}Sky-noise check: measured annulus scatter is {ratio:.2f}x the CCD-equation "
                f"prediction (median of {len(self.sky_noise_ratios)} apertures). Flux errors scale with "
                "this model; a ratio far from 1 means the gain, read noise or dark current is off. "
                + (f"For sky-limited, dark-subtracted frames, sky level / scatter^2 suggests a gain near "
                   f"{gain:.3g} e-/ADU." if np.isfinite(gain) else "")
            )


@dataclass(frozen=True)
class _FrameOptions:
    gain: float | None = None
    read_noise: float | None = None
    dark_current: float | None = None
    saturation_level: float | None = None
    adaptive_apertures: bool = False
    aperture_fwhm_factor: float = 1.5
    # Thermal signal measured as master dark minus master bias [ADU/pixel/s];
    # used when no dark current is configured.
    measured_dark_rate: float | None = None
    psf_deblend: bool = False

    @classmethod
    def from_config(cls, config: PipelineConfig, measured_dark_rate: float | None = None) -> "_FrameOptions":
        return cls(config.gain, config.read_noise, config.dark_current, config.saturation_level,
                   config.adaptive_apertures, config.aperture_fwhm_factor, measured_dark_rate, config.psf_deblend)


def _dark_rate_adu(
    master_dark: np.ndarray | None,
    exposure: object,
    master_bias: np.ndarray | None,
) -> float | None:
    """Median dark signal per second; needs a bias to separate the pedestal."""
    if master_dark is None or master_bias is None or master_dark.shape != master_bias.shape:
        return None
    try:
        seconds = float(exposure)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(seconds) or seconds <= 0:
        return None
    signal = np.asarray(master_dark[::4, ::4], dtype=np.float64) - np.asarray(master_bias[::4, ::4], dtype=np.float64)
    signal = signal[np.isfinite(signal)]
    return max(float(np.median(signal)), 0.0) / seconds if signal.size else None


def _stored_dark_rate(output_dir: Path) -> float | None:
    """Dark rate from the calibration run's masters, when it used biases."""
    masters = output_dir / "masters"
    dark_path, bias_path = masters / "master_dark.fits", masters / "master_bias.fits"
    if not dark_path.exists() or not bias_path.exists():
        return None
    dark, dark_header = read_fits(dark_path)
    if dark_header.get("NEONSKIP"):
        return None
    return _dark_rate_adu(dark, dark_header.get("EXPTIME"), read_fits(bias_path)[0])


@dataclass(frozen=True)
class _RawPixels:
    """Raw light for the saturation guard.

    ``transform`` maps measurement coordinates to detector pixels; None when
    photometry already runs on unresampled detector pixels.
    """
    path: Path
    transform: FrameAlignment | None = None


@dataclass(frozen=True)
class _FrameComparisons:
    filter_name: str | None
    labels: list[str]
    flux: np.ndarray
    error: np.ndarray
    psf: np.ndarray
    saturated: np.ndarray
    psf_error: np.ndarray | None = None


@dataclass(frozen=True)
class _Ensemble:
    aperture: float | None
    aperture_error: float | None
    psf: float | None
    used: int | None
    psf_error: float | None = None


def _header_number(header: object, keys: tuple[str, ...]) -> tuple[str, float] | None:
    for key in keys:
        if key not in header:
            continue
        try:
            value = float(header[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return key, value
    return None


def _frame_gain(options: _FrameOptions, header: object, notes: _RunNotes) -> float:
    if options.gain is not None:
        return float(options.gain)
    egain = _header_number(header, ("EGAIN",))
    if egain is not None and egain[1] > 0:
        notes.once(("gain", "EGAIN", egain[1]),
                   f"WARNING: no gain configured; flux errors use header EGAIN={egain[1]:g} e-/ADU. "
                   "APT writes EGAIN=1 whatever the camera gain setting; set 'gain' to the measured "
                   "e-/ADU for this camera mode.")
        return egain[1]
    setting = _header_number(header, ("GAIN",))
    if setting is not None and 0 < setting[1] <= MAX_HEADER_GAIN_E_PER_ADU:
        notes.once(("gain", "GAIN", setting[1]),
                   f"WARNING: no gain configured; flux errors read header GAIN={setting[1]:g} as e-/ADU. "
                   "Many programs store the camera gain setting there; set 'gain' to the measured e-/ADU.")
        return setting[1]
    detail = f" (header GAIN={setting[1]:g} is a camera setting, not e-/ADU)" if setting is not None else ""
    notes.once(("gain", "assumed"),
               f"WARNING: no gain configured and no usable EGAIN header{detail}; flux errors assume "
               "1 e-/ADU. Set 'gain' to the measured e-/ADU.")
    return 1.0


def _noise_model(options: _FrameOptions, header: object, notes: _RunNotes) -> NoiseModel:
    gain = _frame_gain(options, header, notes)
    read_noise = options.read_noise
    if read_noise is None:
        found = _header_number(header, ("RDNOISE", "READNOIS", "RON"))
        if found is not None and found[1] >= 0:
            read_noise = found[1]
            notes.once(("read_noise", found), f"Flux errors use header {found[0]}={found[1]:g} e- read noise")
        else:
            read_noise = 0.0
            notes.once(("read_noise", None), "WARNING: no read noise configured or in headers; flux "
                                             "errors omit it. Set 'read_noise' (e- RMS per pixel).")
    dark_current = options.dark_current
    if dark_current is None and options.measured_dark_rate is not None:
        dark_current = options.measured_dark_rate * gain
        notes.once(("dark_current", "measured", gain),
                   f"Flux errors use the measured dark signal {options.measured_dark_rate:.4g} ADU/pixel/s "
                   "(master dark minus master bias)")
    if dark_current is None:
        dark_current = 0.0
        notes.once(("dark_current", None), "Flux errors omit dark-current shot noise (no 'dark_current' "
                                           "configured and no bias to measure it; usually negligible for cooled CMOS)")
    exposure = _header_number(header, ("EXPTIME", "EXPOSURE"))
    seconds = max(exposure[1], 0.0) if exposure is not None else 0.0
    notes.once(("noise_model", gain, read_noise, dark_current),
               f"Flux errors: CCD equation with gain {gain:g} e-/ADU, read noise {read_noise:g} e-, dark "
               f"current {dark_current:g} e-/pixel/s; sky term n_ap(1 + pi/2 n_ap/n_sky) for the median "
               "annulus level")
    return NoiseModel(gain, float(read_noise), float(dark_current) * seconds)


def _saturation_level(options: _FrameOptions, header: object) -> float:
    if options.saturation_level is not None:
        return float(options.saturation_level)
    found = _header_number(header, ("SATURATE",))
    # A SATURATE of 65535 would never trigger for 12-bit data scaled by 16.
    if found is not None and found[1] > 0:
        return min(found[1], DEFAULT_SATURATION_ADU)
    return DEFAULT_SATURATION_ADU


def _frame_apertures(
    data: np.ndarray,
    stars: list[StarPosition],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    options: _FrameOptions,
    frame_name: str,
    notes: _RunNotes,
) -> tuple[tuple[float, float, float], float | None, dict[int, tuple[float, float]]]:
    """Aperture/annulus radii for this frame, its FWHM, and reusable PSF fits."""
    base = (aperture_radius, annulus_inner, annulus_outer)
    if not options.adaptive_apertures or not stars:
        return base, None, {}
    fits_by_star: dict[int, tuple[float, float]] = {}
    for star_index, star in enumerate(stars):
        _, background = aperture_photometry(data, star, *base)
        fits_by_star[star_index] = psf_photometry(
            data, star, background_hint=background if np.isfinite(background) else None
        )
    widths = [fwhm for _, fwhm in fits_by_star.values() if np.isfinite(fwhm) and fwhm > 0]
    if not widths:
        notes.log(f"WARNING: {frame_name}: no stellar FWHM measured; using the configured aperture radii")
        return base, None, fits_by_star
    frame_fwhm = float(np.median(widths))
    radius = max(1.5, options.aperture_fwhm_factor * frame_fwhm)
    scale = radius / aperture_radius
    return (radius, annulus_inner * scale, annulus_outer * scale), frame_fwhm, fits_by_star


def _saturation_peaks(
    data: np.ndarray,
    stars: list[StarPosition],
    measured: list[StarMeasurement],
    radius: float,
    raw_pixels: _RawPixels | None,
    notes: _RunNotes,
) -> list[float]:
    if raw_pixels is not None:
        positions = [
            (star.x, star.y) if raw_pixels.transform is None
            else raw_pixels.transform.detector_position(star.x, star.y, data.shape)
            for star in stars
        ]
        try:
            shape, peaks = raw_aperture_peaks(raw_pixels.path, positions, radius)
        except (OSError, ValueError) as exc:
            notes.once(("saturation", "raw_error"), f"WARNING: raw light unreadable for the saturation "
                                                    f"guard ({exc}); judging measured pixels instead")
        else:
            if shape == data.shape:
                notes.once(("saturation", "raw"), "Saturation guard: judging star apertures on raw detector pixels")
                return peaks
            notes.once(("saturation", "raw_shape"), f"WARNING: raw light {raw_pixels.path.name} has shape {shape}, "
                                                    f"not {data.shape}; judging measured pixels instead")
    else:
        notes.once(("saturation", "measured"), "Saturation guard: raw lights unavailable; judging measured pixels "
                                               "(dark subtraction and flat division can hide saturation)")
    return [
        item.peak if np.isfinite(item.peak) else aperture_peak(data, star, radius)
        for star, item in zip(stars, measured)
    ]


def _ensemble_sum(
    values: np.ndarray,
    errors: np.ndarray | None,
    use: np.ndarray,
    reference: np.ndarray | None,
) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    if not use.any():
        return float("nan"), float("nan")
    used = values[use]
    # Dropping a failed comparison changes the ensemble and creates a false jump.
    if np.any(~np.isfinite(used) | (used <= 0)):
        return float("nan"), float("nan")
    total = float(np.sum(used))
    error = float(np.sqrt(np.sum(errors[use] ** 2))) if errors is not None else None
    if reference is not None and not use.all():
        # Restore the excluded stars' share from their typical flux so a
        # saturated comparison leaving the ensemble does not shift the curve.
        known = np.isfinite(reference) & (reference > 0)
        if not known[use].all():
            return float("nan"), float("nan")
        scale = float(np.sum(reference[known]) / np.sum(reference[use]))
        total *= scale
        error = error * scale if error is not None else None
    return total, error


def _comparison_ensemble(
    record: _FrameComparisons,
    reference: np.ndarray | None = None,
    psf_reference: np.ndarray | None = None,
) -> _Ensemble:
    use = ~record.saturated
    aperture, aperture_error = _ensemble_sum(record.flux, record.error, use, reference)
    psf, psf_error = _ensemble_sum(record.psf, record.psf_error, use, psf_reference)
    return _Ensemble(aperture, aperture_error, psf, int(np.count_nonzero(use)) if record.labels else None, psf_error)


def _apply_ensemble(measurement: PhotometryMeasurement, ensemble: _Ensemble) -> None:
    measurement.comparison_aperture_flux = ensemble.aperture
    measurement.comparison_aperture_flux_err = _finite_or_none(ensemble.aperture_error)
    measurement.relative_aperture_flux = _ratio(measurement.target_aperture_flux, ensemble.aperture)
    measurement.relative_aperture_flux_err = None
    if (
        measurement.relative_aperture_flux is not None
        and measurement.target_aperture_flux_err is not None
        and measurement.comparison_aperture_flux_err is not None
    ):
        measurement.relative_aperture_flux_err = _finite_or_none(ratio_error(
            measurement.target_aperture_flux, measurement.target_aperture_flux_err,
            float(ensemble.aperture), measurement.comparison_aperture_flux_err,
        ))
    measurement.comparison_psf_flux = ensemble.psf
    measurement.relative_psf_flux = _ratio(measurement.target_psf_flux, ensemble.psf)
    measurement.relative_psf_flux_err = None
    if (measurement.relative_psf_flux is not None and measurement.target_psf_flux_err is not None
            and ensemble.psf_error is not None and np.isfinite(ensemble.psf_error)):
        measurement.relative_psf_flux_err = _finite_or_none(ratio_error(
            measurement.target_psf_flux, measurement.target_psf_flux_err, float(ensemble.psf), float(ensemble.psf_error)))
    measurement.comparisons_used = ensemble.used


def _finalize_comparison_ensembles(
    measurements_by_target: list[list[PhotometryMeasurement]],
    records: list[_FrameComparisons],
) -> None:
    """Rescale frames whose ensemble excluded saturated comparisons.

    Each excluded star's contribution is replaced by its median flux in the
    same filter, measured in frames where it was usable.
    """
    if not any(record.saturated.any() for record in records):
        return
    groups: dict[str | None, list[int]] = {}
    for frame_index, record in enumerate(records):
        groups.setdefault(record.filter_name, []).append(frame_index)
    for indexes in groups.values():
        saturated = np.stack([records[i].saturated for i in indexes])
        references = []
        for values in (np.stack([records[i].flux for i in indexes]), np.stack([records[i].psf for i in indexes])):
            usable = ~saturated & np.isfinite(values) & (values > 0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns stay NaN
                references.append(np.nanmedian(np.where(usable, values, np.nan), axis=0))
        for frame_index in indexes:
            if not records[frame_index].saturated.any():
                continue
            ensemble = _comparison_ensemble(records[frame_index], *references)
            for target_measurements in measurements_by_target:
                _apply_ensemble(target_measurements[frame_index], ensemble)


def _deblended_psf(
    data: np.ndarray,
    stars: list[StarPosition],
    measured: list[StarMeasurement],
    neighbours: dict[str, list[StarPosition]],
    noise: NoiseModel,
    notes: _RunNotes,
    frame_name: str,
    shape_stars: set[str] | None = None,
    psf_stars: list[StarPosition] | None = None,
    saturation: float | None = None,
) -> tuple[list[float], list[float], PsfShape] | None:
    """PSF fluxes with one frame-wide PSF, each star fitted with its neighbours.

    The PSF (a Moffat plus an empirical correction table) comes from this
    frame's isolated stars: the clean measured stars and ``psf_stars``, so
    target and comparisons are on the same flux scale. Positions keep the
    source-lock geometry; a well-detected group may shift as a whole by up
    to a pixel to absorb registration error. Pixels are weighted by the CCD
    equation.
    """
    candidates = [
        (star, item.background if np.isfinite(item.background) else None)
        for star, item in zip(stars, measured)
        if ((star.label in shape_stars) if shape_stars is not None else not neighbours.get(star.label))
    ] + [(star, None) for star in psf_stars or []]
    shape = frame_psf(data, candidates, saturation)
    if shape is None:
        notes.once(("deblend", "shape"), f"WARNING: {frame_name}: no isolated star gave a PSF shape; "
                                         "PSF fluxes in such frames use single-star Moffat fits")
        return None
    if shape.residual is None:
        notes.once(("deblend", "table"), f"WARNING: {frame_name}: too few bright isolated stars for the "
                                         "empirical PSF correction; some frames use the Moffat alone")
    radius = max(2.0 * shape.fwhm, 6.0)
    fluxes, errors = [], []
    for star, item in zip(stars, measured):
        group = [(star.x, star.y)] + [(other.x, other.y) for other in neighbours.get(star.label, [])]
        sky = float(item.background) if np.isfinite(item.background) else 0.0

        def variance(box, sky=sky):
            return noise.pixel_variance(sky) + np.clip(box - sky, 0.0, None) / noise.gain

        fit = fit_group(data, group, shape, radius=radius, variance=variance)
        if fit is not None and np.nanmax(fit.snr) >= 20:
            fit = fit_group(data, group, shape, radius=radius, variance=variance, move=1.0, common_shift=True) or fit
        fluxes.append(float(fit.fluxes[0]) if fit is not None else float("nan"))
        errors.append(float(fit.errors[0]) if fit is not None else float("nan"))
    return fluxes, errors, shape


def _measure_frame(
    aligned: np.ndarray,
    header: object,
    frame_name: str,
    index: int,
    target: StarPosition,
    comparisons: list[StarPosition],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    filter_name: str | None = None,
    **options: object,
) -> PhotometryMeasurement:
    return _measure_targets_frame(
        aligned,
        header,
        frame_name,
        index,
        [target],
        comparisons,
        aperture_radius,
        annulus_inner,
        annulus_outer,
        shift_x,
        shift_y,
        filter_name,
        **options,
    )[0]


def _measure_targets_frame(
    aligned: np.ndarray,
    header: object,
    frame_name: str,
    index: int,
    targets: list[StarPosition],
    comparisons: list[StarPosition],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    filter_name: str | None = None,
    comparison_series: list | None = None,
    *,
    options: _FrameOptions | None = None,
    raw_pixels: _RawPixels | None = None,
    notes: _RunNotes | None = None,
    comparison_records: list[_FrameComparisons] | None = None,
    neighbours: dict[str, list[StarPosition]] | None = None,
    shape_stars: set[str] | None = None,
    psf_stars: list[StarPosition] | None = None,
) -> list[PhotometryMeasurement]:
    options = options or _FrameOptions()
    notes = notes or _RunNotes(lambda _: None)
    stars = [*comparisons, *targets]
    radii, frame_fwhm, psf_fits = _frame_apertures(
        aligned, stars, aperture_radius, annulus_inner, annulus_outer, options, frame_name, notes
    )
    measured = [
        measure_star(aligned, star, *radii, psf=psf_fits.get(star_index))
        for star_index, star in enumerate(stars)
    ]
    noise = _noise_model(options, header, notes)
    level = _saturation_level(options, header)
    psf_errors: list[float | None] = [None] * len(stars)
    psf_method = "single Moffat fit per star"
    if options.psf_deblend:
        deblended = _deblended_psf(aligned, stars, measured, neighbours or {}, noise, notes, frame_name,
                                   shape_stars, psf_stars, level)
        if deblended is not None:
            fluxes, flux_errors, shape = deblended
            measured = [replace(item, psf_flux=float(flux)) for item, flux in zip(measured, fluxes)]
            psf_errors = [_finite_or_none(error) for error in flux_errors]
            correction = " plus empirical correction" if shape.residual is not None else ""
            psf_method = (f"shared-PSF simultaneous fit with neighbours (Moffat beta {shape.beta:g}{correction}, "
                          f"FWHM {shape.fwhm:.2f} px from {shape.stars} isolated star(s))")
    peaks = _saturation_peaks(aligned, stars, measured, radii[0], raw_pixels, notes)
    saturated = [bool(np.isfinite(peak) and peak >= level) for peak in peaks]
    errors = [aperture_flux_error(item, noise) for item in measured]
    notes.record_sky_noise(measured, noise)
    count = len(comparisons)
    record = _FrameComparisons(
        filter_name,
        [star.label for star in comparisons],
        np.asarray([item.aperture_flux for item in measured[:count]], dtype=np.float64),
        np.asarray(errors[:count], dtype=np.float64),
        np.asarray([item.psf_flux for item in measured[:count]], dtype=np.float64),
        np.asarray(saturated[:count], dtype=bool),
        np.asarray([np.nan if e is None else e for e in psf_errors[:count]], dtype=np.float64)
        if all(e is not None for e in psf_errors[:count]) else None,
    )
    for star, peak, flag in zip(comparisons, peaks, record.saturated):
        if flag:
            notes.saturated(frame_name, star.label, "comparison", peak, level)
    if comparison_records is not None:
        comparison_records.append(record)
    if comparison_series is not None:
        comparison_series.append(np.where(record.saturated, np.nan, record.flux).tolist())
    ensemble = _comparison_ensemble(record)
    excluded = ";".join(label for label, flag in zip(record.labels, record.saturated) if flag)
    measurements: list[PhotometryMeasurement] = []
    for target, target_measurement, error, peak, flag, psf_error in zip(
        targets, measured[count:], errors[count:], peaks[count:], saturated[count:], psf_errors[count:]
    ):
        if flag:
            notes.saturated(frame_name, target.label, "target", peak, level)
        measurement = PhotometryMeasurement(
            frame=frame_name,
            index=index,
            filter_name=filter_name,
            jd=observation_jd(header),
            shift_x=shift_x,
            shift_y=shift_y,
            target_aperture_flux=target_measurement.aperture_flux,
            comparison_aperture_flux=None,
            relative_aperture_flux=None,
            target_psf_flux=target_measurement.psf_flux,
            comparison_psf_flux=None,
            relative_psf_flux=None,
            target_fwhm=target_measurement.fwhm,
            target_background=target_measurement.background,
            meridian_flipped=bool(header.get("MERFLIP", False)),
            rotation_deg=float(header.get("ALNROT", 0)),
            alignment_score=header.get("ALNSCORE"),
            alignment_reliable=bool(header.get("ALNOK", True)),
            target_aperture_flux_err=_finite_or_none(error),
            gain_e_per_adu=noise.gain,
            target_peak_adu=_finite_or_none(peak),
            target_saturated=flag,
            saturated_comparisons=excluded,
            aperture_radius_px=float(radii[0]),
            annulus_inner_px=float(radii[1]),
            annulus_outer_px=float(radii[2]),
            frame_fwhm=frame_fwhm,
            target_psf_flux_err=psf_error,
            psf_method=psf_method,
            target_neighbours=len((neighbours or {}).get(target.label, [])),
            exposure_s=exposure[1] if (exposure := _header_number(header, ("EXPTIME", "EXPOSURE"))) else None,
        )
        _apply_ensemble(measurement, ensemble)
        measurements.append(measurement)
    return measurements


@dataclass(frozen=True)
class _FrameTiming:
    jd: float | None
    site: tuple[float, float, float] | None
    header_airmass: float | None


def _frame_timing(header: object) -> _FrameTiming:
    airmass = _header_number(header, ("AIRMASS",))
    return _FrameTiming(
        observation_jd(header),
        observation_site(header),
        airmass[1] if airmass is not None and airmass[1] >= 1 else None,
    )


def _target_sky_position(
    target: StarPosition,
    wcs_header: object | None,
    pointing_header: object | None,
) -> tuple[tuple[float, float] | None, str | None]:
    if wcs_header is not None:
        position = pixel_sky_position(wcs_header, target.x, target.y)
        if position is not None:
            return position, "wcs"
    if pointing_header is not None:
        position = header_pointing(pointing_header)
        if position is not None:
            return position, "pointing"
    return None, None


def _apply_timing(
    measurements: list[PhotometryMeasurement],
    timings: list[_FrameTiming],
    target: StarPosition,
    wcs_header: object | None,
    pointing_header: object | None,
    notes: _RunNotes,
) -> dict[str, object]:
    """Fill BJD_TDB and airmass; ``jd`` remains the UTC exposure midpoint."""
    for measurement, timing in zip(measurements, timings):
        if timing.header_airmass is not None:
            measurement.airmass, measurement.airmass_source = timing.header_airmass, "header"
    position, source = _target_sky_position(target, wcs_header, pointing_header)
    summary: dict[str, object] = {
        "time_column": "bjd_tdb (exposure midpoint, barycentric, TDB); jd is the UTC midpoint",
        "position_source": source,
        "ra_deg": position[0] if position else None,
        "dec_deg": position[1] if position else None,
        "sites": sorted({timing.site for timing in timings if timing.site is not None}),
        "bjd_frames": 0,
    }
    if position is None:
        notes.once(("bjd", target.label), f"WARNING: {target.label}: no WCS or OBJCTRA/OBJCTDEC position; "
                                          "BJD_TDB and computed airmass are unavailable (jd stays UTC)")
        return summary
    if source == "pointing":
        notes.once(("bjd_pointing", target.label),
                   f"WARNING: {target.label}: BJD_TDB uses the telescope pointing (OBJCTRA/OBJCTDEC), not a "
                   "WCS position; each degree of offset changes BJD by up to ~9 s. Solve the WCS for "
                   "target-accurate timing.")
    groups: dict[tuple[float, float, float] | None, list[int]] = {}
    for row, timing in enumerate(timings):
        if timing.jd is not None and np.isfinite(timing.jd):
            groups.setdefault(timing.site, []).append(row)
    try:
        for site, rows in groups.items():
            jd = np.asarray([timings[row].jd for row in rows], dtype=np.float64)
            for row, value in zip(rows, barycentric_julian_dates(jd, position[0], position[1], site)):
                measurements[row].bjd_tdb = _finite_or_none(value)
            if site is None:
                notes.once(("bjd_site", target.label),
                           f"WARNING: {target.label}: no SITELAT/SITELONG in headers; BJD_TDB is geocentric "
                           "(up to 21 ms error) and airmass is header-only")
                continue
            missing = [i for i, row in enumerate(rows) if measurements[row].airmass is None]
            if missing:
                airmass = computed_airmass(jd[missing], position[0], position[1], site)
                for i, value in zip(missing, airmass):
                    if np.isfinite(value):
                        measurements[rows[i]].airmass, measurements[rows[i]].airmass_source = float(value), "computed"
    except Exception as exc:  # astropy raises assorted errors for unusable metadata
        notes.log(f"WARNING: {target.label}: barycentric timing failed ({exc}); BJD_TDB left empty")
    summary["bjd_frames"] = sum(item.bjd_tdb is not None for item in measurements)
    notes.once(("bjd_done", target.label),
               f"Timing for {target.label}: BJD_TDB from the UTC exposure midpoint at RA {position[0]:.5f}, "
               f"Dec {position[1]:+.5f} ({'WCS at target pixel' if source == 'wcs' else 'telescope pointing'}); "
               f"{summary['bjd_frames']}/{len(measurements)} frame(s)")
    return summary


def _write_frame_diagnostics(
    diagnostic_inputs: list[DiagnosticInput],
    diagnostics_dir: Path,
    target: StarPosition,
    comparisons: list[StarPosition],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    measurements: list[PhotometryMeasurement],
    progress: Progress,
    progress_start: float,
    progress_end: float = 1.0,
    workflow_mode: str = "variable_star",
    blends: _Blends | None = None,
    psf_cache: dict | None = None,
) -> list[str]:
    paths: list[str] = []
    neighbours = (blends.neighbours.get(target.label, []) if blends else [])
    psf_stars = blends.psf_stars if blends else []
    for index, (frame_name, stored_path, inline_data) in enumerate(diagnostic_inputs):
        data = inline_data
        frame_target, frame_comparisons = target, comparisons
        frame_neighbours, frame_psf_stars = neighbours, psf_stars
        if data is None:
            if stored_path is None:
                raise ValueError(f"Diagnostic image unavailable for {frame_name}")
            data, diagnostic_header = read_fits(stored_path)
            detector_path = stored_path.parent.parent / "calibrated" / stored_path.name
            if (stored_path.parent.name == "aligned" and detector_path.exists()
                    and diagnostic_header.get("ALNVER") == ALIGNMENT_VERSION):
                data, _ = read_fits(detector_path)
                frame_target = _detector_stars([target], diagnostic_header, data.shape)[0]
                frame_comparisons = _detector_stars(comparisons, diagnostic_header, data.shape)
                frame_neighbours = _detector_stars(neighbours, diagnostic_header, data.shape)
                frame_psf_stars = _detector_stars(psf_stars, diagnostic_header, data.shape)
        diagnostic_path = create_frame_diagnostic(
            data,
            frame_name,
            frame_target,
            frame_comparisons,
            aperture_radius,
            annulus_inner,
            annulus_outer,
            diagnostics_dir / f"{Path(frame_name).stem}_diagnostic.png",
            measurements=measurements,
            active_frame_index=index,
            workflow_mode=workflow_mode,
            neighbours=frame_neighbours,
            psf_stars=frame_psf_stars,
            psf_cache=psf_cache,
        )
        paths.append(str(diagnostic_path.resolve()))
        progress(
            progress_start
            + (progress_end - progress_start)
            * (index + 1)
            / max(len(diagnostic_inputs), 1)
        )
    return paths


def _write_csv(path: Path, measurements: list[PhotometryMeasurement]) -> None:
    rows = [item.to_dict() for item in measurements]
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _target_directory_name(target: StarPosition, index: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", target.label).strip("._")
    return f"{index + 1:02d}_{slug or 'TARGET'}"


def _filter_names(measurements: list[PhotometryMeasurement]) -> list[str]:
    return sorted(
        {
            str(item.filter_name)
            for item in measurements
            if item.filter_name and str(item.filter_name) != "UNKNOWN"
        }
    )


def _measurement_x_values(measurements: list[PhotometryMeasurement]) -> np.ndarray:
    jd = np.asarray([item.jd for item in measurements], dtype=np.float64)
    if np.isfinite(jd).all():
        return jd - float(np.nanmedian(jd))
    return np.arange(len(measurements), dtype=np.float64)


def _detrend_fit_mask(y_values: np.ndarray, degree: int) -> np.ndarray:
    finite = np.isfinite(y_values) & (y_values > 0)
    if not np.any(finite):
        return finite
    median = float(np.nanmedian(y_values[finite]))
    scatter = float(1.4826 * np.nanmedian(np.abs(y_values[finite] - median)))
    if scatter > 0:
        threshold = max(4.0 * scatter, 0.02 * abs(median))
        fit_mask = finite & (np.abs(y_values - median) <= threshold)
    else:
        fit_mask = finite
    if np.count_nonzero(fit_mask) < degree + 2:
        fit_mask = finite
    return fit_mask


def _without_excluded(fit_mask: np.ndarray, exclude: np.ndarray | None, degree: int) -> np.ndarray:
    """Leave flagged (e.g. saturated) points out of a baseline fit when enough remain."""
    if exclude is None:
        return fit_mask
    kept = fit_mask & ~exclude
    return kept if np.count_nonzero(kept) >= degree + 2 else fit_mask


def _polynomial_baseline(
    x_values: np.ndarray,
    y_values: np.ndarray,
    degree: int,
    regressor: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    baseline = np.full(y_values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values) & (y_values > 0)
    if regressor is not None:
        finite &= np.isfinite(regressor)
    if not np.any(finite):
        return baseline, {"fit_points": 0, "degree": degree}
    median = float(np.nanmedian(y_values[finite]))
    fit_mask = _without_excluded(finite & _detrend_fit_mask(y_values, degree), exclude, degree)
    fit_points = int(np.count_nonzero(fit_mask))
    if regressor is not None:
        # Joint fit: time polynomial plus a linear airmass (extinction) term.
        usable_degree = max(0, min(int(degree), fit_points - 3))
        if fit_points >= usable_degree + 3:
            reference = float(np.median(regressor[fit_mask]))
            design = np.column_stack([np.vander(x_values, usable_degree + 1), regressor - reference])
            coefficients, *_ = np.linalg.lstsq(design[fit_mask], y_values[fit_mask], rcond=None)
            baseline[finite] = design[finite] @ coefficients
            baseline[~np.isfinite(baseline) | (np.abs(baseline) < 1e-12)] = median
            return baseline, {"fit_points": fit_points, "degree": usable_degree,
                              "airmass_coefficient": float(coefficients[-1]),
                              "airmass_reference": reference}
    usable_degree = max(0, min(int(degree), fit_points - 1))
    if fit_points < 2 or usable_degree == 0:
        baseline[finite] = median
        return baseline, {"fit_points": fit_points, "degree": 0}
    coefficients = np.polyfit(x_values[fit_mask], y_values[fit_mask], usable_degree)
    baseline[finite] = np.polyval(coefficients, x_values[finite])
    baseline[~np.isfinite(baseline) | (np.abs(baseline) < 1e-12)] = median
    return baseline, {"fit_points": fit_points, "degree": usable_degree}


def _savgol_coefficients(window: int, degree: int) -> np.ndarray:
    half = window // 2
    x_values = np.arange(-half, half + 1, dtype=np.float64)
    vandermonde = np.vander(x_values, degree + 1, increasing=True)
    return np.linalg.pinv(vandermonde)[0]


def _svg_baseline(
    x_values: np.ndarray,
    y_values: np.ndarray,
    degree: int,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    baseline = np.full(y_values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values) & (y_values > 0)
    if not np.any(finite):
        return baseline, {"fit_points": 0, "degree": degree, "window": 0}
    median = float(np.nanmedian(y_values[finite]))
    fit_mask = _without_excluded(finite & _detrend_fit_mask(y_values, degree), exclude, degree)
    fit_points = int(np.count_nonzero(fit_mask))
    if fit_points < 3:
        baseline[finite] = median
        return baseline, {"fit_points": fit_points, "degree": 0, "window": 0}
    index_values = np.arange(len(y_values), dtype=np.float64)
    filled = np.interp(index_values, index_values[fit_mask], y_values[fit_mask])
    usable_degree = max(1, min(int(degree), fit_points - 1))
    window = min(len(y_values) if len(y_values) % 2 else len(y_values) - 1, max(5, fit_points // 3 * 2 + 1))
    window = max(window, usable_degree + 2 + ((usable_degree + 2) % 2 == 0))
    if window > len(y_values):
        window = len(y_values) if len(y_values) % 2 else len(y_values) - 1
    if window <= usable_degree:
        baseline[finite] = median
        return baseline, {"fit_points": fit_points, "degree": 0, "window": 0}
    coefficients = _savgol_coefficients(window, usable_degree)
    half = window // 2
    padded = np.pad(filled, (half, half), mode="edge")
    smooth = np.convolve(padded, coefficients[::-1], mode="valid")
    baseline[finite] = smooth[finite]
    baseline[~np.isfinite(baseline) | (np.abs(baseline) < 1e-12)] = median
    return baseline, {"fit_points": fit_points, "degree": usable_degree, "window": int(window)}


def _detrend_baseline(
    x_values: np.ndarray,
    y_values: np.ndarray,
    method: str,
    degree: int,
    regressor: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    if method == "svg":
        return _svg_baseline(x_values, y_values, degree, exclude)
    return _polynomial_baseline(x_values, y_values, degree, regressor, exclude)


def _format_detrend_details(details: dict[str, object]) -> str:
    groups = details.get("groups")
    if not isinstance(groups, dict) or not groups:
        return "no usable filter groups"
    parts: list[str] = []
    for filter_name, group_detail in groups.items():
        if not isinstance(group_detail, dict):
            continue
        aperture = group_detail.get("aperture")
        if not isinstance(aperture, dict):
            continue
        suffix = f"{filter_name}:{group_detail.get('frames', 0)} frame(s)"
        if details.get("method") == "svg":
            suffix += f", window={aperture.get('window', 0)}, degree={aperture.get('degree', 0)}"
        else:
            suffix += f", degree={aperture.get('degree', 0)}"
        suffix += f", fit={aperture.get('fit_points', 0)}"
        if "airmass_coefficient" in aperture:
            suffix += f", airmass coefficient={float(aperture['airmass_coefficient']):+.5f}/airmass"
        elif group_detail.get("airmass_note"):
            suffix += f", {group_detail['airmass_note']}"
        parts.append(suffix)
    return " // ".join(parts) if parts else "no usable filter groups"


def _apply_exoplanet_detrending(
    measurements: list[PhotometryMeasurement],
    method: str = "polynomial",
    polynomial_degree: int = 1,
    airmass: bool = False,
) -> dict[str, object]:
    # This check comes first: no regressor, airmass included, may remove a flip step.
    if len({item.meridian_flipped for item in measurements}) > 1:
        return {"method": "none", "groups": {}, "note": (
            "Meridian flip detected. Raw differential flux preserved; a transit model with "
            "separate instrument baselines is needed before removing a possible flip offset.")}
    if method == "none":
        return {"method": "none", "groups": {}, "note": "Raw differential flux preserved; detrending disabled"}
    method = "svg" if method == "svg" else "polynomial"
    polynomial_degree = max(0, min(int(polynomial_degree), 5))
    groups: dict[str, list[int]] = {}
    for index, measurement in enumerate(measurements):
        groups.setdefault(measurement.filter_name or "DEFAULT", []).append(index)
    details: dict[str, object] = {
        "method": method,
        "polynomial_degree": polynomial_degree,
        "airmass_regressor": bool(airmass),
        "groups": {},
    }
    group_details = details["groups"]
    assert isinstance(group_details, dict)
    for filter_name, indexes in groups.items():
        group = [measurements[index] for index in indexes]
        x_values = _measurement_x_values(group)
        aperture = np.asarray(
            [item.relative_aperture_flux for item in group], dtype=np.float64
        )
        psf = np.asarray([item.relative_psf_flux for item in group], dtype=np.float64)
        exclude = np.asarray([item.target_saturated for item in group], dtype=bool)
        regressor = None
        airmass_note = None
        if airmass:
            values = np.asarray([item.airmass for item in group], dtype=np.float64)
            if method != "polynomial":
                airmass_note = "airmass regressor needs polynomial detrending; not applied"
            elif not np.isfinite(values).all():
                airmass_note = "airmass missing for some frames; regressor not applied"
            else:
                regressor = values
        aperture_baseline, aperture_details = _detrend_baseline(
            x_values,
            aperture,
            method,
            polynomial_degree,
            regressor,
            exclude,
        )
        psf_baseline, psf_details = _detrend_baseline(
            x_values,
            psf,
            method,
            polynomial_degree,
            regressor,
            exclude,
        )
        group_details[filter_name] = {
            "frames": len(group),
            "aperture": aperture_details,
            "psf": psf_details,
        }
        if airmass_note:
            group_details[filter_name]["airmass_note"] = airmass_note
        for local_index, measurement in enumerate(group):
            baseline = aperture_baseline[local_index]
            if np.isfinite(baseline):
                measurement.detrend_baseline = float(baseline)
            if np.isfinite(aperture[local_index]) and np.isfinite(aperture_baseline[local_index]):
                measurement.relative_aperture_detrended_flux = float(
                    aperture[local_index] / aperture_baseline[local_index]
                )
                if measurement.relative_aperture_flux_err is not None:
                    measurement.relative_aperture_detrended_flux_err = float(
                        measurement.relative_aperture_flux_err / abs(aperture_baseline[local_index])
                    )
            if np.isfinite(psf[local_index]) and np.isfinite(psf_baseline[local_index]):
                measurement.relative_psf_detrended_flux = float(
                    psf[local_index] / psf_baseline[local_index]
                )
    return details


def _sample_rms_map(
    rms_map: np.ndarray,
    star: StarPosition,
    radius: float = 3.0,
) -> float | None:
    height, width = rms_map.shape
    x0, y0 = int(round(star.x)), int(round(star.y))
    if x0 < 0 or x0 >= width or y0 < 0 or y0 >= height:
        return None
    sample_radius = max(1, int(np.ceil(radius)))
    left, right = max(0, x0 - sample_radius), min(width, x0 + sample_radius + 1)
    top, bottom = max(0, y0 - sample_radius), min(height, y0 + sample_radius + 1)
    yy, xx = np.indices((bottom - top, right - left))
    mask = (xx + left - star.x) ** 2 + (yy + top - star.y) ** 2 <= radius**2
    values = np.asarray(rms_map[top:bottom, left:right], dtype=np.float64)[mask]
    finite = values[np.isfinite(values)]
    return float(np.nanmedian(finite)) if finite.size else None


def _rms_percentile(rms_map: np.ndarray, value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    finite = np.asarray(rms_map, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(100.0 * np.count_nonzero(finite <= value) / finite.size)


def _rms_evidence_level(
    target_percentile: float | None,
    comparison_ratio: float | None,
) -> str:
    if (
        target_percentile is not None
        and target_percentile >= 95.0
        and (comparison_ratio is None or comparison_ratio >= 1.35)
    ):
        return "strong"
    if (
        target_percentile is not None
        and target_percentile >= 85.0
        and (comparison_ratio is None or comparison_ratio >= 1.10)
    ):
        return "moderate"
    return "weak"


def _build_rms_confirmation(
    output_dir: Path,
    target: StarPosition,
    comparisons: list[StarPosition],
    aperture_radius: float,
) -> dict[str, object] | None:
    rms_path = output_dir / "variability_rms.fits"
    if not rms_path.exists():
        return None
    rms_map, _ = read_fits(rms_path)
    sample_radius = max(2.0, min(float(aperture_radius), 6.0))
    target_rms = _sample_rms_map(rms_map, target, sample_radius)
    comparison_samples = [
        {"label": star.label, "rms": sample}
        for star in comparisons
        if (sample := _sample_rms_map(rms_map, star, sample_radius)) is not None
    ]
    comparison_values = [
        float(item["rms"]) for item in comparison_samples if np.isfinite(float(item["rms"]))
    ]
    comparison_median = float(np.median(comparison_values)) if comparison_values else None
    comparison_ratio = _ratio(float(target_rms), comparison_median) if target_rms is not None else None
    target_percentile = _rms_percentile(rms_map, target_rms)
    return {
        "rms_map": str(rms_path.resolve()),
        "target": asdict(target),
        "target_rms": target_rms,
        "target_field_percentile": target_percentile,
        "comparison_median_rms": comparison_median,
        "comparison_rms_ratio": comparison_ratio,
        "comparison_samples": comparison_samples,
        "evidence_level": "diagnostic_only",
        "scatter_level": _rms_evidence_level(target_percentile, comparison_ratio),
        "interpretation": (
            "Unnormalized pixel RMS is a display diagnostic, not confirmation of variability "
            "or a transit. Brightness, seeing, clouds, and registration affect this value. "
            "Assess differential light curves and independent comparison/check stars."
        ),
    }


def _result_filter_names(target_results: list[dict[str, object]]) -> list[str]:
    names: set[str] = set()
    for result in target_results:
        names.update(str(name) for name in result.get("filter_names", []) if name)
    return sorted(names)


def _write_target_products(
    output_dir: Path,
    target: StarPosition,
    comparisons: list[StarPosition],
    measurements: list[PhotometryMeasurement],
    diagnostic_inputs: list[DiagnosticInput],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    generate_diagnostics: bool,
    progress: Progress,
    progress_start: float,
    progress_end: float,
    target_index: int,
    target_count: int,
    workflow_mode: str,
    rms_confirmation: dict[str, object] | None = None,
    detrend_details: dict[str, object] | None = None,
    comparison_series: list | None = None,
    timing: dict[str, object] | None = None,
    blends: _Blends | None = None,
    psf_cache: dict | None = None,
) -> dict[str, object]:
    target_root = (
        output_dir
        if target_count == 1
        else output_dir / "targets" / _target_directory_name(target, target_index)
    )
    target_root.mkdir(parents=True, exist_ok=True)
    segment = 0
    transitions = []
    for index, measurement in enumerate(measurements):
        if index and measurement.meridian_flipped != measurements[index-1].meridian_flipped:
            segment += 1
            transitions.append({"frame": measurement.frame, "jd": measurement.jd, "segment": segment})
        measurement.meridian_segment = segment
    flip_summary = {
        "flipped_frames": sum(item.meridian_flipped for item in measurements),
        "transitions": transitions,
        "offset_correction_applied": False,
        "note": ("Meridian flip: inspect independent check-star stability across orientation segments. "
                 "Flat-field residuals can cause a brightness step; no automatic offset correction is applied.")
                if transitions else "No orientation transition in the measured sequence.",
    }
    noise_report = comparison_noise_report(measurements, comparison_series or [], [star.label for star in comparisons])
    noise_path = target_root / "noise_diagnostics.json"
    noise_path.write_text(json.dumps(noise_report, indent=2), encoding="utf-8")
    diagnostic_paths = (
        _write_frame_diagnostics(
            diagnostic_inputs,
            target_root / "diagnostics",
            target,
            comparisons,
            aperture_radius,
            annulus_inner,
            annulus_outer,
            measurements,
            progress,
            progress_start,
            progress_end,
            workflow_mode,
            blends,
            psf_cache,
        )
        if generate_diagnostics
        else []
    )
    csv_path = target_root / "photometry.csv"
    json_path = target_root / "photometry.json"
    _write_csv(csv_path, measurements)
    json_path.write_text(
        json.dumps([item.to_dict() for item in measurements], indent=2),
        encoding="utf-8",
    )
    # The comparison stars' positions, for the field image of a database submission package.
    from .submission_package import write_sources_record
    write_sources_record(target_root, target, comparisons)
    summary_path = target_root / "light_curve_summary.png"
    finder = None
    if generate_diagnostics:
        create_light_curve_summary(measurements, summary_path, workflow_mode=workflow_mode)
        if (output_dir / "aligned_stack.fits").exists() and (output_dir / "calibration_manifest.json").exists():
            from .finder import write_finder_chart
            try:
                finder = write_finder_chart(output_dir, target.x, target.y, label=target.label, comparisons=comparisons,
                                            destination=target_root / "finder_chart.png", photometry_csv=csv_path,
                                            log=lambda _: None)
            except (ValueError, OSError, KeyError) as exc:  # no WCS, unreadable frames: photometry stands
                finder = {"error": str(exc)}
    return {
        "measurements": [item.to_dict() for item in measurements],
        "csv": str(csv_path.resolve()),
        "json": str(json_path.resolve()),
        "summary_plot": str(summary_path.resolve()) if generate_diagnostics else None,
        "finder_chart": finder.get("png") if finder else None,
        "finder": finder,
        "diagnostic_images": diagnostic_paths,
        "target": asdict(target),
        "filter_names": _filter_names(measurements),
        "workflow_mode": workflow_mode,
        "detrended": workflow_mode == "exoplanet_transit" and bool(detrend_details) and detrend_details.get("method") != "none",
        "detrend_method": detrend_details.get("method") if detrend_details else None,
        "detrend_details": detrend_details,
        "rms_confirmation": rms_confirmation,
        "meridian_flip": flip_summary,
        "noise_diagnostics": noise_report,
        "noise_diagnostics_path": str(noise_path.resolve()),
        "timing": timing,
        "saturation": _saturation_summary(measurements),
    }


def _saturation_summary(measurements: list[PhotometryMeasurement]) -> dict[str, object]:
    excluded: dict[str, int] = {}
    for item in measurements:
        for label in filter(None, item.saturated_comparisons.split(";")):
            excluded[label] = excluded.get(label, 0) + 1
    return {
        "target_flagged_frames": sum(item.target_saturated for item in measurements),
        "comparison_excluded_frames": excluded,
        "frames": len(measurements),
    }


def _finish_targets(
    resolved_targets: list[StarPosition],
    measurements_by_target: list[list[PhotometryMeasurement]],
    records: list[_FrameComparisons],
    timings: list[_FrameTiming],
    wcs_header: object | None,
    pointing_header: object | None,
    notes: _RunNotes,
) -> list[dict[str, object] | None]:
    """Shared post-pass: ensemble rescaling, saturation summary, timing and sky conditions."""
    _finalize_comparison_ensembles(measurements_by_target, records)
    notes.summary(len(records))
    timing = [
        _apply_timing(measurements, timings, target, wcs_header, pointing_header, notes)
        for target, measurements in zip(resolved_targets, measurements_by_target)
    ]
    _flag_sky_conditions(measurements_by_target, records, notes.log)
    return timing


# Light lost beyond the clear-sky extinction line that marks a frame as cloudy.
CLOUD_LOSS_MAG = 0.10
# Above this the frame is flagged as low altitude (colour-dependent extinction,
# bright sky); the period search leaves such frames out by default.
LOW_ALTITUDE_AIRMASS = 2.5


def _clear_sky_line(airmass: np.ndarray, magnitude: np.ndarray) -> tuple[float, float]:
    """Extinction line through the brightest frames: (zero point, mag per airmass).

    Cloud only ever removes light, so the clear sky is the bright envelope:
    each pass refits to the 60% of frames brightest relative to the line.
    """
    keep = np.isfinite(airmass) & np.isfinite(magnitude)
    x, m = airmass[keep], magnitude[keep]
    if x.size < 5:
        return float(np.nanmedian(magnitude)), 0.0
    if np.ptp(x) < 0.2:
        return float(np.percentile(m, 20)), 0.0
    use = np.ones(x.size, bool)
    slope, zero = 0.0, float(np.median(m))
    for _ in range(4):
        slope, zero = np.polyfit(x[use], m[use], 1)
        slope = float(np.clip(slope, 0.0, 0.6))
        zero = float(np.median(m[use] - slope * x[use]))
        residual = m - (zero + slope * x)
        use = residual <= np.percentile(residual, 60)
    return zero, slope


def _flag_sky_conditions(
    measurements_by_target: list[list[PhotometryMeasurement]],
    records: list[_FrameComparisons],
    log: Log,
) -> None:
    """Flag cloudy, patchy and low-altitude frames from the comparison stars.

    Differential photometry cancels uniform dimming, but cloud costs
    signal-to-noise and patchy cloud dims the stars unequally. For each
    filter, the comparison ensemble's magnitude is compared with a clear-sky
    extinction line fitted to the brightest frames; the scatter of the
    individual comparison stars about their own medians reveals patchiness.
    Frames are flagged, never removed.
    """
    if not measurements_by_target or not measurements_by_target[0] or len(records) != len(measurements_by_target[0]):
        return
    first = measurements_by_target[0]
    groups: dict[str | None, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(record.filter_name, []).append(index)
    for filter_name, indexes in groups.items():
        ensemble = np.array([first[i].comparison_aperture_flux or np.nan for i in indexes], dtype=float)
        airmass = np.array([first[i].airmass if first[i].airmass is not None else np.nan for i in indexes], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            magnitude = np.where(ensemble > 0, -2.5 * np.log10(ensemble), np.nan)
        if not np.isfinite(airmass).any():
            airmass = np.ones_like(magnitude)
        zero, slope = _clear_sky_line(airmass, magnitude)
        loss = magnitude - (zero + slope * airmass)
        fluxes = np.stack([np.where(records[i].saturated, np.nan, records[i].flux) for i in indexes])
        dispersion = np.full(len(indexes), np.nan)
        if fluxes.shape[1] >= 3:
            with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                relative = -2.5 * np.log10(fluxes / np.nanmedian(fluxes, axis=0))
                centred = relative - np.nanmedian(relative, axis=1, keepdims=True)
                dispersion = 1.4826 * np.nanmedian(np.abs(centred), axis=1)
        typical = float(np.nanmedian(dispersion)) if np.isfinite(dispersion).any() else np.nan
        counts = {"cloud": 0, "patchy cloud": 0, "low altitude": 0}
        for position, frame_index in enumerate(indexes):
            flag = "clear"
            if np.isfinite(loss[position]) and loss[position] > CLOUD_LOSS_MAG:
                flag = "cloud"
            elif np.isfinite(dispersion[position]) and dispersion[position] > max(3.0 * typical, 0.03):
                flag = "patchy cloud"
            elif np.isfinite(airmass[position]) and airmass[position] > LOW_ALTITUDE_AIRMASS:
                flag = "low altitude"
            if flag in counts:
                counts[flag] += 1
            for measurements in measurements_by_target:
                item = measurements[frame_index]
                item.transparency_loss_mag = _finite_or_none(loss[position])
                item.comparison_dispersion_mag = _finite_or_none(dispersion[position])
                item.sky_flag = flag
        label = f" ({filter_name})" if filter_name else ""
        log(f"Sky conditions{label}: clear-sky extinction {slope:.3f} mag/airmass from the brightest frames; "
            f"{counts['cloud']} frame(s) lose more than {CLOUD_LOSS_MAG:.2f} mag beyond extinction (cloud), "
            f"{counts['patchy cloud']} show uneven dimming of the comparison stars (patchy cloud), "
            f"{counts['low altitude']} more are above airmass {LOW_ALTITUDE_AIRMASS:g}. Flags are in the "
            "sky_flag column; no frame was removed.")


def run_pipeline(
    config: PipelineConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    """Calibrate, align and measure in one pass; frames given as ``<tarball>::<member>`` are extracted for the run."""
    roles = [role for role in ("darks", "flats", "dark_flats", "biases", "lights") if hasattr(config, role)]
    inputs = [path for role in roles for path in getattr(config, role)]
    if not any(is_member_path(path) for path in inputs):
        return _run_pipeline(config, log, progress)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with extracted_inputs(inputs, config.output_dir / RAW_EXTRACTION_DIR, log) as mapping:
        staged = replace(config, **{role: [resolve_archive_path(path, mapping) for path in getattr(config, role)]
                                    for role in roles})
        return _run_pipeline(staged, log, progress)


def _run_pipeline(
    config: PipelineConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    if not config.lights:
        raise ValueError("At least one light frame is required")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    calibrated_dir = config.output_dir / "calibrated"
    aligned_dir = config.output_dir / "aligned"
    diagnostics_dir = config.output_dir / "diagnostics"
    if config.save_intermediates:
        calibrated_dir.mkdir(exist_ok=True)
        aligned_dir.mkdir(exist_ok=True)
    if config.generate_diagnostics:
        diagnostics_dir.mkdir(exist_ok=True)

    if not config.lights:
        raise ValueError("At least one light frame is required")
    detail = verbose_logger(log, config.verbose)
    validate_calibration_metadata(config.darks, config.flats, config.lights, log, config.dark_flats)
    log("Starting calibration matrix assembly")
    light_shape = read_fits(config.lights[0])[0].shape
    dark_header: dict[str, object] = {}
    master_dark = create_master_dark(config.darks, log, light_shape, detail=detail, provenance=dark_header)
    master_bias = bias_header = None
    if config.biases:
        bias_cards: dict[str, object] = {}
        master_bias = create_master_bias(config.biases, log, detail, provenance=bias_cards)
        if master_bias.shape != light_shape:
            raise ValueError("Bias frames do not match the light image size")
        write_fits(config.output_dir / "master_bias.fits", master_bias, header=bias_cards)
        bias_header = fits.getheader(config.biases[0])
    flat_header = {}
    master_flat = create_master_flat(config.flats, master_dark, log, dark_paths=config.darks, provenance=flat_header,
                                     dark_flat_paths=config.dark_flats, masters_dir=config.output_dir / 'masters',
                                     detail=detail, master_bias=master_bias, bias_header=bias_header)
    write_fits(config.output_dir / "master_dark.fits", master_dark, header=dark_header)
    write_fits(config.output_dir / "master_flat.fits", master_flat, header=flat_header)
    log(
        "Calibration engine ready: "
        + ("optional C++ accelerator" if native_core.accelerated else "Python/numpy core")
    )

    reference: np.ndarray | None = None
    reference_header = None
    registration_reference = None
    targets = config.targets or [config.target]
    measurements_by_target: list[list[PhotometryMeasurement]] = [
        [] for _ in targets
    ]
    diagnostic_inputs: list[DiagnosticInput] = []
    resolved_targets: list[StarPosition] = []
    resolved_comparisons: list[StarPosition] = []
    blends = _Blends({})
    total_frames = len(config.lights)
    notes = _RunNotes(log)
    options = _FrameOptions.from_config(
        config, _dark_rate_adu(master_dark, dark_header.get("EXPTIME"), master_bias) if config.darks else None)
    records: list[_FrameComparisons] = []
    timings: list[_FrameTiming] = []
    wcs_header = pointing_header = None
    for index, light_path in enumerate(config.lights):
        log(f"Calibrating light {index + 1:03d}/{total_frames:03d}: {light_path.name}")
        calibrated, header = calibrate_light(light_path, master_dark, master_flat, detail=detail)
        if config.solve_wcs:
            header = ensure_wcs(
                light_path,
                header,
                config.solve_field_executable,
                config.output_dir,
                log,
                detail,
            )
        if config.save_intermediates:
            write_fits(calibrated_dir / light_path.name, calibrated, header)

        shift_x = 0.0
        shift_y = 0.0
        registration = FrameAlignment()
        aligned = calibrated
        if reference is None:
            reference = calibrated
            reference_header = header.copy()
            registration_reference = prepare_translation_reference(reference)
            log("Pinned first calibrated light as alignment reference")
        elif config.align_frames:
            registration = estimate_alignment(registration_reference, calibrated, log=detail)
            shift_x, shift_y = registration.shift_x, registration.shift_y
            if not registration.reliable:
                log(f"Skipping {light_path.name}: ambiguous star-pattern alignment")
                progress(0.86 * (index + 1) / total_frames)
                continue
            aligned = apply_alignment(calibrated, registration)
            log(f"Aligned {light_path.name}: dx={shift_x:+.2f}, dy={shift_y:+.2f}, {registration.describe()}")
        header = registration.write_header(propagate_celestial_wcs(header, reference_header), config.align_frames)
        header["ALNREF"] = config.lights[0].name
        if config.save_intermediates:
            write_fits(aligned_dir / light_path.name, aligned, header)

        if not resolved_targets:
            resolved_targets, resolved_comparisons = _resolve_photometry_sources(
                aligned, targets, config.comparisons, log
            )
            if config.psf_deblend:
                resolved_targets, resolved_comparisons, blends = _blend_map(
                    aligned, resolved_targets, resolved_comparisons, log)
        # Measure the unresampled calibrated pixels at the inverse-mapped star
        # positions; resampling would correlate noise and bias the errors.
        def detector(stars):
            return [StarPosition(star.label, *registration.detector_position(star.x, star.y, calibrated.shape))
                    for star in stars]

        frame_targets = detector(resolved_targets)
        frame_comparisons = detector(resolved_comparisons)
        frame_neighbours = {label: detector(group) for label, group in blends.neighbours.items()}
        frame_psf_stars = detector(blends.psf_stars)
        for target_measurements, measurement in zip(
            measurements_by_target,
            _measure_targets_frame(
                calibrated,
                header,
                light_path.name,
                index + 1,
                frame_targets,
                frame_comparisons,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                shift_x,
                shift_y,
                infer_filter_name(light_path, header),
                options=options,
                raw_pixels=_RawPixels(light_path),
                notes=notes,
                comparison_records=records,
                neighbours=frame_neighbours,
                shape_stars=blends.shape_stars,
                psf_stars=frame_psf_stars,
            ),
        ):
            measurement.measurement_pixels = "calibrated_detector"
            target_measurements.append(measurement)
        timings.append(_frame_timing(header))
        if wcs_header is None and header_has_wcs_hint(header) and header_has_wcs(header):
            wcs_header = header
        if pointing_header is None and header_pointing(header) is not None:
            pointing_header = header
        if config.generate_diagnostics:
            stored_path = aligned_dir / light_path.name if config.save_intermediates else None
            diagnostic_inputs.append(
                (
                    light_path.name,
                    stored_path,
                    None if stored_path is not None else aligned.copy(),
                )
            )
        progress(0.86 * (index + 1) / total_frames)

    if not resolved_targets:
        raise ValueError("No aligned frame was available for photometry")
    target_timing = _finish_targets(resolved_targets, measurements_by_target, records, timings,
                                    wcs_header, pointing_header, notes)
    target_results = []
    psf_cache: dict = {}  # each frame's PSF, shared by every target's diagnostics
    for target_index, (target, measurements) in enumerate(
        zip(resolved_targets, measurements_by_target)
    ):
        rms_confirmation = None
        detrend_details = None
        if config.workflow_mode == "exoplanet_transit":
            log(
                "Detrending exoplanet target "
                f"{target.label}: method={config.detrend_method}, "
                f"polynomial_degree={config.detrend_polynomial_degree}, "
                f"airmass_regressor={config.detrend_airmass}, "
                f"frames={len(measurements)}"
            )
            detrend_details = _apply_exoplanet_detrending(
                measurements,
                config.detrend_method,
                config.detrend_polynomial_degree,
                config.detrend_airmass,
            )
            log(f"Detrending details for {target.label}: {_format_detrend_details(detrend_details)}")
            rms_confirmation = _build_rms_confirmation(
                config.output_dir,
                target,
                resolved_comparisons,
                config.aperture_radius,
            )
        segment_start = 0.86 + 0.14 * target_index / len(resolved_targets)
        segment_end = 0.86 + 0.14 * (target_index + 1) / len(resolved_targets)
        target_results.append(
            _write_target_products(
                config.output_dir,
                target,
                resolved_comparisons,
                measurements,
                diagnostic_inputs,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                config.generate_diagnostics,
                progress,
                segment_start,
                segment_end,
                target_index,
                len(resolved_targets),
                config.workflow_mode,
                rms_confirmation,
                detrend_details,
                timing=target_timing[target_index],
                blends=blends,
                psf_cache=psf_cache,
            )
        )
    if not config.generate_diagnostics:
        progress(1.0)
    primary = target_results[0]
    log(
        f"Photometry complete: {len(target_results)} science target(s) written under "
        f"{config.output_dir}"
    )
    return _archive_photometry_if_configured(config, {
        **primary,
        "target_results": target_results,
        "targets": [asdict(target) for target in resolved_targets],
        "output_dir": str(config.output_dir.resolve()),
        "native_acceleration": native_core.accelerated,
        "comparisons": [asdict(star) for star in resolved_comparisons],
        "psf_blends": blends.summary or {},
        "workflow_mode": config.workflow_mode,
        "detrend_method": config.detrend_method if config.workflow_mode == "exoplanet_transit" else None,
        "detrend_polynomial_degree": config.detrend_polynomial_degree if config.workflow_mode == "exoplanet_transit" else None,
        "filter_names": _result_filter_names(target_results),
    }, log)


def run_aligned_photometry(
    config: PipelineConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    """Photometry of aligned exposures; raw lights kept in tarballs are extracted for the run's saturation guard."""
    manifest_path = config.output_dir / "calibration_manifest.json"
    frames = json.loads(manifest_path.read_text()).get("frames", []) if manifest_path.exists() else []
    measured = {str(Path(path).resolve()) for path in config.lights}
    archived = [frame["source"] for frame in frames
                if frame.get("source") and is_member_path(frame["source"])
                and frame.get("aligned") and str(Path(frame["aligned"]).resolve()) in measured]
    if not archived:
        return _run_aligned_photometry(config, log, progress)
    with extracted_inputs(archived, config.output_dir / RAW_EXTRACTION_DIR, log) as raw_files:
        return _run_aligned_photometry(config, log, progress, raw_files)


def _run_aligned_photometry(
    config: PipelineConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
    raw_files: dict[str, Path] | None = None,
) -> dict[str, object]:
    if not config.lights:
        raise ValueError("At least one aligned light frame is required")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log("Measuring individual exposures; using calibrated detector pixels when available, with star coordinates mapped through alignment")
    targets = config.targets or [config.target]
    measurements_by_target: list[list[PhotometryMeasurement]] = [
        [] for _ in targets
    ]
    diagnostic_inputs: list[DiagnosticInput] = []
    total_frames = len(config.lights)
    comparison_series = []
    manifest_path = config.output_dir / "calibration_manifest.json"
    reviewed_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    suggestions = {}
    try:
        if reviewed_manifest.get("frames"):
            suggestions = quality_predictions(config.output_dir, reviewed_manifest["frames"])
    except (ValueError, TypeError, KeyError, OSError) as exc:
        log(f"Optional quality model unavailable; photometry continues: {exc}")
    source_frame, _ = read_fits(config.lights[0])
    source_lock_frame = source_frame
    stack_path = config.output_dir / "aligned_stack.fits"
    log(f"Source-lock stack candidate: {stack_path} // exists={stack_path.exists()}")
    if stack_path.exists():
        stack_frame, _ = read_fits(stack_path)
        if stack_frame.shape == source_frame.shape:
            source_lock_frame = stack_frame
            log(f"Using aligned stack for source locking: {stack_path.name}")
        else:
            log(
                "Ignoring aligned stack for source locking because its dimensions "
                "do not match the aligned lights"
            )
    resolved_targets, resolved_comparisons = _resolve_photometry_sources(
        source_lock_frame, targets, config.comparisons, log
    )
    blends = _Blends({})
    if config.psf_deblend:
        resolved_targets, resolved_comparisons, blends = _blend_map(
            source_lock_frame, resolved_targets, resolved_comparisons, log)
    raw_sources = {
        str(Path(frame["aligned"]).resolve()): resolve_archive_path(frame["source"], raw_files or {})
        for frame in reviewed_manifest.get("frames", [])
        if frame.get("aligned") and frame.get("source")
    }
    notes = _RunNotes(log)
    options = _FrameOptions.from_config(
        config, _stored_dark_rate(config.output_dir) if config.dark_current is None else None)
    records: list[_FrameComparisons] = []
    timings: list[_FrameTiming] = []
    wcs_header = pointing_header = None
    for index, light_path in enumerate(config.lights):
        aligned, header = read_fits(light_path)
        if ((config.output_dir / "calibrated" / light_path.name).exists()
                and header.get("ALNVER") != ALIGNMENT_VERSION):
            raise ValueError("Run Execute Calibration to rebuild older alignment before photometry; "
                             "meridian-flip registration metadata is missing.")
        if not bool(header.get("ALNOK", True)):
            log(f"Skipping {light_path.name}: ambiguous star-pattern alignment")
            continue
        filter_name = infer_filter_name(light_path, header)
        measurement_data = aligned
        frame_targets, frame_comparisons = resolved_targets, resolved_comparisons
        frame_neighbours, frame_psf_stars = blends.neighbours, blends.psf_stars
        detector_path = config.output_dir / "calibrated" / light_path.name
        pixel_basis = "aligned"
        if detector_path.exists():
            measurement_data, _ = read_fits(detector_path)
            if measurement_data.shape != aligned.shape:
                raise ValueError(f"Calibrated and aligned dimensions differ: {light_path.name}")
            frame_targets = _detector_stars(resolved_targets, header, measurement_data.shape)
            frame_comparisons = _detector_stars(resolved_comparisons, header, measurement_data.shape)
            frame_neighbours = _frame_neighbours(blends.neighbours, header, measurement_data.shape)
            frame_psf_stars = _detector_stars(blends.psf_stars, header, measurement_data.shape)
            pixel_basis = "calibrated_detector"
        raw_pixels = None
        raw_path = raw_sources.get(str(light_path.resolve()))
        # Raw pixels are detector pixels, so the registration must be current
        # to map aligned coordinates onto them.
        if raw_path is not None and raw_path.exists() and header.get("ALNVER") == ALIGNMENT_VERSION:
            raw_pixels = _RawPixels(raw_path, None if pixel_basis == "calibrated_detector"
                                    else FrameAlignment.from_header(header))
        log(f"Measuring exposure {index + 1:03d}/{total_frames:03d} ({pixel_basis}): {light_path.name}")
        for target_measurements, measurement in zip(
            measurements_by_target,
            _measure_targets_frame(
                measurement_data,
                header,
                light_path.name,
                index + 1,
                frame_targets,
                frame_comparisons,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                shift_x=float(header.get("ALNSDX", 0)),
                shift_y=float(header.get("ALNSDY", 0)),
                filter_name=filter_name,
                comparison_series=comparison_series,
                options=options,
                raw_pixels=raw_pixels,
                notes=notes,
                comparison_records=records,
                neighbours=frame_neighbours,
                shape_stars=blends.shape_stars,
                psf_stars=frame_psf_stars,
            ),
        ):
            measurement.measurement_pixels = pixel_basis
            advice = suggestions.get(str(light_path.resolve()), {})
            measurement.ai_reject_score = advice.get("reject_score")
            measurement.ai_quality_suggestion = advice.get("suggestion")
            target_measurements.append(measurement)
        timings.append(_frame_timing(header))
        if wcs_header is None and header_has_wcs_hint(header) and header_has_wcs(header):
            wcs_header = header
        if pointing_header is None and header_pointing(header) is not None:
            pointing_header = header
        if config.generate_diagnostics:
            diagnostic_inputs.append((light_path.name, light_path, None))
        progress(0.72 * (index + 1) / total_frames)
    target_timing = _finish_targets(resolved_targets, measurements_by_target, records, timings,
                                    wcs_header, pointing_header, notes)
    target_results = []
    psf_cache: dict = {}  # each frame's PSF, shared by every target's diagnostics
    for target_index, (target, measurements) in enumerate(
        zip(resolved_targets, measurements_by_target)
    ):
        rms_confirmation = None
        detrend_details = None
        if config.workflow_mode == "exoplanet_transit":
            log(
                "Detrending exoplanet target "
                f"{target.label}: method={config.detrend_method}, "
                f"polynomial_degree={config.detrend_polynomial_degree}, "
                f"airmass_regressor={config.detrend_airmass}, "
                f"frames={len(measurements)}"
            )
            detrend_details = _apply_exoplanet_detrending(
                measurements,
                config.detrend_method,
                config.detrend_polynomial_degree,
                config.detrend_airmass,
            )
            log(f"Detrending details for {target.label}: {_format_detrend_details(detrend_details)}")
            rms_confirmation = _build_rms_confirmation(
                config.output_dir,
                target,
                resolved_comparisons,
                config.aperture_radius,
            )
        segment_start = 0.72 + 0.28 * target_index / len(resolved_targets)
        segment_end = 0.72 + 0.28 * (target_index + 1) / len(resolved_targets)
        target_results.append(
            _write_target_products(
                config.output_dir,
                target,
                resolved_comparisons,
                measurements,
                diagnostic_inputs,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                config.generate_diagnostics,
                progress,
                segment_start,
                segment_end,
                target_index,
                len(resolved_targets),
                config.workflow_mode,
                rms_confirmation,
                detrend_details,
                comparison_series,
                timing=target_timing[target_index],
                blends=blends,
                psf_cache=psf_cache,
            )
        )
    if not config.generate_diagnostics:
        progress(1.0)
    primary = target_results[0]
    log(
        f"Photometry complete: {len(target_results)} science target(s) written under "
        f"{config.output_dir}"
    )
    return _archive_photometry_if_configured(config, {
        **primary,
        "target_results": target_results,
        "targets": [asdict(target) for target in resolved_targets],
        "output_dir": str(config.output_dir.resolve()),
        "native_acceleration": native_core.accelerated,
        "comparisons": [asdict(star) for star in resolved_comparisons],
        "psf_blends": blends.summary or {},
        "workflow_mode": config.workflow_mode,
        "detrend_method": config.detrend_method if config.workflow_mode == "exoplanet_transit" else None,
        "detrend_polynomial_degree": config.detrend_polynomial_degree if config.workflow_mode == "exoplanet_transit" else None,
        "filter_names": _result_filter_names(target_results),
    }, log)
