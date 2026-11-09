from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS

from .native import native_core

Progress = Callable[[float], None]
FrameMeasurements = Callable[
    [list[dict[str, float]], Progress],
    tuple[list[list[float]], list[list[float]]],
]


def _robust_sigma(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    median = float(np.median(finite))
    return float(1.4826 * np.median(np.abs(finite - median)))


def _finite_median(values, axis=None):
    """Missing coverage stays missing, without all-NaN reduction warnings."""
    return np.ma.median(np.ma.masked_invalid(values), axis=axis).filled(np.nan)


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(valid) < 4:
        return 0.0
    left_valid = left[valid]
    right_valid = right[valid]
    if np.std(left_valid) < 1e-12 or np.std(right_valid) < 1e-12:
        return 0.0
    return float(np.corrcoef(left_valid, right_valid)[0, 1])


def _aperture_flux(
    data: np.ndarray,
    x: float,
    y: float,
    aperture_radius: float = 6.0,
    annulus_inner: float = 9.0,
    annulus_outer: float = 13.0,
) -> float:
    flux, _ = native_core.aperture_photometry(
        data, x, y, aperture_radius, annulus_inner, annulus_outer
    )
    return flux


def _source_fwhm(data: np.ndarray, x: float, y: float, radius: int = 6) -> float:
    return native_core.source_fwhm(data, x, y, radius)


def _looks_saturated(data: np.ndarray, x: float, y: float) -> bool:
    x_center, y_center = int(round(x)), int(round(y))
    stamp = np.asarray(
        data[max(0, y_center - 2) : y_center + 3, max(0, x_center - 2) : x_center + 3],
        dtype=np.float64,
    )
    if stamp.size < 9:
        return True
    maximum = float(np.nanmax(stamp))
    if not np.isfinite(maximum) or maximum <= 0:
        return True
    return bool(np.count_nonzero(stamp >= maximum * 0.995) >= 4)


def create_rms_map(aligned_images: list[np.ndarray], aligned_stack: np.ndarray) -> np.ndarray:
    cube = np.stack(aligned_images)
    residuals = cube - aligned_stack
    return np.sqrt(np.mean(residuals**2, axis=0))


def detect_stack_sources(
    aligned_stack: np.ndarray,
    limit: int = 400,
    threshold_sigma: float = 8.0,
    minimum_separation: int = 9,
) -> list[dict[str, float]]:
    finite_stack = aligned_stack[np.isfinite(aligned_stack)]
    if finite_stack.size == 0:
        return []
    fill_value = float(np.median(finite_stack))
    finite_input = np.isfinite(aligned_stack)
    smoothed = gaussian_filter(
        np.where(finite_input, aligned_stack, fill_value),
        sigma=1.2,
    )
    finite = smoothed[np.isfinite(smoothed)]
    if finite.size == 0:
        return []
    median = float(np.median(finite))
    robust_sigma = _robust_sigma(finite)
    robust_sigma = max(robust_sigma, 1e-12)
    threshold = median + threshold_sigma * robust_sigma
    local_maximum = smoothed == maximum_filter(smoothed, size=minimum_separation)
    border = minimum_separation
    valid = local_maximum & finite_input & np.isfinite(smoothed) & (smoothed >= threshold)
    valid[:border, :] = False
    valid[-border:, :] = False
    valid[:, :border] = False
    valid[:, -border:] = False
    yy, xx = np.nonzero(valid)
    return sorted(
        (
            {
                "x": float(x),
                "y": float(y),
                "stack_peak": float(smoothed[y, x]),
                "source_snr": float((smoothed[y, x] - median) / robust_sigma),
            }
            for y, x in zip(yy, xx)
        ),
        key=lambda item: item["source_snr"],
        reverse=True,
    )[:limit]


def _background_metrics(
    data: np.ndarray,
    sources: list[dict[str, float]],
    source_mask_radius: float = 8.0,
    maximum_compact_fwhm: float = 5.5,
) -> tuple[float | None, float | None]:
    """Measure sky level and spread after masking compact stellar sources."""
    image = np.asarray(data)
    finite = np.isfinite(image)
    if not np.any(finite):
        return None, None
    background = finite.copy()
    for source in sources:
        source_fwhm = _source_fwhm(image, source["x"], source["y"])
        if not np.isfinite(source_fwhm) or source_fwhm > maximum_compact_fwhm:
            continue
        x, y = float(source["x"]), float(source["y"])
        x0 = max(0, int(np.floor(x - source_mask_radius)))
        x1 = min(image.shape[1], int(np.ceil(x + source_mask_radius)) + 1)
        y0 = max(0, int(np.floor(y - source_mask_radius)))
        y1 = min(image.shape[0], int(np.ceil(y + source_mask_radius)) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        background[y0:y1, x0:x1] &= (
            (xx - x) ** 2 + (yy - y) ** 2 > source_mask_radius**2
        )
    values = image[background]
    if values.size < max(64, int(np.count_nonzero(finite) * 0.1)):
        values = image[finite]
    return float(np.median(values)), float(np.std(values))


def measure_frame_quality(data: np.ndarray) -> dict[str, float | int | None]:
    """Return inexpensive per-light metrics suitable for review flags."""
    finite_values = np.asarray(data)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return {
            "background_median": None,
            "background_std": None,
            "detected_sources": 0,
            "median_fwhm": None,
            "stellar_flux": None,
            "quality_version": 2,
        }
    # Remove broad gradients only for detection; photometry uses original pixels.
    fill = float(np.median(finite_values))
    detection = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=fill)
    detection = detection - gaussian_filter(detection, sigma=12.0)
    sources = detect_stack_sources(detection, limit=2000, threshold_sigma=5.0)
    fluxes = sorted((float(_aperture_flux(data, s["x"], s["y"])) for s in sources[:80]), reverse=True)
    fluxes = [f for f in fluxes if np.isfinite(f) and f > 0]
    stellar_flux = float(np.median(fluxes[:20])) if len(fluxes) >= 5 else None
    background_median, background_std = _background_metrics(data, sources[:250])
    source_fwhm = np.asarray(
        [_source_fwhm(data, source["x"], source["y"]) for source in sources[:80]],
        dtype=np.float64,
    )
    finite_fwhm = source_fwhm[np.isfinite(source_fwhm)]
    return {
        "background_median": background_median,
        "background_std": background_std,
        "detected_sources": len(sources),
        "stellar_flux": stellar_flux,
        "quality_version": 2,
        "median_fwhm": float(np.median(finite_fwhm)) if finite_fwhm.size else None,
    }


def measure_source_metrics(
    image: np.ndarray,
    sources: list[dict[str, float]],
) -> tuple[list[float], list[float]]:
    """Measure scout aperture fluxes and FWHM values for one aligned frame."""
    return (
        [_aperture_flux(image, source["x"], source["y"]) for source in sources],
        [_source_fwhm(image, source["x"], source["y"]) for source in sources],
    )


def recommend_aperture_settings(
    image: np.ndarray,
    sources: list[dict[str, object]],
) -> dict[str, object]:
    """Recommend an aperture and sky annulus from selected stellar FWHM values."""

    def round_half_pixel(value: float) -> float:
        return round(value * 2.0) / 2.0

    measured: list[dict[str, object]] = []
    for index, source in enumerate(sources, start=1):
        x = float(source["x"])
        y = float(source["y"])
        fwhm = _source_fwhm(image, x, y, radius=10)
        if not np.isfinite(fwhm) or fwhm <= 0:
            continue
        measured.append(
            {
                "label": str(source.get("label") or f"SOURCE-{index:02d}"),
                "x": x,
                "y": y,
                "fwhm": float(fwhm),
            }
        )
    if not measured:
        raise ValueError("No measurable stellar source found at the selected positions")

    median_fwhm = float(np.median([float(source["fwhm"]) for source in measured]))
    aperture_radius = round_half_pixel(max(3.0, median_fwhm * 2.5))
    annulus_inner = round_half_pixel(max(aperture_radius + 2.0, median_fwhm * 3.75))
    annulus_outer = round_half_pixel(max(annulus_inner + 2.0, median_fwhm * 5.0))
    return {
        "selected_source_count": len(sources),
        "measured_source_count": len(measured),
        "median_fwhm": median_fwhm,
        "aperture_radius": aperture_radius,
        "annulus_inner": annulus_inner,
        "annulus_outer": annulus_outer,
        "sources": measured,
    }


def vet_variable_sources(
    aligned_images: Collection[np.ndarray],
    aligned_stack: np.ndarray,
    rms_map: np.ndarray,
    limit: int = 30,
    source_limit: int = 120,
    progress: Progress = lambda _: None,
    frame_measurements: FrameMeasurements | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Measure stack-detected stars and conservatively flag likely variables."""
    sources = detect_stack_sources(aligned_stack, limit=source_limit)
    frame_count = len(aligned_images)
    if not sources:
        progress(1.0)
        return [], {"stack_sources": 0, "likely_variables": 0, "review_sources": 0}

    if frame_measurements is None:
        frame_fluxes: list[list[float]] = []
        frame_source_fwhm: list[list[float]] = []
        for frame_index, image in enumerate(aligned_images):
            fluxes, fwhm = measure_source_metrics(image, sources)
            frame_fluxes.append(fluxes)
            frame_source_fwhm.append(fwhm)
            progress((frame_index + 1) / frame_count * 0.5)
    else:
        frame_fluxes, frame_source_fwhm = frame_measurements(
            sources, lambda value: progress(value * 0.5)
        )
    flux_matrix = np.asarray(frame_fluxes, dtype=np.float64).T
    source_fwhm_matrix = np.asarray(frame_source_fwhm, dtype=np.float64).T
    source_medians = _finite_median(flux_matrix, axis=1)
    valid_source = np.isfinite(source_medians) & (source_medians > 0)
    sources = [source for source, valid in zip(sources, valid_source) if valid]
    flux_matrix = flux_matrix[valid_source]
    source_fwhm_matrix = source_fwhm_matrix[valid_source]
    source_medians = source_medians[valid_source]
    if not sources:
        progress(1.0)
        return [], {"stack_sources": 0, "likely_variables": 0, "review_sources": 0}

    ratios = flux_matrix / source_medians[:, None]
    transparency = _finite_median(ratios, axis=0)
    # Do not let a candidate dilute its own signal in the reference ensemble.
    normalized_flux = np.full_like(ratios, np.nan)
    for index in range(len(sources)):
        others = np.delete(ratios, index, axis=0)
        if others.size:
            reference = _finite_median(others, axis=0)
            np.divide(ratios[index], reference, out=normalized_flux[index],
                      where=np.isfinite(reference) & (reference > 0))
    fractional_scatter = np.asarray(
        [_robust_sigma(light_curve - 1.0) for light_curve in normalized_flux]
    )
    scatter_floor = float(np.nanmedian(fractional_scatter))
    scatter_width = max(_robust_sigma(fractional_scatter), scatter_floor * 0.15, 1e-6)
    # Compare stars of similar brightness; the noise floor is magnitude-dependent.
    scores = []
    for index, flux in enumerate(source_medians):
        peers = np.argsort(np.abs(np.log(source_medians / flux)))
        peers = peers[peers != index][:20]
        values = fractional_scatter[peers]
        floor = float(np.nanmedian(values)) if values.size else scatter_floor
        width = max(_robust_sigma(values), floor * 0.15, 1e-6)
        scores.append(float((fractional_scatter[index] - floor) / width))

    frame_fwhm = _finite_median(source_fwhm_matrix[: min(len(sources), 40)], axis=0)
    valid_fwhm = frame_fwhm[np.isfinite(frame_fwhm)]
    fwhm_span = float(np.ptp(valid_fwhm)) if valid_fwhm.size else 0.0
    rms_finite = rms_map[np.isfinite(rms_map)]
    rms_median = float(np.median(rms_finite)) if rms_finite.size else 0.0
    rms_width = max(_robust_sigma(rms_finite), 1e-12)

    reviewed: list[dict[str, object]] = []
    for source, light_curve, scatter, source_fwhm, score in zip(
        sources, normalized_flux, fractional_scatter, source_fwhm_matrix, scores
    ):
        x = float(source["x"])
        y = float(source["y"])
        focus_correlation = _safe_correlation(light_curve, frame_fwhm)
        local_fwhm_correlation = _safe_correlation(light_curve, source_fwhm)
        rms_value = float(rms_map[int(round(y)), int(round(x))])
        rms_snr = float((rms_value - rms_median) / rms_width)
        variability_score = score
        flags: list[str] = []
        focus_correlated = (
            fwhm_span >= 0.15
            and max(abs(focus_correlation), abs(local_fwhm_correlation)) >= 0.65
        )
        if focus_correlated:
            flags.append("focus_correlated")
        if _looks_saturated(aligned_stack, x, y):
            flags.append("possible_saturation")
        if frame_count < 8:
            flags.append("short_sequence")

        if len(sources) < 5:
            flags.append("small_comparison_ensemble")
        if np.count_nonzero(np.isfinite(light_curve)) < max(8, frame_count * 0.8):
            flags.append("insufficient_valid_measurements")
        strong_excess = variability_score >= 4.0
        moderate_excess = variability_score >= 2.5
        if strong_excess and not flags:
            status = "likely_variable"
        elif moderate_excess or focus_correlated:
            status = "review"
        else:
            continue
        reviewed.append(
            {
                **source,
                "status": status,
                "x": x,
                "y": y,
                "fractional_scatter": float(scatter),
                "variability_score": variability_score,
                "rms": rms_value,
                "rms_snr": rms_snr,  # Legacy name: robust image contrast, not statistical S/N.
                "rms_contrast": rms_snr,
                "focus_correlation": focus_correlation,
                "local_fwhm_correlation": local_fwhm_correlation,
                "flags": flags,
            }
        )
    reviewed.sort(
        key=lambda item: (
            item["status"] != "likely_variable",
            -float(item["variability_score"]),
        )
    )
    for index, candidate in enumerate(reviewed[:limit], start=1):
        candidate["rank"] = index
        candidate["label"] = f"VAR-{index:02d}"
    retained = reviewed[:limit]
    progress(1.0)
    return retained, {
        "stack_sources": len(sources),
        "likely_variables": sum(item["status"] == "likely_variable" for item in retained),
        "review_sources": sum(item["status"] == "review" for item in retained),
        "frame_count": frame_count,
        "median_fwhm": float(np.median(valid_fwhm)) if valid_fwhm.size else None,
        "fwhm_span": fwhm_span,
        "transparency_span": float(np.nanmax(transparency) - np.nanmin(transparency)),
        "scatter_floor": scatter_floor,
    }


def attach_wcs_coordinates(
    candidates: list[dict[str, object]], header: fits.Header
) -> bool:
    """Attach RA/DEC identities in-place when the aligned stack has celestial WCS."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
        if not wcs.has_celestial:
            return False
        for candidate in candidates:
            sky = wcs.pixel_to_world(float(candidate["x"]), float(candidate["y"]))
            candidate["ra_deg"] = float(sky.ra.deg)
            candidate["dec_deg"] = float(sky.dec.deg)
        return True
    except Exception:
        return False


def _preview_data(data: np.ndarray, max_width: int = 1440) -> Image.Image:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        normalized = np.zeros(data.shape, dtype=np.float64)
    else:
        low, high = np.percentile(finite, [2, 99.5])
        if high <= low:
            high = low + 1.0
        normalized = np.clip((np.nan_to_num(data, nan=low) - low) / (high - low), 0.0, 1.0)
    grayscale = np.asarray(np.flipud(normalized) * 255.0, dtype=np.uint8)
    image = Image.fromarray(grayscale, mode="L")
    if image.width > max_width:
        height = max(1, round(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.BILINEAR)
    return image.convert("RGB")


def write_stack_preview(data: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _preview_data(data).save(path)
    return path


def write_rms_preview(
    rms_map: np.ndarray, candidates: list[dict[str, object]], path: Path
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = _preview_data(rms_map)
    draw = ImageDraw.Draw(image)
    scale_x = image.width / rms_map.shape[1]
    scale_y = image.height / rms_map.shape[0]
    for candidate in candidates:
        x = float(candidate["x"]) * scale_x
        y = image.height - float(candidate["y"]) * scale_y
        color = "#64f5d2" if candidate["status"] == "likely_variable" else "#ffc857"
        label = str(candidate.get("label") or candidate.get("rank") or "?")
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=color, width=3)
        text_box = draw.textbbox((x + 9, y - 7), label)
        draw.rectangle(
            (text_box[0] - 2, text_box[1] - 1, text_box[2] + 2, text_box[3] + 1),
            fill="#071019",
            outline=color,
        )
        draw.text((x + 9, y - 7), label, fill=color)
    if candidates:
        legend = ["RMS EXCESS-SCATTER SCOUT"]
        for candidate in candidates[:12]:
            status = "EXCESS" if candidate["status"] == "likely_variable" else "REVIEW"
            legend.append(
                f"{candidate.get('label', candidate.get('rank', '?'))}  "
                f"{status}  x={float(candidate['x']):.1f} y={float(candidate['y']):.1f}"
            )
        if len(candidates) > 12:
            legend.append(f"... +{len(candidates) - 12} MORE IN CANDIDATE LIST")
        line_height = 13
        width = min(image.width - 12, 260)
        height = 9 + len(legend) * line_height
        draw.rectangle((6, 6, 6 + width, 6 + height), fill="#071019", outline="#64f5d2")
        for index, line in enumerate(legend):
            draw.text(
                (11, 11 + index * line_height),
                line,
                fill="#64f5d2" if index == 0 else "#d9e6e8",
            )
    image.save(path)
    return path
