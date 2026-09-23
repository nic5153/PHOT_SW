from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .archive import sync_tree_to_archive
from .alignment import apply_translation, estimate_translation, prepare_translation_reference
from .calibration import calibrate_light, create_master_dark, create_master_flat
from .diagnostics import create_frame_diagnostic, create_light_curve_summary
from .fitsio import observation_jd, read_fits, write_fits
from .imaging import infer_filter_name
from .models import PhotometryMeasurement, PipelineConfig, StarPosition
from .native import native_core
from .photometry import measure_star
from .wcs_solver import ensure_wcs


Log = Callable[[str], None]
Progress = Callable[[float], None]
DiagnosticInput = tuple[str, Path | None, np.ndarray | None]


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


def _comparison_total(values: list[float]) -> float | None:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.sum(finite)) if finite else None


def _robust_sigma(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1e-6
    center = float(np.median(finite))
    return max(float(1.4826 * np.median(np.abs(finite - center))), 1e-6)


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
) -> list[PhotometryMeasurement]:
    comparison_measurements = [
        measure_star(aligned, star, aperture_radius, annulus_inner, annulus_outer)
        for star in comparisons
    ]
    comparison_aperture = _comparison_total(
        [item.aperture_flux for item in comparison_measurements]
    )
    comparison_psf = _comparison_total([item.psf_flux for item in comparison_measurements])
    measurements: list[PhotometryMeasurement] = []
    for target in targets:
        target_measurement = measure_star(
            aligned, target, aperture_radius, annulus_inner, annulus_outer
        )
        measurements.append(
            PhotometryMeasurement(
                frame=frame_name,
                index=index,
                filter_name=filter_name,
                jd=observation_jd(header),
                shift_x=shift_x,
                shift_y=shift_y,
                target_aperture_flux=target_measurement.aperture_flux,
                comparison_aperture_flux=comparison_aperture,
                relative_aperture_flux=_ratio(
                    target_measurement.aperture_flux, comparison_aperture
                ),
                target_psf_flux=target_measurement.psf_flux,
                comparison_psf_flux=comparison_psf,
                relative_psf_flux=_ratio(target_measurement.psf_flux, comparison_psf),
                target_fwhm=target_measurement.fwhm,
                target_background=target_measurement.background,
            )
        )
    return measurements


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
) -> list[str]:
    paths: list[str] = []
    for index, (frame_name, stored_path, inline_data) in enumerate(diagnostic_inputs):
        data = inline_data
        if data is None:
            if stored_path is None:
                raise ValueError(f"Diagnostic image unavailable for {frame_name}")
            data, _ = read_fits(stored_path)
        diagnostic_path = create_frame_diagnostic(
            data,
            frame_name,
            target,
            comparisons,
            aperture_radius,
            annulus_inner,
            annulus_outer,
            diagnostics_dir / f"{Path(frame_name).stem}_diagnostic.png",
            measurements=measurements,
            active_frame_index=index,
            workflow_mode=workflow_mode,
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


def _polynomial_baseline(
    x_values: np.ndarray,
    y_values: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, dict[str, object]]:
    baseline = np.full(y_values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values) & (y_values > 0)
    if not np.any(finite):
        return baseline, {"fit_points": 0, "degree": degree}
    median = float(np.nanmedian(y_values[finite]))
    fit_mask = finite & _detrend_fit_mask(y_values, degree)
    fit_points = int(np.count_nonzero(fit_mask))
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
) -> tuple[np.ndarray, dict[str, object]]:
    baseline = np.full(y_values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x_values) & np.isfinite(y_values) & (y_values > 0)
    if not np.any(finite):
        return baseline, {"fit_points": 0, "degree": degree, "window": 0}
    median = float(np.nanmedian(y_values[finite]))
    fit_mask = finite & _detrend_fit_mask(y_values, degree)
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
) -> tuple[np.ndarray, dict[str, object]]:
    if method == "svg":
        return _svg_baseline(x_values, y_values, degree)
    return _polynomial_baseline(x_values, y_values, degree)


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
        parts.append(suffix)
    return " // ".join(parts) if parts else "no usable filter groups"


def _apply_exoplanet_detrending(
    measurements: list[PhotometryMeasurement],
    method: str = "polynomial",
    polynomial_degree: int = 1,
) -> dict[str, object]:
    method = "svg" if method == "svg" else "polynomial"
    polynomial_degree = max(0, min(int(polynomial_degree), 5))
    groups: dict[str, list[int]] = {}
    for index, measurement in enumerate(measurements):
        groups.setdefault(measurement.filter_name or "DEFAULT", []).append(index)
    details: dict[str, object] = {
        "method": method,
        "polynomial_degree": polynomial_degree,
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
        aperture_baseline, aperture_details = _detrend_baseline(
            x_values,
            aperture,
            method,
            polynomial_degree,
        )
        psf_baseline, psf_details = _detrend_baseline(
            x_values,
            psf,
            method,
            polynomial_degree,
        )
        group_details[filter_name] = {
            "frames": len(group),
            "aperture": aperture_details,
            "psf": psf_details,
        }
        for local_index, measurement in enumerate(group):
            baseline = aperture_baseline[local_index]
            if np.isfinite(baseline):
                measurement.detrend_baseline = float(baseline)
            if np.isfinite(aperture[local_index]) and np.isfinite(aperture_baseline[local_index]):
                measurement.relative_aperture_detrended_flux = float(
                    aperture[local_index] / aperture_baseline[local_index]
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
        "evidence_level": _rms_evidence_level(target_percentile, comparison_ratio),
        "interpretation": (
            "RMS image shows excess scatter at the transit target relative to the field"
            if _rms_evidence_level(target_percentile, comparison_ratio) in {"strong", "moderate"}
            else "RMS image does not show strong excess scatter at the transit target"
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
) -> dict[str, object]:
    target_root = (
        output_dir
        if target_count == 1
        else output_dir / "targets" / _target_directory_name(target, target_index)
    )
    target_root.mkdir(parents=True, exist_ok=True)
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
    summary_path = target_root / "light_curve_summary.png"
    if generate_diagnostics:
        create_light_curve_summary(measurements, summary_path, workflow_mode=workflow_mode)
    return {
        "measurements": [item.to_dict() for item in measurements],
        "csv": str(csv_path.resolve()),
        "json": str(json_path.resolve()),
        "summary_plot": str(summary_path.resolve()) if generate_diagnostics else None,
        "diagnostic_images": diagnostic_paths,
        "target": asdict(target),
        "filter_names": _filter_names(measurements),
        "workflow_mode": workflow_mode,
        "detrended": workflow_mode == "exoplanet_transit",
        "detrend_method": detrend_details.get("method") if detrend_details else None,
        "detrend_details": detrend_details,
        "rms_confirmation": rms_confirmation,
    }


def run_pipeline(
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

    log("Starting calibration matrix assembly")
    master_dark = create_master_dark(config.darks, log)
    master_flat = create_master_flat(config.flats, master_dark, log)
    write_fits(config.output_dir / "master_dark.fits", master_dark, header={})
    write_fits(config.output_dir / "master_flat.fits", master_flat, header={})
    log(
        "Calibration engine ready: "
        + ("optional C++ accelerator" if native_core.accelerated else "Python/numpy core")
    )

    reference: np.ndarray | None = None
    registration_reference = None
    targets = config.targets or [config.target]
    measurements_by_target: list[list[PhotometryMeasurement]] = [
        [] for _ in targets
    ]
    diagnostic_inputs: list[DiagnosticInput] = []
    resolved_targets: list[StarPosition] = []
    resolved_comparisons: list[StarPosition] = []
    total_frames = len(config.lights)
    for index, light_path in enumerate(config.lights):
        log(f"Calibrating light {index + 1:03d}/{total_frames:03d}: {light_path.name}")
        calibrated, header = calibrate_light(light_path, master_dark, master_flat)
        if config.solve_wcs:
            header = ensure_wcs(
                light_path,
                header,
                config.solve_field_executable,
                config.output_dir,
                log,
            )
        if config.save_intermediates:
            write_fits(calibrated_dir / light_path.name, calibrated, header)

        shift_x = 0.0
        shift_y = 0.0
        aligned = calibrated
        if reference is None:
            reference = calibrated
            registration_reference = prepare_translation_reference(reference)
            log("Pinned first calibrated light as alignment reference")
        elif config.align_frames:
            shift_x, shift_y = estimate_translation(registration_reference, calibrated)
            aligned = apply_translation(calibrated, shift_x, shift_y)
            log(f"Aligned {light_path.name}: dx={shift_x:+.2f}, dy={shift_y:+.2f}")
        if config.save_intermediates:
            write_fits(aligned_dir / light_path.name, aligned, header)

        if not resolved_targets:
            resolved_targets, resolved_comparisons = _resolve_photometry_sources(
                aligned, targets, config.comparisons, log
            )
        for target_measurements, measurement in zip(
            measurements_by_target,
            _measure_targets_frame(
                aligned,
                header,
                light_path.name,
                index + 1,
                resolved_targets,
                resolved_comparisons,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                shift_x,
                shift_y,
                infer_filter_name(light_path, header),
            ),
        ):
            target_measurements.append(measurement)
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
    target_results = []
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
                f"frames={len(measurements)}"
            )
            detrend_details = _apply_exoplanet_detrending(
                measurements,
                config.detrend_method,
                config.detrend_polynomial_degree,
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
    if not config.lights:
        raise ValueError("At least one aligned light frame is required")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log("Starting photometry on calibrated aligned lights")
    targets = config.targets or [config.target]
    measurements_by_target: list[list[PhotometryMeasurement]] = [
        [] for _ in targets
    ]
    diagnostic_inputs: list[DiagnosticInput] = []
    total_frames = len(config.lights)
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
    for index, light_path in enumerate(config.lights):
        aligned, header = read_fits(light_path)
        filter_name = infer_filter_name(light_path, header)
        log(f"Measuring aligned light {index + 1:03d}/{total_frames:03d}: {light_path.name}")
        for target_measurements, measurement in zip(
            measurements_by_target,
            _measure_targets_frame(
                aligned,
                header,
                light_path.name,
                index + 1,
                resolved_targets,
                resolved_comparisons,
                config.aperture_radius,
                config.annulus_inner,
                config.annulus_outer,
                filter_name=filter_name,
            ),
        ):
            target_measurements.append(measurement)
        if config.generate_diagnostics:
            diagnostic_inputs.append((light_path.name, light_path, None))
        progress(0.72 * (index + 1) / total_frames)
    target_results = []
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
                f"frames={len(measurements)}"
            )
            detrend_details = _apply_exoplanet_detrending(
                measurements,
                config.detrend_method,
                config.detrend_polynomial_degree,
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
        "workflow_mode": config.workflow_mode,
        "detrend_method": config.detrend_method if config.workflow_mode == "exoplanet_transit" else None,
        "detrend_polynomial_degree": config.detrend_polynomial_degree if config.workflow_mode == "exoplanet_transit" else None,
        "filter_names": _result_filter_names(target_results),
    }, log)
