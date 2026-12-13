from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
import ctypes
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import threading
import time
import warnings
from uuid import uuid4

import numpy as np
from astropy.io import fits

from .archive import sync_tree_to_archive
from .alignment import (
    ALIGNMENT_VERSION,
    FrameAlignment,
    TranslationReference,
    apply_alignment,
    estimate_alignment,
    prepare_translation_reference,
    select_reference_index,
)
from .calibration import (
    BAD_PIXEL_MASK_VERSION,
    DARK_DOUBLING_C,
    DARK_OPTIMIZE_RANGE,
    FLAT_CALIBRATION_VERSION,
    MASTER_CALIBRATION_VERSION,
    MODE_LABEL_CARD,
    MODE_SOURCE_CARD,
    MODE_SOURCES,
    CameraMode,
    camera_mode,
    frame_header,
    group_by_mode,
    match_camera_mode,
    mode_tags,
    with_frame_mode,
    _FitsImageLayout,
    _exposure,
    _fits_image_layout,
    _offset,
    _read_fits_rows,
    offset_shifted_dark,
    pedestal_level,
    bad_pixel_mask_path,
    bias_matches,
    build_bad_pixel_mask,
    calibrate_light,
    create_master_bias,
    create_master_dark,
    create_master_flat,
    dark_scale_factor,
    fit_dark_scale,
    observing_night,
    find_light_leaked_darks,
    remove_dark_light,
    scale_master_dark,
    sigma_clipped_mean,
    validate_calibration_metadata,
    verbose_logger,
    write_bad_pixel_mask,
)
from .fitsio import frame_sort_key, header_has_wcs, read_fits, write_fits
from .imaging import (
    BACKGROUND_MODELS,
    CHANNEL_MAPS,
    STACK_NORMALIZATION_VERSION,
    COLOR_FALLBACKS,
    evaluate_background,
    HA_FILTER,
    HA_MAX_STRENGTH,
    HA_STRENGTH,
    HDR_MODES,
    HB_PHOTON_RATIO,
    color_mode,
    complete_rgb_channels,
    compute_stack_normalization,
    exposure_clusters,
    flatten_background,
    hdr_combine,
    hydrogen_alpha_line,
    infer_filter_name,
    repair_saturated_colour,
    saturated_mask,
    settings_mismatches,
    write_lrgb_preview,
)
from scipy.ndimage import median_filter
from .archives import RAW_EXTRACTION_DIR, extracted_inputs, is_member_path
from .archives import resolve as resolve_archive_path
from .drizzle import DEFAULT_PIXFRAC, DRIZZLE_SCALES, DrizzleFrame, drizzle_frames, drizzle_header
from .models import COLOR_PRESETS, CalibrationConfig, normalize_science_preset
from .native import native_core
from .wcs_solver import describe_wcs, ensure_wcs, propagate_celestial_wcs, update_fits_celestial_wcs
from .variability import (
    attach_wcs_coordinates,
    detect_stack_sources,
    measure_frame_quality,
    measure_source_metrics,
    vet_variable_sources,
    write_rms_preview,
    write_stack_preview,
)
from .variability_noise import write_noise_products


Log = Callable[[str], None]
Progress = Callable[[float], None]
POINTING_JUMP_THRESHOLD_PX = 72.0
QUALITY_BASELINE_MIN_FRAMES = 8
WCS_REFERENCE_WINDOW = 10
WCS_SOLVE_ATTEMPTS = 3
QUALITY_SCAN_WORKERS = 2
STACK_MEMORY_MIN_MB = 256
STACK_MEMORY_MAX_MB = 512
STACK_MEMORY_AVAILABLE_FRACTION = 0.0625
RMS_SCOUT_SOURCE_LIMIT = 64
RMS_SCOUT_WORKERS = 2
FRAME_QUALITY_FLAGS = {
    "high_background_noise",
    "background_level_outlier",
    "low_source_count",
    "poor_focus",
    "cloud_suspected",
}
STACK_METHODS = {"median", "mean", "sigma_clip", "winsorized"}
STACK_METHOD_ALIASES = {"auto": None, "default": None, "weighted": "winsorized",
                        "weighted_winsorized": "winsorized"}
DEFAULT_STACK_METHOD = "median"
# Weighted winsorized sigma-clipped mean of normalized frames.
DSO_STACK_METHOD = "winsorized"
STACK_CLIP_LOW = 4.0
STACK_CLIP_HIGH = 3.0
CALIBRATION_WORKERS_MAX = 4
# Dark optimization: hot pixels at least this far above the dark's median,
# strongest first, carry the dark-current scale fit.
DARK_OPTIMIZE_MIN_EXCESS = 200.0
DARK_OPTIMIZE_PIXELS = 4000
# Peak bytes per light pixel held by one calibrate+align worker (raw, dark,
# calibrated, aligned, resampling and quality-scan temporaries).
CALIBRATION_WORKER_BYTES_PER_PIXEL = 48
_SCOUT_LOCK = threading.RLock()
_ACTIVE_SCOUTS: dict[Path, str] = {}


class _ScoutSuperseded(RuntimeError):
    pass


def _cancel_background_scout(output_dir: Path) -> None:
    with _SCOUT_LOCK:
        previous = _ACTIVE_SCOUTS.pop(output_dir.resolve(), None)
        if previous:
            _update_scout_status(output_dir, previous, status="cancelled",
                                 log_message="Reference or review changed; previous candidate search cancelled")


def _available_memory_mb() -> int | None:
    """Return currently available physical memory without adding a dependency."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.available_physical // (1024 * 1024))
        return None
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None
    return available_pages * page_size // (1024 * 1024)


def _default_stack_memory_mb() -> int:
    """Choose a bounded stack cube budget from currently available RAM."""
    available_mb = _available_memory_mb()
    if available_mb is None:
        return STACK_MEMORY_MIN_MB
    return max(
        STACK_MEMORY_MIN_MB,
        min(
            STACK_MEMORY_MAX_MB,
            int(available_mb * STACK_MEMORY_AVAILABLE_FRACTION),
        ),
    )


def _alignment_quality_flags(
    shift_x: float, shift_y: float, accepted_shifts: list[tuple[float, float]]
) -> list[str]:
    if len(accepted_shifts) < 8:
        return []
    recent = np.asarray(accepted_shifts[-25:], dtype=np.float64)
    center = np.median(recent, axis=0)
    distance = float(np.hypot(shift_x - center[0], shift_y - center[1]))
    return ["large_pointing_jump"] if distance > POINTING_JUMP_THRESHOLD_PX else []


def _finite_metric(metrics: dict[str, object], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _robust_center_width(values: list[float | None]) -> tuple[float | None, float | None]:
    finite = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if finite.size == 0:
        return None, None
    center = float(np.median(finite))
    width = float(1.4826 * np.median(np.abs(finite - center)))
    return center, max(width, 1e-6)


def _relative_frame_quality_flags(
    metrics: dict[str, object],
    accepted_metrics: list[dict[str, object]],
) -> list[str]:
    if len(accepted_metrics) < QUALITY_BASELINE_MIN_FRAMES:
        return []

    return _frame_quality_flags_against_baseline(metrics, accepted_metrics[-25:])


def _frame_quality_flags_against_baseline(
    metrics: dict[str, object],
    baseline_metrics: list[dict[str, object]],
) -> list[str]:
    """Compare one aligned light against robust sequence-level statistics."""

    def baseline(key: str) -> tuple[float | None, float | None]:
        return _robust_center_width(
            [_finite_metric(item, key) for item in baseline_metrics]
        )

    flags: list[str] = []
    background_std = _finite_metric(metrics, "background_std")
    std_center, std_width = baseline("background_std")
    if (
        background_std is not None
        and std_center is not None
        and std_width is not None
        and background_std > std_center + max(5.0 * std_width, 0.75 * abs(std_center))
    ):
        flags.append("high_background_noise")

    background_median = _finite_metric(metrics, "background_median")
    median_center, median_width = baseline("background_median")
    if (
        background_median is not None
        and median_center is not None
        and median_width is not None
        and abs(background_median - median_center)
        > max(6.0 * median_width, 0.5 * abs(median_center), 50.0)
    ):
        flags.append("background_level_outlier")

    source_count = _finite_metric(metrics, "detected_sources")
    source_center, _ = baseline("detected_sources")
    if (
        source_count is not None
        and source_center is not None
        and source_count < max(5.0, 0.5 * source_center)
    ):
        flags.append("low_source_count")

    median_fwhm = _finite_metric(metrics, "median_fwhm")
    fwhm_center, fwhm_width = baseline("median_fwhm")
    if (
        median_fwhm is not None
        and fwhm_center is not None
        and fwhm_width is not None
        and median_fwhm > fwhm_center + max(5.0 * fwhm_width, 0.6 * fwhm_center, 0.75)
    ):
        flags.append("poor_focus")
    # A clearer-quartile reference avoids letting a cloudy majority hide losses.
    def clear_level(key: str) -> float | None:
        values = [_finite_metric(item, key) for item in baseline_metrics]
        values = [v for v in values if v is not None and v > 0]
        return float(np.percentile(values, 75)) if len(values) >= QUALITY_BASELINE_MIN_FRAMES else None

    flux = _finite_metric(metrics, "stellar_flux")
    clear_flux = clear_level("stellar_flux")
    clear_count = clear_level("detected_sources")
    flux_ratio = flux / clear_flux if flux is not None and clear_flux else None
    count_ratio = source_count / clear_count if source_count is not None and clear_count else None
    if ((flux_ratio is not None and flux_ratio < 0.65)
            or (count_ratio is not None and count_ratio < 0.65)
            or (flux_ratio is not None and count_ratio is not None
                and flux_ratio < 0.8 and count_ratio < 0.8)):
        flags.append("cloud_suspected")
    return flags


def _merge_flags(*groups: list[str]) -> list[str]:
    return list(dict.fromkeys(flag for group in groups for flag in group))


def _tee_log(log: Log, path: Path) -> Log:
    """Forward log lines and append them, timestamped, to a run log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def write(message: str) -> None:
        log(message)
        with lock, path.open("a", encoding="utf-8") as stream:
            stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")

    return write


def _quality_summary(product: dict[str, object]) -> str:
    metrics = product.get("quality_metrics") or {}
    parts = []
    for key, label in (("detected_sources", "stars"), ("median_fwhm", "FWHM"),
                       ("background_median", "sky"), ("background_std", "sky noise"),
                       ("stellar_flux", "star flux")):
        value = _finite_metric(metrics, key) if isinstance(metrics, dict) else None
        if value is not None:
            parts.append(f"{label}={value:.4g}")
    flags = product.get("quality_flags") or []
    parts.append(f"flags=[{', '.join(flags)}]" if flags else "no flags")
    return ", ".join(parts)


def _log_alignment_summary(products: list[dict[str, object]], log: Log) -> None:
    """Report registration outcome per observing night."""
    by_night: dict[str, list[dict[str, object]]] = {}
    for product in products:
        by_night.setdefault(str(product.get("observing_night") or "unknown night"), []).append(product)
    reliable = sum(bool(product.get("alignment_reliable", True)) for product in products)
    log(f"Alignment summary: {reliable}/{len(products)} frame(s) registered reliably")
    for night, items in sorted(by_night.items()):
        angles = [float(item.get("rotation_deg") or 0.0) + (180.0 if item.get("meridian_flipped") else 0.0)
                  for item in items if item.get("alignment_reliable", True)]
        angles = [(angle + 180.0) % 360.0 - 180.0 for angle in angles]
        failed = sum(not item.get("alignment_reliable", True) for item in items)
        flipped = sum(bool(item.get("meridian_flipped")) for item in items)
        angle_text = f"camera angle vs reference {min(angles):+.2f} to {max(angles):+.2f} deg" if angles else "no reliable frames"
        log(f"  {night}: {len(items)} frame(s), {flipped} after a meridian flip, {angle_text}"
            + (f", {failed} FAILED registration (excluded)" if failed else ""))


def _manifest_path(output_dir: Path) -> Path:
    return output_dir / "calibration_manifest.json"


def _scout_status_path(output_dir: Path) -> Path:
    return output_dir / "rms_scout_status.json"


def _write_json_atomic(path: Path, value: object) -> None:
    """Publish polled JSON files without exposing a partially written document."""
    temporary_path = path.with_name(f".{path.name}.{threading.get_native_id()}.tmp")
    temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    # Windows readers, antivirus and OneDrive may briefly hold the destination.
    # Retry the atomic replace; never fall back to a partially written file.
    for attempt in range(6):
        try:
            temporary_path.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                temporary_path.unlink(missing_ok=True)
                raise
            time.sleep(0.025 * (2 ** attempt))


def _write_scout_status(output_dir: Path, **values: object) -> dict[str, object]:
    path = _scout_status_path(output_dir)
    status = {"status": "idle", "progress": 0.0, **values}
    _write_json_atomic(path, status)
    return status


def _load_scout_status(output_dir: Path) -> dict[str, object] | None:
    path = _scout_status_path(output_dir)
    if not path.exists():
        return None
    status = json.loads(path.read_text(encoding="utf-8"))
    with _SCOUT_LOCK:
        active = _ACTIVE_SCOUTS.get(output_dir.resolve()) == status.get("scout_id")
    if status.get("status") == "running" and not active:
        status = {**status, "status": "interrupted", "error": "Candidate search is no longer running. Start it again if needed."}
    return status


def _update_scout_status(
    output_dir: Path,
    scout_id: str,
    log_message: str | None = None,
    **values: object,
) -> dict[str, object] | None:
    status = _load_scout_status(output_dir)
    if status is None or status.get("scout_id") != scout_id:
        return None
    status.update(values)
    if log_message:
        logs = list(status.get("logs", []))
        if not logs or logs[-1] != log_message:
            logs.append(log_message)
        status["logs"] = logs[-40:]
    _write_json_atomic(_scout_status_path(output_dir), status)
    return status


def _load_calibration_manifest(output_dir: Path) -> dict[str, object] | None:
    path = _manifest_path(output_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_calibration_manifest(
    output_dir: Path, manifest: dict[str, object]
) -> dict[str, object]:
    with _SCOUT_LOCK:
        return _write_calibration_manifest_locked(output_dir, manifest)


def _write_calibration_manifest_locked(output_dir, manifest):
    manifest_path = _manifest_path(output_dir)
    previous = _load_calibration_manifest(output_dir) or {}
    if "frames" in manifest and manifest["frames"] != previous.get("frames"):
        _cancel_background_scout(output_dir)
        for key in ("aligned_stack", "aligned_stack_preview", "variability_rms", "variability_rms_preview",
                    "variability_noise_ratio", "variability_noise_preview", "variability_sky_noise", "variability_noise",
                    "rms_candidates", "photometry_sources", "vetting_summary", "wcs_candidate_identities",
                    "wcs_source_identities", "stack_method", "imaging_products", "color_products",
                    "stack_normalization"):
            previous.pop(key, None)
    manifest.update({**previous, **manifest})
    frames = manifest.get("frames", [])
    manifest["meridian_flip"] = {
        "flipped_frames": sum(bool(frame.get("meridian_flipped")) for frame in frames),
        "transition_frames": [frame["aligned"] for index, frame in enumerate(frames)
                              if index and frame.get("meridian_flipped") != frames[index-1].get("meridian_flipped")],
        "note": "Orientation is corrected geometrically. Compare independent check stars across a flip; no brightness-step correction is applied.",
    }
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest"] = str(manifest_path.resolve())
    return manifest


def _serialize_calibration_config(config: CalibrationConfig) -> dict[str, object]:
    return {
        "dark_correction": bool(config.darks),
        "flat_correction": bool(config.flats),
        "darks": [str(path.resolve()) for path in config.darks],
        "flats": [str(path.resolve()) for path in config.flats],
        "dark_flats": [str(path.resolve()) for path in config.dark_flats],
        "biases": [str(path.resolve()) for path in getattr(config, "biases", [])],
        "bias_correction": bool(getattr(config, "biases", [])),
        "calibration_options": _calibration_options(config),
        "verbose": bool(config.verbose),
        "lights": [str(path.resolve()) for path in config.lights],
        "align_frames": bool(config.align_frames),
        "solve_wcs": bool(config.solve_wcs),
        "solve_field_executable": str(config.solve_field_executable),
        "workflow_mode": config.workflow_mode,
        "science_preset": config.workflow_mode,
        "photometry_enabled": config.workflow_mode not in COLOR_PRESETS,
        "color_enabled": config.workflow_mode in COLOR_PRESETS,
        "staging_root": str(config.staging_root.resolve()) if config.staging_root else None,
        "archive_dir": str(config.archive_dir.resolve()) if config.archive_dir else None,
        "archive_on_complete": bool(config.archive_on_complete),
    }


def flat_filter_mapping(config: object) -> tuple[str, dict[str, str], str | None, str | None]:
    """The flat filter-label map's name, its recorded -> used filter table and its night range."""
    name = str(getattr(config, "flat_filter_map", "labelled") or "labelled").strip().lower()
    if name not in CHANNEL_MAPS:
        raise ValueError(f"Unsupported flat filter labels: {name} (use {', '.join(CHANNEL_MAPS)})")
    return name, CHANNEL_MAPS[name], getattr(config, "flat_map_from", None) or None, getattr(config, "flat_map_until", None) or None


def flat_filter_name(path: Path, header: fits.Header | None, config: object) -> tuple[str, str]:
    """(filter the flat calibrates, filter it was recorded under).

    A filter wheel whose slot names were swapped while the flats were taken,
    but not while the lights were, records green flats as "Red" (and so on).
    ``config.flat_filter_map`` swaps them back, optionally only for flats
    from observing nights between ``flat_map_from`` and ``flat_map_until``.
    The flats' own headers are never changed.
    """
    recorded = infer_filter_name(path, header)
    _, mapping, start, end = flat_filter_mapping(config)
    if recorded not in mapping:
        return recorded, recorded
    if start or end:
        night = observing_night(header)
        if night is None or (start and night < start) or (end and night > end):
            return recorded, recorded
    return mapping[recorded], recorded


def _path_filter_name(path: Path) -> str:
    try:
        header = fits.getheader(path)
    except OSError:
        header = None
    return infer_filter_name(path, header)


def _build_master_flats(
    config: CalibrationConfig,
    master_dark: np.ndarray,
    masters_dir: Path,
    log: Log,
    detail: Log = lambda _: None,
    *,
    master_bias: np.ndarray | None = None,
    bias_header: fits.Header | None = None,
    invalid_pixels: list | None = None,
    dark_paths: list[Path] | None = None,
    light_darks: list[tuple[np.ndarray, list[Path]]] | None = None,
    biases: list[tuple[np.ndarray, fits.Header]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Path]]:
    """Build one master flat per filter and, when flats span nights, per night.

    Keys are the filter name (or DEFAULT), with "@<night>" appended only when
    one filter has flats from more than one observing night. A master bias
    corrects flats that have no matching dark flat or dark. ``dark_paths``
    are the frames of ``master_dark`` (default: all darks). ``light_darks``
    and ``biases``, one per camera mode, replace master_dark/dark_paths and
    master_bias/bias_header as the candidates (create_master_flat).
    """
    dark_paths = list(config.darks) if dark_paths is None else dark_paths
    if not config.flats:
        path = masters_dir / "master_flat.fits"
        flat = create_master_flat([], master_dark, log)
        write_fits(path, flat, header={"NEONSKIP": True})
        return {"DEFAULT": flat}, {"DEFAULT": path}
    grouped_flats: dict[str, dict[str | None, list[Path]]] = {}
    recorded_as: dict[Path, str] = {}
    map_name = flat_filter_mapping(config)[0]
    for path in config.flats:
        try:
            header = fits.getheader(path)
        except OSError:
            header = None
        used, recorded = flat_filter_name(path, header, config)
        recorded_as[path] = recorded
        grouped_flats.setdefault(used, {}).setdefault(observing_night(header), []).append(path)
    swapped = Counter((recorded_as[path], used) for used, by_night in grouped_flats.items()
                      for paths in by_night.values() for path in paths if recorded_as[path] != used)
    if map_name != "labelled":
        start, end = flat_filter_mapping(config)[2:]
        nights = (f" from nights {start or 'the first'} to {end or 'the last'}" if start or end else "")
        log(f"Flat filter labels ({map_name}{nights}): "
            + ("; ".join(f"{count} flat(s) recorded as {recorded} calibrate {used} lights"
                         for (recorded, used), count in sorted(swapped.items())) or "no flats matched the swap")
            + ". The flats' headers are unchanged.")
    use_filter_flats = (
        config.workflow_mode in COLOR_PRESETS
        or len({filter_name for filter_name in grouped_flats if filter_name != "UNKNOWN"}) > 1
    )
    if not use_filter_flats:
        merged: dict[str | None, list[Path]] = {}
        for by_night in grouped_flats.values():
            for night, paths in by_night.items():
                merged.setdefault(night, []).extend(paths)
        grouped_flats = {"DEFAULT": merged}

    master_flats: dict[str, np.ndarray] = {}
    master_flat_paths: dict[str, Path] = {}
    for filter_name, by_night in sorted(grouped_flats.items()):
        nights = sorted(by_night, key=lambda night: night or "")
        stem = "master_flat" if filter_name == "DEFAULT" else f"master_flat_{filter_name.lower()}"
        for night in nights:
            paths = by_night[night]
            key, flat_path = filter_name, masters_dir / f"{stem}.fits"
            if len(nights) > 1:
                key = f"{filter_name}@{night or 'UNKNOWN'}"
                flat_path = masters_dir / f"{stem}_{night or 'unknown'}.fits"
            label = key.replace("@", " flats from night ")
            if flat_path.exists():
                log(f"Stage 01/05: reusing {label} master flat")
                master_flat = read_fits(flat_path)[0]
            else:
                log(f"Stage 01/05: building {label} master flat from {len(paths)} frame(s)")
                flat_header = {}
                master_flat = create_master_flat(paths, master_dark, log, dark_paths=dark_paths, provenance=flat_header,
                                                 dark_flat_paths=config.dark_flats, masters_dir=masters_dir, detail=detail,
                                                 master_bias=master_bias, bias_header=bias_header,
                                                 invalid_pixels=invalid_pixels, light_darks=light_darks,
                                                 biases=biases)
                # Flat filter labels (labelled, or a swap) and the filter name(s) the flats were recorded under.
                flat_header["FLATMAP"] = map_name
                flat_header["FLATFREC"] = ",".join(sorted({recorded_as[path] for path in paths}))
                write_fits(flat_path, master_flat, header=flat_header)
            master_flats[key] = master_flat
            master_flat_paths[key] = flat_path
    compatibility_path = masters_dir / "master_flat.fits"
    if master_flat_paths and not compatibility_path.exists():
        first_filter = sorted(master_flat_paths)[0]
        write_fits(compatibility_path, master_flats[first_filter], header=fits.getheader(master_flat_paths[first_filter]))
    return master_flats, master_flat_paths


def _master_flat_nights(master_flat_paths: dict[str, Path]) -> dict[str, list[str]]:
    nights = {}
    for key, path in master_flat_paths.items():
        try:
            value = fits.getheader(path).get("FLATNITE")
        except OSError:
            value = None
        nights[key] = [night for night in str(value).split(",") if night] if value else []
    return nights


def _night_distance(first: str, second: str) -> float:
    try:
        return abs((np.datetime64(first) - np.datetime64(second)) / np.timedelta64(1, "D"))
    except ValueError:
        return float("inf")


def _select_master_flat(
    filter_name: str,
    master_flats: dict[str, np.ndarray],
    log: Log,
    night: str | None = None,
    flat_nights: dict[str, list[str]] | None = None,
    warned: set[tuple[str, str]] | None = None,
) -> np.ndarray:
    """Pick the flat for a light's filter, preferring flats from the same night."""
    bases = {key.split("@", 1)[0] for key in master_flats}
    if "DEFAULT" in bases:
        base = "DEFAULT"
    elif filter_name in bases:
        base = filter_name
    elif len(bases) == 1:
        base = next(iter(bases))
        log(
            f"Filter calibration: using sole {base} master flat "
            f"for {filter_name} light"
        )
    else:
        raise ValueError(
            f"No {filter_name} master flat is available for the light sequence"
        )
    keys = sorted(key for key in master_flats if key.split("@", 1)[0] == base)
    flat_nights = flat_nights or {}
    key = keys[0]
    if night and len(keys) > 1:
        key = min(keys, key=lambda item: min(
            (_night_distance(night, flat_night) for flat_night in flat_nights.get(item, [])),
            default=float("inf")))
    used_nights = flat_nights.get(key, [])
    if night and used_nights and night not in used_nights and warned is not None and (base, night) not in warned:
        warned.add((base, night))
        # Dust shadows and vignetting move whenever the camera is rotated,
        # refocused or removed, so a flat only divides them out for lights
        # taken with the optical train unchanged.
        log(f"WARNING: no {filter_name} flats from night {night}; using flats from {', '.join(used_nights)}. "
            "Dust donuts and vignetting only divide out when the flats were taken without the camera having been "
            "rotated, refocused or removed since. Expect residual dust donuts in these lights; take flats each night "
            "or after any change to the imaging train.")
    return master_flats[key]


def _write_review_preview(output_dir: Path, aligned_path: Path, data: np.ndarray) -> str:
    preview_dir = output_dir / "quality_review"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_path = preview_dir / f"{aligned_path.stem}_review.png"
    write_stack_preview(data, preview_path)
    return str(preview_path.resolve())


def _wcs_candidate_sort_key(
    candidate: tuple[dict[str, object], Path, fits.Header],
) -> tuple[float, float, float]:
    metrics = candidate[0]["quality_metrics"]
    return (
        -float(metrics["detected_sources"]),
        float(metrics["median_fwhm"]),
        float(metrics["background_std"]),
    )


def _is_trusted_wcs_candidate(product: dict[str, object]) -> bool:
    """Require a clean stellar frame before allowing it to define sky coordinates."""
    metrics = product.get("quality_metrics")
    if (
        product.get("included", True) is False
        or product.get("quality_flags")
        or not isinstance(metrics, dict)
    ):
        return False
    source_count = _finite_metric(metrics, "detected_sources")
    median_fwhm = _finite_metric(metrics, "median_fwhm")
    background_std = _finite_metric(metrics, "background_std")
    background_median = _finite_metric(metrics, "background_median")
    return bool(
        source_count is not None
        and source_count >= 8
        and median_fwhm is not None
        and median_fwhm > 0
        and background_std is not None
        and background_median is not None
    )


def _lock_aligned_reference_wcs(
    candidates: list[tuple[dict[str, object], Path, fits.Header]],
    attempted: set[Path],
    reference_header: fits.Header,
    written_aligned_paths: list[Path],
    config: CalibrationConfig,
    log: Log,
    detail: Log = lambda _: None,
) -> fits.Header:
    """Solve the best clean aligned frame and propagate its celestial WCS."""
    remaining_attempts = WCS_SOLVE_ATTEMPTS - len(attempted)
    if remaining_attempts <= 0:
        return reference_header
    baseline_metrics = [
        dict(candidate[0]["quality_metrics"]) for candidate in candidates
    ]
    ranked = sorted(
        (
            candidate
            for candidate in candidates
            if not _frame_quality_flags_against_baseline(
                dict(candidate[0]["quality_metrics"]), baseline_metrics
            )
        ),
        key=_wcs_candidate_sort_key,
    )
    for _, aligned_path, aligned_header in ranked:
        if aligned_path in attempted or remaining_attempts <= 0:
            continue
        attempted.add(aligned_path)
        remaining_attempts -= 1
        log(
            "Stage 03/05: solving trusted aligned WCS candidate "
            f"{len(attempted):02d}/{WCS_SOLVE_ATTEMPTS:02d}: {aligned_path.name}"
        )
        solved_header = ensure_wcs(
            aligned_path,
            aligned_header,
            config.solve_field_executable,
            config.output_dir,
            log,
            detail,
        )
        if not header_has_wcs(solved_header):
            continue
        locked_header = propagate_celestial_wcs(reference_header, solved_header)
        for written_path in written_aligned_paths:
            update_fits_celestial_wcs(written_path, locked_header)
        log(
            "Stage 03/05: trusted aligned WCS locked; "
            f"propagating one celestial solution across the sequence ({describe_wcs(locked_header)})"
        )
        return locked_header
    return reference_header


def _apply_sequence_frame_quality_flags(
    output_dir: Path,
    products: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Flag every frame after the full sequence baseline is available."""
    for product in products:
        if not product.get("alignment_reliable", True):
            # A frame whose star pattern could not be registered sits at an
            # unknown position; stacking it smears or doubles every star, so a
            # manual Keep cannot include it.
            product["included"] = False
    baseline_metrics = [
        dict(item["quality_metrics"])
        for item in products
        if isinstance(item.get("quality_metrics"), dict)
    ]
    if len(baseline_metrics) < QUALITY_BASELINE_MIN_FRAMES:
        return products
    for product in products:
        metrics = product.get("quality_metrics")
        if not isinstance(metrics, dict):
            continue
        retained_flags = [
            flag
            for flag in product.get("quality_flags", [])
            if flag not in FRAME_QUALITY_FLAGS
        ]
        flags = _merge_flags(
            retained_flags,
            # Sky level, noise and star flux in ADU differ between camera
            # modes (HCG/LCG conversion gain), so frames are compared within one.
            _frame_quality_flags_against_baseline(metrics, [
                dict(item["quality_metrics"]) for item in products
                if isinstance(item.get("quality_metrics"), dict)
                and item.get("filter_name") == product.get("filter_name")
                and item.get("exposure") == product.get("exposure")
                and item.get("camera_mode") == product.get("camera_mode")
            ]),
        )
        product["quality_flags"] = flags
        decision = product.get("review_decision")
        if not product.get("alignment_reliable", True):
            product["included"] = False
        elif decision == "keep":
            product["included"] = True
        elif decision == "exclude":
            product["included"] = False
        else:
            product["included"] = not flags
        if flags and not product.get("review_preview"):
            aligned_path = Path(product["aligned"])
            aligned_data, _ = read_fits(aligned_path)
            product["review_preview"] = _write_review_preview(
                output_dir, aligned_path, aligned_data
            )
    return products


def _frame_product(
    output_dir: Path,
    source_path: Path | None,
    calibrated_path: Path,
    aligned_path: Path,
    accepted_metrics: list[dict[str, object]],
    *,
    aligned_data: np.ndarray | None = None,
    shift_x: float | None = None,
    shift_y: float | None = None,
    alignment_flags: list[str] | None = None,
    previous: dict[str, object] | None = None,
    filter_name: str | None = None,
) -> dict[str, object]:
    product = dict(previous or {})
    aligned_header = fits.getheader(aligned_path)
    registration = FrameAlignment.from_header(aligned_header)
    existing_flags = list(product.get("quality_flags", []))
    had_metrics = isinstance(product.get("quality_metrics"), dict) and product["quality_metrics"].get("quality_version") == 2
    if aligned_data is None and not had_metrics:
        aligned_data, _ = read_fits(aligned_path)
    metrics = (
        dict(product["quality_metrics"])
        if had_metrics
        else measure_frame_quality(np.asarray(aligned_data))
    )
    flags = _merge_flags(
        existing_flags,
        alignment_flags or [],
        _relative_frame_quality_flags(metrics, accepted_metrics),
    )
    if not registration.reliable:
        flags = _merge_flags(flags, ["alignment_uncertain"])
    product.update(
        {
            "source": os.path.abspath(source_path) if source_path else product.get("source", ""),
            "calibrated": os.path.abspath(calibrated_path),
            "aligned": os.path.abspath(aligned_path),
            "shift_x": shift_x if shift_x is not None else aligned_header.get("ALNSDX", product.get("shift_x")),
            "shift_y": shift_y if shift_y is not None else aligned_header.get("ALNSDY", product.get("shift_y")),
            "meridian_flipped": registration.meridian_flipped,
            "rotation_deg": registration.rotation_deg,
            "alignment_score": registration.score,
            "alignment_reliable": registration.reliable,
            "alignment_version": aligned_header.get("ALNVER", 0),
            "filter_name": filter_name or product.get("filter_name") or _path_filter_name(aligned_path),
            "exposure": product.get("exposure", aligned_header.get("EXPTIME")),
            "quality_metrics": metrics,
            "quality_flags": flags,
        }
    )
    if flags and not product.get("review_preview"):
        if aligned_data is None:
            aligned_data, _ = read_fits(aligned_path)
        product["review_preview"] = _write_review_preview(
            output_dir, aligned_path, np.asarray(aligned_data)
        )
    if "included" not in product:
        product["included"] = not flags
    elif flags != existing_flags and not product.get("review_decision"):
        product["included"] = False
    return product


def _measure_aligned_quality(aligned_path: Path) -> dict[str, float | int | None]:
    aligned_data, _ = read_fits(aligned_path)
    return measure_frame_quality(aligned_data)


def _scan_recovery_quality_metrics(
    aligned_paths: list[Path],
    existing_by_path: dict[str, dict[str, object]],
    log: Log,
    progress: Progress,
) -> dict[str, dict[str, float | int | None]]:
    """Measure missing checkpoint quality metrics with bounded parallelism."""
    total = len(aligned_paths)
    missing_paths = [
        path
        for path in aligned_paths
        if (existing_by_path.get(path_key(path), {}).get("quality_metrics") or {}).get("quality_version") != 2
    ]
    reused = total - len(missing_paths)
    if reused:
        log(f"Recovery quality scan: reusing {reused:03d}/{total:03d} checkpointed metric set(s)")
    progress(reused / max(total, 1) * 0.08)
    if not missing_paths:
        return {}
    workers = min(QUALITY_SCAN_WORKERS, len(missing_paths))
    log(
        "Recovery quality scan: measuring "
        f"{len(missing_paths)} aligned frame(s) with {workers} worker(s)"
    )
    measured: dict[str, dict[str, float | int | None]] = {}
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        future_paths = {
            executor.submit(_measure_aligned_quality, path): path
            for path in missing_paths
        }
        for completed_missing, future in enumerate(as_completed(future_paths), start=1):
            path = future_paths[future]
            measured[path_key(path)] = future.result()
            completed = reused + completed_missing
            log(f"Recovery quality scan completed {completed:03d}/{total:03d}: {path.name}")
            progress(completed / max(total, 1) * 0.08)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return measured


def _translated_wcs_header(
    header: fits.Header, shift_x: float, shift_y: float
) -> fits.Header:
    translated = header.copy()
    if "CRPIX1" in translated:
        translated["CRPIX1"] = float(translated["CRPIX1"]) + shift_x
    if "CRPIX2" in translated:
        translated["CRPIX2"] = float(translated["CRPIX2"]) + shift_y
    return translated


def _image_data(hdul: fits.HDUList) -> np.ndarray:
    for hdu in hdul:
        if hdu.data is not None and np.asarray(hdu.data).ndim == 2:
            return np.asarray(hdu.data)
    raise ValueError("No 2D image HDU found")


def default_stack_method(workflow_mode: str | None) -> str:
    """Weighted winsorized mean for DSO imaging; median elsewhere."""
    try:
        preset = normalize_science_preset(workflow_mode)
    except ValueError:
        preset = None
    return DSO_STACK_METHOD if preset in COLOR_PRESETS else DEFAULT_STACK_METHOD


def resolve_stack_method(stack_method: str | None, workflow_mode: str | None) -> str:
    """Map None, "auto" and aliases onto a supported method for the preset."""
    method = None if stack_method is None else str(stack_method).strip().lower()
    method = STACK_METHOD_ALIASES.get(method, method) if method else None
    method = method or default_stack_method(workflow_mode)
    if method not in STACK_METHODS:
        raise ValueError(f"Unsupported stack method: {stack_method}")
    return method


def resolve_stack_options(options: dict[str, object] | None, workflow_mode: str | None) -> dict[str, object]:
    """Normalization defaults: a background plane for DSO, a constant offset otherwise."""
    options = dict(options or {})
    try:
        preset = normalize_science_preset(workflow_mode)
    except ValueError:
        preset = None
    # DSO frames are matched to the reference with a quadratic sky surface:
    # after a meridian flip the flat-field leftovers and gradients sit
    # differently on the sky, and a plane leaves steps where frame coverage changes.
    background = str(options.get("background") or ("quadratic" if preset in COLOR_PRESETS else "offset")).lower()
    if background not in BACKGROUND_MODELS:
        raise ValueError(f"Unsupported stack background model: {background}")
    color_fallback = str(options.get("color_fallback") or "synthetic").lower()
    if color_fallback not in COLOR_FALLBACKS:
        raise ValueError(f"Unsupported color fallback: {color_fallback}")
    ha_value = options.get("ha_strength")
    try:
        ha_strength = HA_STRENGTH if ha_value is None or ha_value == "" else float(ha_value)
    except (TypeError, ValueError):
        raise ValueError(f"Hα strength must be a number from 0 to {HA_MAX_STRENGTH:g}") from None
    if not (np.isfinite(ha_strength) and 0.0 <= ha_strength <= HA_MAX_STRENGTH):
        raise ValueError(f"Hα strength must be a number from 0 to {HA_MAX_STRENGTH:g}")
    hdr = str(options.get("hdr") or "auto").lower()
    if hdr not in HDR_MODES:
        raise ValueError(f"Unsupported HDR mode: {hdr} (use {' or '.join(HDR_MODES)})")
    try:
        drizzle = int(options.get("drizzle") or 0)
        pixfrac = float(options.get("drizzle_pixfrac") or DEFAULT_PIXFRAC)
    except (TypeError, ValueError):
        raise ValueError("Drizzle scale must be 0 (off), 1, 2 or 3 and the drop size from 0.1 to 1") from None
    if drizzle not in DRIZZLE_SCALES or not 0.1 <= pixfrac <= 1.0:
        raise ValueError("Drizzle scale must be 0 (off), 1, 2 or 3 and the drop size from 0.1 to 1")
    balmer_value = options.get("ha_balmer")
    try:
        ha_balmer = HB_PHOTON_RATIO if balmer_value is None or balmer_value == "" else float(balmer_value)
    except (TypeError, ValueError):
        raise ValueError("The Hβ share must be a number from 0 to 1") from None
    if not (np.isfinite(ha_balmer) and 0.0 <= ha_balmer <= 1.0):
        raise ValueError("The Hβ share must be a number from 0 to 1")
    channel_map = str(options.get("channel_map") or "labelled").lower()
    if channel_map not in CHANNEL_MAPS:
        raise ValueError(f"Unsupported channel assignment: {channel_map} (use {', '.join(CHANNEL_MAPS)})")
    return {
        "normalize": bool(options.get("normalize", True)),
        "background": background,
        "fwhm_weighting": bool(options.get("fwhm_weighting", False)),
        "color_fallback": color_fallback,
        "ha_strength": ha_strength,
        "ha_balmer": ha_balmer,
        "hdr": hdr,
        "drizzle": drizzle,
        "drizzle_pixfrac": pixfrac,
        "channel_map": channel_map,
    }


def _combine_stack_block(cube: np.ndarray, method: str, weights: list[float] | None = None) -> np.ndarray:
    if method == "median":
        return np.nanmedian(cube, axis=0)
    if method == "mean":
        return np.nanmean(cube, axis=0)
    if method == "sigma_clip":
        mean = np.nanmean(cube, axis=0)
        std = np.nanstd(cube, axis=0)
        mask = np.abs(cube - mean[None]) <= 2.5 * std[None]
        clipped = np.where(mask, cube, np.nan)
        result = np.nanmean(clipped, axis=0)
        result[np.isnan(result)] = mean[np.isnan(result)]
        return result
    if method == "winsorized":
        # Satellite and aircraft trails are bright: clip the high side harder.
        return sigma_clipped_mean(cube, weights, low=STACK_CLIP_LOW, high=STACK_CLIP_HIGH)[0]
    raise ValueError(f"Unsupported stack method: {method}")


def _normalization_rows(entry: dict[str, object], y0: int, y1: int, shape: tuple[int, int]) -> tuple[float, np.ndarray]:
    """Scale and additive background rows for one frame (see imaging._fit_background)."""
    height, width = shape
    coefficients = entry.get("background_plane") or (entry.get("background_offset", 0.0),)
    u = (np.arange(width, dtype=np.float32) - (width - 1) / 2) / width
    v = (np.arange(y0, y1, dtype=np.float32) - (height - 1) / 2) / height
    surface = evaluate_background(coefficients, u[None, :], v[:, None])
    return float(entry.get("scale", 1.0)), np.broadcast_to(surface, (y1 - y0, width)).astype(np.float32)


OPEN_FILE_HEADROOM = 128   # descriptors left for logs, sockets and libraries while frames are held open


def _open_file_limit(needed: int) -> int | None:
    """Raise this process's open-file limit towards ``needed`` (Unix soft limit, up to the hard limit).

    Returns the limit now in force, or None where it cannot be read (Windows).
    """
    try:
        import resource
    except ImportError:
        return None
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < needed:
        wanted = needed if hard == resource.RLIM_INFINITY else min(needed, hard)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            soft = wanted
        except (ValueError, OSError):
            pass
    return None if soft == resource.RLIM_INFINITY else int(soft)


def _blockwise_stack_and_rms(
    aligned_paths: list[Path],
    log: Log,
    target_memory_mb: int | None = None,
    progress: Progress = lambda _: None,
    stack_method: str = DEFAULT_STACK_METHOD,
    coverage: np.ndarray | None = None,
    normalization: list[dict[str, object]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a combined stack and residual RMS map without retaining the full cube.

    ``normalization`` (one entry per path, from compute_stack_normalization)
    maps each frame to scale * frame + background before combining, so the
    RMS map is computed from normalized frames and transparency or sky
    changes do not look like variability. Only "winsorized" uses the
    entries' stack_weight.
    """
    if stack_method not in STACK_METHODS:
        raise ValueError(f"Unsupported stack method: {stack_method}")
    if not aligned_paths:
        raise ValueError("At least one aligned image is required")
    if normalization is not None and len(normalization) != len(aligned_paths):
        raise ValueError("One normalization entry is required per aligned image")
    layouts = [_fits_image_layout(path) for path in aligned_paths]
    shape = layouts[0].shape
    for layout in layouts[1:]:
        if layout.shape != shape:
            raise ValueError(f"Aligned image dimensions do not match: {layout.path}")
    if target_memory_mb is None:
        target_memory_mb = _default_stack_memory_mb()
    height, width = shape
    work_arrays = 6 if stack_method == "winsorized" else 1
    bytes_per_row = max(len(aligned_paths) * width * np.dtype(np.float32).itemsize * work_arrays, 1)
    chunk_rows = max(1, min(height, target_memory_mb * 1024 * 1024 // bytes_per_row))
    block_count = int(np.ceil(height / chunk_rows))
    weights = ([float(entry.get("stack_weight", 1.0)) for entry in normalization]
               if normalization is not None and stack_method == "winsorized" else None)
    log(
        "Combining aligned lights blockwise: "
        f"{len(aligned_paths)} frame(s), {chunk_rows} row(s) per block, "
        f"{target_memory_mb} MB cube budget, {stack_method}"
        + (", normalized" if normalization is not None else "")
        + (", weighted" if weights is not None else "")
    )
    aligned_stack = np.empty(shape, dtype=np.float32)
    rms_map = np.empty(shape, dtype=np.float32)
    # Keeping every frame open is fastest, but a long run can exceed the open-file limit
    # (1024 by default on Linux): then each frame is reopened for every block instead.
    limit = _open_file_limit(len(layouts) + OPEN_FILE_HEADROOM)
    keep_open = limit is None or len(layouts) + OPEN_FILE_HEADROOM <= limit
    if not keep_open:
        log(f"{len(layouts)} frames exceed the open-file limit ({limit}): reopening frames for each block")
    with ExitStack() as stack:
        streams = ([stack.enter_context(layout.path.open("rb")) for layout in layouts] if keep_open
                   else [None] * len(layouts))
        for block_index, y0 in enumerate(range(0, height, chunk_rows), start=1):
            y1 = min(height, y0 + chunk_rows)
            cube = np.empty((len(aligned_paths), y1 - y0, width), dtype=np.float32)
            for frame_index, (stream, layout) in enumerate(zip(streams, layouts)):
                if stream is None:
                    with layout.path.open("rb") as frame_stream:
                        cube[frame_index] = _read_fits_rows(frame_stream, layout, y0, y1)
                else:
                    cube[frame_index] = _read_fits_rows(stream, layout, y0, y1)
                if normalization is not None:
                    scale, background = _normalization_rows(normalization[frame_index], y0, y1, shape)
                    cube[frame_index] *= np.float32(scale)
                    cube[frame_index] += background
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stack_block = _combine_stack_block(cube, stack_method, weights)
            aligned_stack[y0:y1] = stack_block
            if coverage is not None:
                coverage[y0:y1] = np.sum(np.isfinite(cube), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rms_map[y0:y1] = np.sqrt(np.nanmean((cube - stack_block) ** 2, axis=0))
            progress(block_index / block_count)
    return aligned_stack, rms_map


class _FitsImageSequence:
    """Re-iterable FITS image sequence that keeps one memory map open at a time."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self):
        for path in self.paths:
            with fits.open(path, memmap=True) as hdul:
                yield _image_data(hdul)


def _vet_disk_backed_sources(
    aligned_paths: list[Path],
    aligned_stack: np.ndarray,
    rms_map: np.ndarray,
    progress: Progress = lambda _: None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    groups: dict[tuple[str, object], list[Path]] = {}
    for path in aligned_paths:
        groups.setdefault((_path_filter_name(path), fits.getheader(path).get("EXPTIME")), []).append(path)
    if len(groups) > 1:
        combined: dict[tuple[float, float], dict[str, object]] = {}
        summaries = []
        for index, ((filter_name, exposure), paths) in enumerate(groups.items()):
            candidates, summary = _vet_disk_backed_sources(
                paths, aligned_stack, rms_map,
                lambda value, i=index: progress((i + value) / len(groups)))
            summaries.append(summary)
            for candidate in candidates:
                candidate["filter_name"] = filter_name
                candidate["exposure"] = exposure
                key = (round(float(candidate["x"]), 2), round(float(candidate["y"]), 2))
                existing = combined.get(key)
                if existing is None or float(candidate["variability_score"]) > float(existing["variability_score"]):
                    combined[key] = candidate
        ranked = sorted(combined.values(), key=lambda c: (c["status"] != "likely_variable", -float(c["variability_score"])))[:30]
        for index, candidate in enumerate(ranked, 1):
            candidate.update(rank=index, label=f"VAR-{index:02d}")
        return ranked, {
            "stack_sources": max((int(s.get("stack_sources", 0)) for s in summaries), default=0),
            "likely_variables": sum(c["status"] == "likely_variable" for c in ranked),
            "review_sources": sum(c["status"] == "review" for c in ranked),
            "frame_count": len(aligned_paths),
            "median_fwhm": float(np.nanmedian([s.get("median_fwhm", np.nan) for s in summaries])),
            "fwhm_span": max((float(s.get("fwhm_span", 0)) for s in summaries), default=0),
            "transparency_span": max((float(s.get("transparency_span", 0)) for s in summaries), default=0),
            "filter_exposure_groups": len(groups),
        }
    total = len(aligned_paths)

    def measure_frames(
        sources: list[dict[str, float]],
        frame_progress: Progress,
    ) -> tuple[list[list[float]], list[list[float]]]:
        frame_fluxes: list[list[float] | None] = [None] * total
        frame_source_fwhm: list[list[float] | None] = [None] * total

        def measure_path(path: Path) -> tuple[list[float], list[float]]:
            with fits.open(path, memmap=True) as hdul:
                image = _image_data(hdul)
                header = hdul[0].header
                calibrated_path = path.parent.parent / "calibrated" / path.name
                if calibrated_path.exists() and header.get("ALNVER") == ALIGNMENT_VERSION:
                    transform = FrameAlignment.from_header(header)
                    detector_sources = []
                    for source in sources:
                        x, y = transform.detector_position(source["x"], source["y"], image.shape)
                        detector_sources.append({**source, "x": x, "y": y})
                    with fits.open(calibrated_path, memmap=True) as calibrated_hdul:
                        return measure_source_metrics(_image_data(calibrated_hdul), detector_sources)
                return measure_source_metrics(image, sources)

        workers = min(RMS_SCOUT_WORKERS, total)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_indexes = {
                executor.submit(measure_path, path): index
                for index, path in enumerate(aligned_paths)
            }
            try:
                for completed, future in enumerate(as_completed(future_indexes), start=1):
                    index = future_indexes[future]
                    fluxes, fwhm = future.result()
                    frame_fluxes[index] = fluxes
                    frame_source_fwhm[index] = fwhm
                    frame_progress(completed / max(total, 1))
            except BaseException:
                for future in future_indexes:
                    future.cancel()
                raise
        return (
            [values for values in frame_fluxes if values is not None],
            [values for values in frame_source_fwhm if values is not None],
        )

    return vet_variable_sources(
        _FitsImageSequence(aligned_paths),
        aligned_stack,
        rms_map,
        source_limit=RMS_SCOUT_SOURCE_LIMIT,
        progress=progress,
        frame_measurements=measure_frames,
    )


def _start_background_rms_scout(
    output_dir: Path,
    aligned_paths: list[Path],
    aligned_stack: np.ndarray,
    rms_map: np.ndarray,
    reference_header: fits.Header,
    log: Log,
) -> dict[str, object]:
    scout_key = output_dir.resolve()
    scout_id = uuid4().hex
    with _SCOUT_LOCK:
        if scout_key in _ACTIVE_SCOUTS:
            return _load_scout_status(output_dir) or {"status": "running"}
        _ACTIVE_SCOUTS[scout_key] = scout_id
    started_message = (
        "Background RMS scout started: "
        f"{len(aligned_paths)} aligned frame(s), "
        f"{min(RMS_SCOUT_WORKERS, len(aligned_paths))} worker(s)"
    )
    status = _write_scout_status(
        output_dir,
        scout_id=scout_id,
        status="running",
        progress=0.0,
        source_limit=RMS_SCOUT_SOURCE_LIMIT,
        workers=min(RMS_SCOUT_WORKERS, len(aligned_paths)),
        logs=[started_message],
    )
    log(started_message)

    def worker() -> None:
        last_logged_percent = 0

        def report_progress(value: float) -> None:
            nonlocal last_logged_percent
            with _SCOUT_LOCK:
                if _ACTIVE_SCOUTS.get(scout_key) != scout_id:
                    raise _ScoutSuperseded()
            percent = min(100, max(0, int(float(value) * 100)))
            milestone = percent // 5 * 5
            message = None
            if milestone >= last_logged_percent + 5:
                last_logged_percent = milestone
                message = f"Background RMS scout progress: {milestone}%"
                log(message)
            _update_scout_status(
                output_dir,
                scout_id,
                progress=float(value),
                log_message=message,
            )

        try:
            candidates, summary = _vet_disk_backed_sources(
                aligned_paths,
                aligned_stack,
                rms_map,
                progress=report_progress,
            )
            with _SCOUT_LOCK:
                if _ACTIVE_SCOUTS.get(scout_key) != scout_id:
                    raise _ScoutSuperseded()
                attach_wcs_coordinates(candidates, reference_header)
                manifest = _load_calibration_manifest(output_dir) or {}
                manifest.update({"rms_candidates": candidates, "vetting_summary": summary,
                                 "wcs_candidate_identities": bool(candidates) and all("ra_deg" in c for c in candidates)})
                # Markers are drawn by the UI; keep both FITS-backed map previews
                # unchanged when the optional search finishes.
                _write_calibration_manifest(output_dir, manifest)
            _update_scout_status(
                output_dir,
                scout_id,
                status="complete",
                progress=1.0,
                vetting_summary=summary,
                log_message=(
                    "Background RMS scout complete: "
                    f"{summary['stack_sources']} source(s), "
                    f"{summary['likely_variables']} likely variable"
                ),
            )
            log(
                "Background RMS scout complete: "
                f"{summary['stack_sources']} source(s), "
                f"{summary['likely_variables']} likely variable"
            )
        except _ScoutSuperseded:
            pass
        except Exception as exc:
            _update_scout_status(
                output_dir,
                scout_id,
                status="error",
                error=str(exc),
                log_message=f"Background RMS scout failed: {exc}",
            )
            log(f"Background RMS scout failed: {exc}")
        finally:
            with _SCOUT_LOCK:
                if _ACTIVE_SCOUTS.get(scout_key) == scout_id:
                    _ACTIVE_SCOUTS.pop(scout_key, None)

    threading.Thread(target=worker, daemon=True).start()
    return status


def start_existing_background_rms_scout(
    output_dir: Path,
    log: Log = print,
) -> dict[str, object]:
    """Publish existing stack previews and restart optional scout vetting."""
    output_dir = Path(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    if normalize_science_preset(manifest.get("workflow_mode", "variable_star")) in COLOR_PRESETS:
        raise ValueError("DSO color preset does not run the RMS scout")
    aligned_paths = [
        Path(item["aligned"])
        for item in manifest.get("frames", [])
        if item.get("included", True)
    ]
    if not aligned_paths:
        raise ValueError("At least one reviewed aligned light must remain included")
    stack_path = output_dir / "aligned_stack.fits"
    rms_path = output_dir / "variability_rms.fits"
    if not manifest.get("aligned_stack") or not stack_path.exists() or not rms_path.exists():
        raise ValueError("Prepare the reference field after reviewing exposures before starting the optional search")
    aligned_stack, reference_header = read_fits(stack_path)
    rms_map, _ = read_fits(rms_path)
    stack_preview_path = write_stack_preview(
        aligned_stack, output_dir / "aligned_stack_preview.png"
    )
    rms_preview_path = write_rms_preview(
        rms_map, [], output_dir / "variability_rms_preview.png"
    )
    manifest.update(
        {
            "aligned_stack": str(stack_path.resolve()),
            "aligned_stack_preview": str(stack_preview_path.resolve()),
            "variability_rms": str(rms_path.resolve()),
            "variability_rms_preview": str(rms_preview_path.resolve()),
            "preview_frame_width": int(aligned_stack.shape[1]),
            "preview_frame_height": int(aligned_stack.shape[0]),
            "rms_candidates": [],
            "vetting_summary": None,
            "wcs_candidate_identities": False,
        }
    )
    _write_calibration_manifest(output_dir, manifest)
    status = _start_background_rms_scout(
        output_dir,
        aligned_paths,
        aligned_stack,
        rms_map,
        reference_header,
        log,
    )
    log("Existing stack and RMS previews published; background scout restarted")
    return {"manifest": manifest, "scout_status": status}


STACK_FRAME_KEYS = ("stack_weight", "background_offset", "scale", "background_plane", "sky_level", "sky_noise",
                    "normalized_noise", "stack_fwhm", "matched_stars", "normalization_reference")


def _stack_normalization(
    products: list[dict[str, object]],
    aligned_paths: list[Path],
    options: dict[str, object],
    log: Log,
    detail: Log,
) -> list[dict[str, object]] | None:
    if not options["normalize"]:
        log("Stack normalization OFF: frames are combined as aligned")
        return None
    by_path = {path_key(item["aligned"]): item for item in products if item.get("aligned")}
    items = [by_path.get(path_key(path), {}) for path in aligned_paths]
    return compute_stack_normalization(
        aligned_paths,
        filter_names=[str(item.get("filter_name") or _path_filter_name(path)) for item, path in zip(items, aligned_paths)],
        quality=[item.get("quality_metrics") for item in items],
        background=str(options["background"]),
        fwhm_weighting=bool(options["fwhm_weighting"]),
        log=log,
        detail=detail,
    )


def _frame_camera_modes(products: list[dict[str, object]], aligned_paths: list[Path]) -> list[object]:
    """Each aligned frame's camera mode tag from the manifest (None when the run's lights share one mode)."""
    by_path = {path_key(item["aligned"]): item for item in products if item.get("aligned")}
    return [by_path.get(path_key(path), {}).get("camera_mode") for path in aligned_paths]


def _record_stack_normalization(
    products: list[dict[str, object]],
    aligned_paths: list[Path],
    normalization: list[dict[str, object]] | None,
) -> None:
    """Store stack_weight, background_offset and scale on the stacked manifest frames."""
    entries = {path_key(path): (normalization[index] if normalization else None)
               for index, path in enumerate(aligned_paths)}
    for product in products:
        key = path_key(product["aligned"]) if product.get("aligned") else None
        if key not in entries:
            continue
        entry = entries[key]
        if entry is None:
            product.update(stack_weight=1.0, scale=1.0, background_offset=0.0, background_plane=[0.0, 0.0, 0.0])
            continue
        product.update({name: entry.get(name) for name in STACK_FRAME_KEYS if name in entry})
        product["stack_fwhm"] = entry.get("fwhm")


def _clear_stack_normalization(products: list[dict[str, object]]) -> None:
    for product in products:
        for name in STACK_FRAME_KEYS:
            product.pop(name, None)


def frame_coverage(paths: list[Path], shape: tuple[int, int], step: int = 8) -> np.ndarray:
    """Fraction of the frames whose detector covers each pixel of the reference grid.

    Computed from each aligned frame's registration on a coarse grid, without
    reading pixels. Frames that drift, or turn over at a meridian flip, leave
    edges seen by fewer frames, where the stack is noisier and carries a
    different mix of flat-field leftovers.
    """
    height, width = shape
    ys = np.arange(step // 2, height, step, dtype=np.float64)
    xs = np.arange(step // 2, width, step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    count = np.zeros(grid_x.shape, dtype=np.float32)
    for path in paths:
        alignment = FrameAlignment.from_header(fits.getheader(path))
        x, y = alignment.oriented_positions(grid_x, grid_y, shape)
        count += ((x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)).astype(np.float32)
    coarse = count / max(len(paths), 1)
    full = np.repeat(np.repeat(coarse, step, axis=0), step, axis=1)[:height, :width]
    if full.shape != (height, width):
        full = np.pad(full, ((0, height - full.shape[0]), (0, width - full.shape[1])), mode="edge")
    return full.astype(np.float32)


def _drizzle_frames(products: list[dict[str, object]], paths: list[Path],
                    normalization: list[dict[str, object]] | None) -> list[DrizzleFrame]:
    """Calibrated frame, registration and stack normalization of each aligned light to drizzle."""
    by_aligned = {path_key(item["aligned"]): item for item in products if item.get("aligned")}
    frames = []
    for index, path in enumerate(paths):
        item = by_aligned.get(path_key(path), {})
        calibrated = Path(str(item.get("calibrated") or path))
        if not calibrated.exists():
            raise ValueError(f"Drizzle needs the calibrated frame {calibrated.name}; run Prepare exposures again")
        entry = (normalization[index] if normalization else None) or {}
        plane = entry.get("background_plane") or (0.0, 0.0, 0.0)
        frames.append(DrizzleFrame(calibrated, FrameAlignment.from_header(fits.getheader(path)),
                                   float(entry.get("scale", 1.0)), tuple(float(v) for v in plane),
                                   float(entry.get("stack_weight", 1.0))))
    return frames


def _product_exposure(product: dict[str, object]) -> float | None:
    """Exposure (s) of a reviewed frame, from the manifest or its aligned header."""
    try:
        value = float(product.get("exposure"))
    except (TypeError, ValueError):
        try:
            return _exposure(fits.getheader(product["aligned"]))
        except (OSError, KeyError):
            return None
    return value if np.isfinite(value) and value > 0 else None


def _group_exposure(paths: list[Path], normalization: list[dict[str, object]] | None) -> tuple[float | None, object]:
    """Exposure (s) a filter stack is in, and the camera gain of its frames.

    A normalized stack is scaled to its reference frame, so that frame's
    exposure applies; otherwise the median exposure of the group.
    """
    headers = {path.name: fits.getheader(path) for path in paths}
    reference = str(normalization[0].get("normalization_reference") or "") if normalization else ""
    chosen = [headers[reference]] if reference in headers else list(headers.values())
    seconds = []
    for header in chosen:
        try:
            value = float(header.get("EXPTIME", header.get("EXPOSURE")))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            seconds.append(value)
    gains = {header.get("GAIN") for header in headers.values()}
    return (float(np.median(seconds)) if seconds else None), (gains.pop() if len(gains) == 1 else "mixed")


def _write_ha_line(
    path: Path,
    blend: dict[str, object] | None,
    reference_header: fits.Header,
    options: dict[str, object],
    exposures: dict[str, float | None],
    gains: dict[str, object],
    log: Log,
) -> dict[str, object] | None:
    """Save the Hα line image the colour viewer adds to red, and log how it was made."""
    if not blend:
        path.unlink(missing_ok=True)
        return None
    header = reference_header.copy()
    header["IMAGETYP"] = ("HALINE", "continuum-subtracted Halpha, red-channel ADU")
    header["HACONT"] = (str(blend["continuum"] or "NONE"), "continuum filter subtracted")
    if blend["continuum_ratio"] is not None:
        header["HARATIO"] = (float(blend["continuum_ratio"]), "Halpha/continuum star flux ratio")
    header["HASCALE"] = (float(blend["red_scale"]), "Halpha ADU to red ADU (exposure ratio)")
    header["HAREDU"] = (str(blend["red_units"]), "red channel units: R stack, or L for synthetic red")
    if blend["luminance_scale"] is not None:
        header["HALSCAL"] = (float(blend["luminance_scale"]), "red ADU to luminance ADU")
    if blend.get("blue_scale"):
        header["HABSCAL"] = (float(blend["blue_scale"]), "line to blue ADU: Hbeta/Halpha photons x t_B/t_R")
    header["HAMASK"] = (int(blend.get("masked_stars") or 0), "stars masked out of the line")
    header["HASTREN"] = (float(options["ha_strength"]), "default blend strength")
    header["BUNIT"] = "ADU"
    write_fits(path, np.asarray(blend["line"], dtype=np.float32), header)
    continuum, ratio = blend["continuum"], blend["continuum_ratio"]
    if ratio is not None:
        how = f"continuum-subtracted with {continuum} (Hα/{continuum} star ratio {ratio:.3f} from {blend['matched_stars']} stars)"
    else:
        how = ("not continuum-subtracted (fewer than 5 matched stars)" if continuum else
               "not continuum-subtracted (no R or L stack)")
    log(f"DSO color combine: Hα {how}"
        + (f", {blend['masked_stars']} stars masked out of the line" if blend.get("masked_stars") else "")
        + "; added to red"
        + (f", to blue as Hβ ({float(blend['balmer']):g} photons per Hα photon)" if blend.get("blue_scale") else "")
        + (" and to luminance" if blend["luminance_scale"] is not None else "")
        + f" at strength {float(options['ha_strength']):g} (adjust live with the Hα slider in the color viewer)")
    if not blend["exposure_scaled"]:
        log("WARNING: Hα or red exposure time missing; the Hα line is added in Hα ADU without exposure scaling")
    red = str(blend["red_units"])
    if gains.get(HA_FILTER) != gains.get(red):
        log(f"WARNING: Hα frames were taken at gain {gains.get(HA_FILTER)} and {red} frames at gain {gains.get(red)}; "
            "the line scaling assumes the same gain, so adjust the Hα strength by eye")
    return {
        "strength": float(options["ha_strength"]),
        "line": str(path.resolve()),
        "continuum": continuum,
        "continuum_ratio": ratio,
        "matched_stars": blend["matched_stars"],
        "red_units": red,
        "red_scale": blend["red_scale"],
        "luminance_scale": blend["luminance_scale"],
        "blue_scale": blend.get("blue_scale"),
        "balmer": blend.get("balmer"),
        "masked_stars": blend.get("masked_stars"),
        "exposures": {name: exposures.get(name) for name in (HA_FILTER, red, "L") if name in exposures},
    }


def _build_imaging_products(
    output_dir: Path,
    products: list[dict[str, object]],
    reference_header: fits.Header,
    log: Log,
    progress: Progress,
    stack_method: str,
    stack_options: dict[str, object] | None = None,
    detail: Log = lambda _: None,
) -> dict[str, object]:
    imaging_dir = output_dir / "imaging"
    imaging_dir.mkdir(parents=True, exist_ok=True)
    options = resolve_stack_options(stack_options, "dso")
    channel_map = CHANNEL_MAPS[options["channel_map"]]
    grouped_paths: dict[str, list[Path]] = {}
    frame_exposures: dict[str, list[float | None]] = {}
    recorded_as: dict[str, str] = {}
    for product in products:
        if product.get("included", True):
            label = str(product.get("filter_name") or "UNKNOWN")
            filter_name = channel_map.get(label, label)
            recorded_as[filter_name] = label
            grouped_paths.setdefault(filter_name, []).append(Path(product["aligned"]))
            frame_exposures.setdefault(filter_name, []).append(_product_exposure(product))
    if not grouped_paths:
        raise ValueError("At least one reviewed DSO light must remain included")
    remapped = {channel: label for channel, label in recorded_as.items() if channel != label}
    if remapped:
        log("DSO color combine: channel assignment " + ", ".join(
            f"frames recorded as {label} -> {channel}" for channel, label in sorted(remapped.items()))
            + " (the frames' headers are unchanged)")
    _clear_stack_normalization(products)
    drizzle_scale, drizzle_summary = int(options["drizzle"]), {}
    if drizzle_scale:
        reference_header = drizzle_header(reference_header, drizzle_scale)
        log(f"DSO color combine: drizzle {drizzle_scale}x, drop size {options['drizzle_pixfrac']:g} "
            "(calibrated frames re-mapped onto a finer grid)")
    # Fraction of frames covering each pixel, so processing can crop the edges
    # that dithering and meridian flips leave covered by only some frames.
    every_frame = [path for paths in grouped_paths.values() for path in paths]
    first = fits.getheader(every_frame[0])
    coverage = frame_coverage(every_frame, (int(first["NAXIS2"]), int(first["NAXIS1"])))
    if drizzle_scale > 1:
        coverage = np.repeat(np.repeat(coverage, drizzle_scale, axis=0), drizzle_scale, axis=1)
    coverage_header = fits.Header({"BUNIT": "percent", "FRAMES": len(every_frame)})
    coverage_header["COMMENT"] = "Percent of the stacked frames covering each pixel"
    fits.PrimaryHDU(np.round(coverage * 100).astype(np.uint8), coverage_header).writeto(
        imaging_dir / "coverage.fits", overwrite=True)
    full = float(np.mean(coverage >= 0.97))
    if full < 0.97:
        log(f"DSO color combine: {100 * (1 - full):.1f}% of the field is covered by fewer than 97% of the frames "
            "(dithering, drift or meridian flips); Image processing crops it by default")

    # Each filter splits into exposure groups (short star-core frames beside
    # long ones) that are stacked separately and HDR-merged.
    plan: list[tuple[str, float | None, list[Path], bool]] = []
    for filter_name, paths in sorted(grouped_paths.items()):
        labels = (exposure_clusters(frame_exposures[filter_name]) if options["hdr"] == "auto"
                  else [None] * len(paths))
        clusters = sorted({label for label in labels if label is not None}) or [None]
        for exposure in clusters:
            members = [path for path, label in zip(paths, labels) if label == exposure]
            plan.append((filter_name, exposure, members, len(clusters) > 1))

    channel_stacks: dict[str, np.ndarray] = {}
    channel_paths: dict[str, str] = {}
    channel_previews: dict[str, str] = {}
    channel_exposures: dict[str, float | None] = {}
    channel_gains: dict[str, object] = {}
    hdr_parts: dict[str, list[tuple[float | None, np.ndarray, list[Path], str]]] = {}
    left_out: list[dict[str, str]] = []
    for group_index, (filter_name, exposure, paths, split) in enumerate(plan):
        label = f"{filter_name} {exposure:g} s" if split else filter_name
        log(f"DSO color combine: stacking {len(paths)} {label} light(s) with {stack_method} combine")
        normalization = _stack_normalization(products, paths, options, log, detail)
        mismatched = settings_mismatches(normalization, _frame_camera_modes(products, paths)) if normalization else {}
        if mismatched and len(mismatched) < len(paths) / 2:
            for index in sorted(mismatched):
                log(f"WARNING: DSO color combine: {paths[index].name} left out of the {label} stack: "
                    f"{mismatched[index]}")
                left_out.append({"frame": paths[index].name, "stack": label, "filter": filter_name,
                                 "reason": mismatched[index]})
            kept = [index for index in range(len(paths)) if index not in mismatched]
            paths, normalization = [paths[index] for index in kept], [normalization[index] for index in kept]
        _record_stack_normalization(products, paths, normalization)
        stack, _ = _blockwise_stack_and_rms(
            paths,
            log,
            progress=lambda value, index=group_index: progress(
                0.9 + 0.08 * (index + value) / len(plan)
            ),
            stack_method=stack_method,
            normalization=normalization,
        )
        stem = f"{filter_name.lower()}_{exposure:g}s" if split else filter_name.lower()
        if drizzle_scale:
            stack, info = drizzle_frames(
                _drizzle_frames(products, paths, normalization), stack, drizzle_scale,
                float(options["drizzle_pixfrac"]), log,
                progress=lambda value, index=group_index: progress(0.9 + 0.08 * (index + value) / len(plan)))
            drizzle_summary[stem] = info
            log(f"DSO drizzle {label}: {info['frames']} frame(s) onto a {drizzle_scale}x grid, "
                f"{info['rejected_pixels']} outlier pixel(s) rejected"
                + (f", {info['filled_from_stack']} empty output pixel(s) filled from the stack"
                   if info["filled_from_stack"] else ""))
        stack_path = imaging_dir / f"{stem}_stack.fits"
        header = _stack_header(reference_header, stack_method, paths, normalization, options,
                               filter_name, recorded_as.get(filter_name))
        group_exposure, gain = _group_exposure(paths, normalization)
        if split:
            header["HDRPART"] = (True, "one exposure group of an HDR channel")
        write_fits(stack_path, stack, header)
        write_stack_preview(stack, imaging_dir / f"{stem}_stack_preview.png")
        if split:
            hdr_parts.setdefault(filter_name, []).append((group_exposure or exposure, stack, paths, str(stack_path.resolve())))
            channel_gains.setdefault(filter_name, gain)
            if channel_gains[filter_name] != gain:
                channel_gains[filter_name] = "mixed"
            continue
        channel_stacks[filter_name] = stack
        channel_paths[filter_name] = str(stack_path.resolve())
        channel_previews[filter_name] = str((imaging_dir / f"{stem}_stack_preview.png").resolve())
        channel_exposures[filter_name], channel_gains[filter_name] = group_exposure, gain
    if left_out:
        log(f"DSO color combine: {len(left_out)} frame(s) were taken with another filter or exposure than recorded. "
            "Cameras and filter wheels sometimes deliver the first frame after a change with the previous settings; "
            "a filter-wheel settle delay, or discarding the first frame after each change, in the capture software "
            "prevents it.")
    hdr_summary: dict[str, object] = {}
    for filter_name, parts in hdr_parts.items():
        merged, steps = hdr_combine([(exposure, stack) for exposure, stack, _, _ in parts])
        longest = max(parts, key=lambda part: part[0] or 0.0)
        header = _stack_header(reference_header, stack_method, [path for *_, paths, _ in parts for path in paths],
                               None, options, filter_name, recorded_as.get(filter_name))
        header["HDRMERGE"] = (True, "saturated cores replaced from shorter exposures")
        header["HDREXP"] = (",".join(f"{exposure:g}" for exposure, *_ in sorted(parts, key=lambda p: p[0] or 0.0)),
                            "exposure groups merged (s)")
        if longest[0]:
            header["EXPTIME"] = (float(longest[0]), "s; HDR stack is in the longest group's units")
        stack_path = imaging_dir / f"{filter_name.lower()}_stack.fits"
        preview_path = imaging_dir / f"{filter_name.lower()}_stack_preview.png"
        write_fits(stack_path, merged, header)
        write_stack_preview(merged, preview_path)
        channel_stacks[filter_name] = merged
        channel_paths[filter_name] = str(stack_path.resolve())
        channel_previews[filter_name] = str(preview_path.resolve())
        channel_exposures[filter_name] = longest[0]
        for step in steps:
            how = (f"star flux ratio from {step['matched_stars']} stars" if step["scale_method"] == "stars"
                   else "exposure ratio (too few unsaturated stars matched)" if step["scale_method"] == "exposure"
                   else "no scaling (no stars or exposure times)")
            log(f"DSO HDR {filter_name}: {step['short_exposure']:g} s stack scaled x{step['scale']:.3f} to "
                f"{step['long_exposure']:g} s ({how}"
                + (f"; exposure ratio {step['exposure_ratio']:.3f}" if step["exposure_ratio"] else "")
                + f"); {step['replaced_pixels']} saturated or non-linear core pixel(s) replaced")
        hdr_summary[filter_name] = {
            "stack": str(stack_path.resolve()),
            "groups": [{"exposure": exposure, "frames": len(paths), "stack": path}
                       for exposure, _, paths, path in sorted(parts, key=lambda p: p[0] or 0.0)],
            "steps": steps,
        }

    true_color = all(c in channel_stacks for c in ("R", "G", "B"))
    # Star cores still clipped in a channel's shortest exposure keep a wrong
    # hue (a red star clipped in R turns green); the colour products get their
    # colour back from the stars' wings. The per-filter stacks stay as merged.
    colour_stacks, repair_summary = channel_stacks, None
    if true_color:
        masks = {}
        for filter_name in ("R", "G", "B"):
            if filter_name in hdr_parts:
                parts = sorted(hdr_parts[filter_name], key=lambda part: part[0] or 0.0)
                plateau = float(np.max(median_filter(np.nan_to_num(parts[-1][1]), size=3)))
                masks[filter_name] = saturated_mask(parts[0][1], plateau)
            else:
                masks[filter_name] = saturated_mask(channel_stacks[filter_name])
        colour_stacks, repair_summary = repair_saturated_colour(channel_stacks, masks)
        if repair_summary["repaired"]:
            log(f"DSO color combine: colour restored in {repair_summary['repaired']} star core(s) clipped in some "
                "channel's shortest exposure (from each star's unsaturated wings); per-filter stacks unchanged. "
                "Shorter exposures in that filter would capture these cores directly.")
    display_stacks, color_note = complete_rgb_channels(colour_stacks, str(options.get("color_fallback", "synthetic")))
    mode = color_mode(color_note)
    ha_blend, ha_summary = None, None
    ha_line_path = imaging_dir / "ha_line.fits"
    if HA_FILTER in channel_stacks and mode in ("true", "synthetic_r", "synthetic_g", "synthetic_b"):
        # The continuum is the real R stack, or L when red itself is synthetic.
        ha_blend = hydrogen_alpha_line(channel_stacks, channel_exposures, "L" if mode == "synthetic_r" else "R",
                                       balmer=float(options["ha_balmer"]))
        ha_summary = _write_ha_line(ha_line_path, ha_blend, reference_header, options, channel_exposures,
                                    channel_gains, log)
    else:
        ha_line_path.unlink(missing_ok=True)
        if HA_FILTER in channel_stacks:
            log("DSO color combine: Hα stack written; "
                + ("mapped to the red channel because there is no R or L stack" if mode == "ha_red" else
                   "G and B stacks are needed to blend it into a color image" if not {"G", "B"} <= set(channel_stacks)
                   else "not blended: there is no R stack and the color fallback is off"))
    lrgb_preview_path, lrgb_cube = write_lrgb_preview(
        display_stacks,
        imaging_dir / "lrgb_preview.png",
        ha=ha_blend,
        ha_strength=float(options["ha_strength"]),
    )
    synthetic_cube = imaging_dir / "rgb_linear_synthetic.fits"
    if true_color:
        # Only real R, G and B stacks make the linear science-grade cube.
        cube_header = reference_header.copy()
        cube_header["FILTER"] = ("R,G,B", "filters of the planes, in order")
        if remapped:
            cube_header["CHANMAP"] = (options["channel_map"], "channel assignment of the recorded filter names")
        if repair_summary:
            cube_header["SATREPR"] = (int(repair_summary["repaired"]), "star cores with colour restored from wings")
        fits.PrimaryHDU(np.stack([colour_stacks[c] for c in ("R", "G", "B")]).astype(np.float32), header=cube_header).writeto(imaging_dir / "rgb_linear.fits", overwrite=True)
        synthetic_cube.unlink(missing_ok=True)
    else:
        (imaging_dir / "rgb_linear.fits").unlink(missing_ok=True)
        if all(c in display_stacks for c in ("R", "G", "B")):
            # Linear, sky-flattened channels for the interactive stretch viewer,
            # under a name that cannot be mistaken for true color.
            synthetic_header = reference_header.copy()
            synthetic_header["COLORMOD"] = (str(mode or "bicolor").upper(), "progress preview, not true color")
            cube = np.stack([flatten_background(display_stacks[c]) for c in ("R", "G", "B")]).astype(np.float32)
            # Keep only the footprint every filter covers (nights differ in
            # pointing and camera angle), so edges are blank, not false colour.
            cube[:, ~np.all([np.isfinite(stack) for stack in channel_stacks.values()], axis=0)] = np.nan
            fits.PrimaryHDU(cube, header=synthetic_header).writeto(synthetic_cube, overwrite=True)
    lrgb_stack_path = None
    if lrgb_cube is not None:
        lrgb_stack_path = imaging_dir / "lrgb_stack.fits"
        cube_header = reference_header.copy()
        cube_header["COLORMOD"] = (str(mode or "bicolor").upper(), "how the red channel was obtained")
        if ha_summary:
            cube_header["HABLEND"] = (float(options["ha_strength"]), "x Halpha line added to red and luminance")
        fits.PrimaryHDU(np.asarray(lrgb_cube, dtype=np.float32), header=cube_header).writeto(
            lrgb_stack_path,
            overwrite=True,
        )
        if true_color:
            log(f"DSO color combine: {'Hα' if ha_summary else ''}LRGB preview and RGB FITS cube written")
        else:
            missing = "/".join(channel for channel in ("R", "G", "B") if channel not in channel_stacks)
            log(f"DSO color combine: no {missing} stack, so the color preview uses a {color_note}. "
                f"Capture {missing} frames for true color; rgb_linear.fits is only written from real R, G and B stacks.")
    else:
        missing = ", ".join(channel for channel in ("R", "G", "B") if channel not in channel_stacks)
        log(
            "DSO color combine: channel stacks written; "
            f"LRGB preview skipped because these RGB channels are absent: {missing}"
        )
    preferred_filter = "L" if "L" in channel_paths else sorted(channel_paths)[0]
    return {
        "workflow_mode": "dso",
        "channel_stacks": channel_paths,
        "channel_previews": channel_previews,
        "lrgb_preview": str(lrgb_preview_path.resolve()) if lrgb_preview_path else None,
        "color_mode": "true" if true_color else mode,
        "color_note": color_note,
        "ha_blend": ha_summary,
        "hdr": hdr_summary or None,
        "saturated_colour_repair": repair_summary,
        "drizzle": ({"scale": drizzle_scale, "pixfrac": float(options["drizzle_pixfrac"]), "stacks": drizzle_summary}
                    if drizzle_scale else None),
        "lrgb_stack": str(lrgb_stack_path.resolve()) if lrgb_stack_path else None,
        "preview_stack": channel_paths[preferred_filter],
        "preview_image": channel_previews[preferred_filter],
        "filter_frame_counts": {
            filter_name: len(paths) - sum(item["filter"] == filter_name for item in left_out)
            for filter_name, paths in sorted(grouped_paths.items())
        },
        "left_out_frames": left_out or None,
        "channel_map": {"mode": options["channel_map"], "recorded_as": remapped} if remapped else None,
        "stack_method": stack_method,
        "stack_normalization": _stack_normalization_summary(options),
    }


def _stack_normalization_summary(options: dict[str, object]) -> dict[str, object]:
    return {
        "version": STACK_NORMALIZATION_VERSION,
        "enabled": bool(options["normalize"]),
        "background": options["background"],
        "fwhm_weighting": bool(options["fwhm_weighting"]),
        "weights": "1 / (scale x sky noise)^2" + (" x FWHM^-2" if options["fwhm_weighting"] else "")
                   + ", best frame = 1; used by the winsorized method",
        "model": "normalized = scale x frame + background_offset (+ plane)",
    }


def _stack_header(
    reference_header: fits.Header,
    stack_method: str,
    paths: list[Path],
    normalization: list[dict[str, object]] | None,
    options: dict[str, object],
    filter_name: str | None = None,
    recorded_as: str | None = None,
) -> fits.Header:
    header = reference_header.copy()
    if filter_name:
        # The reference frame's FILTER names its own filter, not this stack's.
        header["FILTER"] = (filter_name, "filter (colour channel) of this stack")
        if recorded_as and recorded_as != filter_name:
            header["FILTREC"] = (recorded_as, "filter name the frames were recorded under")
    header["STACKMTH"] = (stack_method, "combine method")
    header["NCOMBINE"] = len(paths)
    header["STKNORM"] = (bool(normalization), "frames mapped to scale*frame+background")
    if normalization:
        header["STKNVER"] = STACK_NORMALIZATION_VERSION
        header["STKBKG"] = (str(options["background"]), "background model")
        header["STKFWHMW"] = (bool(options["fwhm_weighting"]), "weights include FWHM^-2")
        header["STKREF"] = (str(normalization[0].get("normalization_reference") or "")[:60], "scale reference frame")
    return header


def _sync_archive_if_configured(
    manifest: dict[str, object],
    output_dir: Path,
    log: Log,
) -> dict[str, object] | None:
    if not manifest.get("archive_on_complete") or not manifest.get("archive_dir"):
        return None
    source_dir = Path(str(manifest.get("staging_root") or output_dir))
    archive_dir = Path(str(manifest["archive_dir"]))
    return sync_tree_to_archive(source_dir, archive_dir, log=log)


def _finalize_calibration_products(
    output_dir: Path,
    aligned_paths: list[Path],
    reference_header: fits.Header,
    master_dark_path: Path,
    master_flat_path: Path,
    products: list[dict[str, object]],
    log: Log,
    progress: Progress,
    stack_method: str | None = None,
    background_scout: bool = False,
    workflow_mode: str = "science",
    staging_root: Path | None = None,
    archive_dir: Path | None = None,
    archive_on_complete: bool = False,
    stack_options: dict[str, object] | None = None,
    detail: Log = lambda _: None,
) -> dict[str, object]:
    workflow_mode = normalize_science_preset(workflow_mode)
    stack_method = resolve_stack_method(stack_method, workflow_mode)
    options = resolve_stack_options(stack_options, workflow_mode)
    saved = _load_calibration_manifest(output_dir) or {}
    if saved.get("solve_wcs", True) and not header_has_wcs(reference_header):
        log("WCS required before previews: retrying clean reviewed frames")
        for product in sorted((p for p in products if _is_trusted_wcs_candidate(p)),
                              key=lambda p: float(p["quality_metrics"].get("median_fwhm") or 999))[:3]:
            candidate_path = Path(product["aligned"])
            candidate_header = fits.getheader(candidate_path)
            solved = ensure_wcs(candidate_path, candidate_header, str(saved.get("solve_field_executable", "auto")), output_dir, log)
            if header_has_wcs(solved):
                reference_header = propagate_celestial_wcs(reference_header, solved)
                for path in aligned_paths:
                    update_fits_celestial_wcs(path, reference_header)
                break
        if not header_has_wcs(reference_header):
            raise ValueError("Plate solving has not succeeded. Previews and star selection remain locked. Check the solver installation and retry Apply Review & Build.")
    if workflow_mode in COLOR_PRESETS:
        imaging_products = _build_imaging_products(
            output_dir,
            products,
            reference_header,
            log,
            progress,
            stack_method,
            options,
            detail,
        )
        manifest = {
            "master_dark": str(master_dark_path.resolve()),
            "master_flat": str(master_flat_path.resolve()),
            "aligned_stack": imaging_products["preview_stack"],
            "aligned_stack_preview": imaging_products["preview_image"],
            "variability_rms": None,
            "variability_rms_preview": None,
            "preview_frame_width": int(read_fits(Path(str(imaging_products["preview_stack"])))[0].shape[1]),
            "preview_frame_height": int(read_fits(Path(str(imaging_products["preview_stack"])))[0].shape[0]),
            "stack_method": stack_method,
            "stack_normalization": imaging_products["stack_normalization"],
            "workflow_mode": workflow_mode,
            "science_preset": workflow_mode,
            "photometry_enabled": False,
            "color_enabled": True,
            "color_products": imaging_products,
            "imaging_products": imaging_products,
            "calibrated_dir": str((output_dir / "calibrated").resolve()),
            "aligned_dir": str((output_dir / "aligned").resolve()),
            "frames": products,
            "stacked_frame_count": sum(item.get("included", True) for item in products),
            "excluded_frame_count": sum(not item.get("included", True) for item in products),
            "review_pending_count": sum(
                bool(item.get("quality_flags")) and not item.get("review_decision")
                for item in products
            ),
            "staging_root": str(staging_root.resolve()) if staging_root else None,
            "archive_dir": str(archive_dir.resolve()) if archive_dir else None,
            "archive_on_complete": bool(archive_on_complete),
        }
        _write_calibration_manifest(output_dir, manifest)
        archive_summary = _sync_archive_if_configured(manifest, output_dir, log)
        if archive_summary:
            manifest["archive_summary"] = archive_summary
            _write_calibration_manifest(output_dir, manifest)
        progress(1.0)
        log(f"DSO color calibration pipeline complete: {output_dir / 'imaging'}")
        return manifest

    log(
        f"Stage 05/05: preparing reference field for star selection ({stack_method}); exposures remain separate for photometry"
    )
    coverage = np.zeros(read_fits(aligned_paths[0])[0].shape, dtype=np.uint32)
    _clear_stack_normalization(products)
    normalization = _stack_normalization(products, aligned_paths, options, log, detail)
    _record_stack_normalization(products, aligned_paths, normalization)
    aligned_stack, rms_map = _blockwise_stack_and_rms(
        aligned_paths,
        log,
        progress=lambda value: progress(0.9 + value * 0.06),
        stack_method=stack_method,
        coverage=coverage,
        normalization=normalization,
    )
    stack_path = output_dir / "aligned_stack.fits"
    stack_header = _stack_header(reference_header, stack_method, aligned_paths, normalization, options)
    write_fits(stack_path, aligned_stack, stack_header)
    rms_path = output_dir / "variability_rms.fits"
    write_fits(rms_path, rms_map, stack_header)
    stack_preview_path = write_stack_preview(
        aligned_stack, output_dir / "aligned_stack_preview.png"
    )
    rms_preview_path = write_rms_preview(
        rms_map, [], output_dir / "variability_rms_preview.png"
    )
    try:
        noise_products = write_noise_products(output_dir, aligned_stack, rms_map, aligned_paths,
                                               reference_header, coverage)
    except ValueError as exc:
        log(f"Noise-normalized RMS unavailable: {exc}")
        noise_products = {"variability_noise": {"status": "unavailable", "reason": str(exc)}}
    photometry_sources = detect_stack_sources(aligned_stack)
    for index, source in enumerate(photometry_sources, start=1):
        source["label"] = f"SRC-{index:03d}"
    has_wcs_source_identities = attach_wcs_coordinates(
        photometry_sources, reference_header
    )
    manifest = {
        **noise_products,
        "master_dark": str(master_dark_path.resolve()),
        "master_flat": str(master_flat_path.resolve()),
        "aligned_stack": str(stack_path.resolve()),
        "aligned_stack_preview": str(stack_preview_path.resolve()),
        "variability_rms": str(rms_path.resolve()),
        "variability_rms_preview": str(rms_preview_path.resolve()),
        "preview_frame_width": int(aligned_stack.shape[1]),
        "preview_frame_height": int(aligned_stack.shape[0]),
        "stack_method": stack_method,
        "stack_normalization": _stack_normalization_summary(options),
        "rms_candidates": [],
        "photometry_sources": photometry_sources,
        "vetting_summary": None,
        "wcs_candidate_identities": False,
        "wcs_source_identities": has_wcs_source_identities,
        "calibrated_dir": str((output_dir / "calibrated").resolve()),
        "aligned_dir": str((output_dir / "aligned").resolve()),
        "frames": products,
        "stacked_frame_count": len(aligned_paths),
        "excluded_frame_count": sum(not item.get("included", True) for item in products),
        "review_pending_count": sum(
            bool(item.get("quality_flags")) and not item.get("review_decision")
            for item in products
        ),
        "workflow_mode": workflow_mode,
        "science_preset": workflow_mode,
        "photometry_enabled": True,
        "color_enabled": False,
        "staging_root": str(staging_root.resolve()) if staging_root else None,
        "archive_dir": str(archive_dir.resolve()) if archive_dir else None,
        "archive_on_complete": bool(archive_on_complete),
    }
    _write_calibration_manifest(output_dir, manifest)
    if background_scout:
        _start_background_rms_scout(
            output_dir,
            aligned_paths,
            aligned_stack,
            rms_map,
            reference_header,
            log,
        )
        log(
            "Stack and RMS previews ready; background scout is running. "
            "Photometry can start immediately."
        )
    else:
        log("Stage 05/05: vetting RMS variability candidates")
        candidates, summary = _vet_disk_backed_sources(
            aligned_paths,
            aligned_stack,
            rms_map,
            progress=lambda value: progress(0.96 + value * 0.02),
        )
        has_wcs_identities = attach_wcs_coordinates(candidates, reference_header)
        rms_preview_path = write_rms_preview(
            rms_map, candidates, output_dir / "variability_rms_preview.png"
        )
        manifest.update(
            {
                "variability_rms_preview": str(rms_preview_path.resolve()),
                "rms_candidates": candidates,
                "vetting_summary": summary,
                "wcs_candidate_identities": has_wcs_identities,
            }
        )
        _write_calibration_manifest(output_dir, manifest)
        log(
            "RMS scout vetted "
            f"{summary['stack_sources']} stack source(s): "
            f"{summary['likely_variables']} likely variable, "
            f"{summary['review_sources']} flagged for review"
        )
    progress(1.0)
    archive_summary = _sync_archive_if_configured(manifest, output_dir, log)
    if archive_summary:
        manifest["archive_summary"] = archive_summary
        _write_calibration_manifest(output_dir, manifest)
    log(f"Calibration pipeline complete: {stack_path}")
    return manifest


def resume_calibration_products(
    output_dir: Path,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    """Recover stack, RMS, and scout products from an existing aligned directory."""
    output_dir = Path(output_dir)
    aligned_dir = output_dir / "aligned"
    aligned_paths = sorted([
        path
        for path in aligned_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".fit", ".fits", ".fts"}
    ], key=frame_sort_key)
    if not aligned_paths:
        raise ValueError(f"No aligned FITS files found under {aligned_dir}")
    preview_frame_width = None
    preview_frame_height = None
    with fits.open(aligned_paths[0], memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.asarray(hdu.data).ndim == 2:
                header = hdu.header.copy()
                preview_frame_height, preview_frame_width = np.asarray(hdu.data).shape
                break
        else:
            raise ValueError(f"No 2D image HDU found in {aligned_paths[0]}")
    calibrated_dir = output_dir / "calibrated"
    _require_current_alignment(aligned_paths, calibrated_dir)
    existing_manifest = _load_calibration_manifest(output_dir) or {}
    workflow_mode = normalize_science_preset(existing_manifest.get("workflow_mode", "variable_star"))
    existing_by_path = {
        path_key(item["aligned"]): dict(item)
        for item in existing_manifest.get("frames", [])
        if item.get("aligned")
    }
    products: list[dict[str, object]] = []
    included_paths: list[Path] = []
    accepted_metrics: list[dict[str, object]] = []
    measured_metrics = _scan_recovery_quality_metrics(
        aligned_paths, existing_by_path, log, progress
    )
    for aligned_path in aligned_paths:
        resolved_aligned = path_key(aligned_path)
        previous = dict(existing_by_path.get(resolved_aligned, {}))
        if resolved_aligned in measured_metrics:
            previous["quality_metrics"] = measured_metrics[resolved_aligned]
        product = _frame_product(
            output_dir,
            None,
            calibrated_dir / aligned_path.name,
            aligned_path,
            accepted_metrics,
            previous=previous,
        )
        products.append(product)
        if product.get("included", True):
            included_paths.append(aligned_path)
            accepted_metrics.append(dict(product["quality_metrics"]))
    products = _apply_sequence_frame_quality_flags(output_dir, products)
    included_paths = [
        Path(item["aligned"]) for item in products if item.get("included", True)
    ]
    log(f"Recovery mode: found {len(aligned_paths)} aligned calibrated light(s)")
    master_bias_path = output_dir / "masters" / "master_bias.fits"
    mask_path = bad_pixel_mask_path(output_dir)
    manifest = {
        "master_dark": str((output_dir / "masters" / "master_dark.fits").resolve()),
        "master_flat": str((output_dir / "masters" / "master_flat.fits").resolve()),
        "master_bias": str(master_bias_path.resolve()) if master_bias_path.exists() else None,
        "bad_pixel_mask": str(mask_path.resolve()) if mask_path.exists() else None,
        "calibrated_dir": str(calibrated_dir.resolve()),
        "aligned_dir": str(aligned_dir.resolve()),
        "frames": products,
        "stacked_frame_count": len(included_paths),
        "excluded_frame_count": sum(not item.get("included", True) for item in products),
        "review_pending_count": sum(
            bool(item.get("quality_flags")) and not item.get("review_decision")
            for item in products
        ),
        "preview_frame_width": int(preview_frame_width) if preview_frame_width is not None else None,
        "preview_frame_height": int(preview_frame_height) if preview_frame_height is not None else None,
        "workflow_mode": workflow_mode,
        "science_preset": workflow_mode,
        "photometry_enabled": workflow_mode not in COLOR_PRESETS,
        "color_enabled": workflow_mode in COLOR_PRESETS,
        "staging_root": existing_manifest.get("staging_root"),
        "archive_dir": existing_manifest.get("archive_dir"),
        "archive_on_complete": bool(existing_manifest.get("archive_on_complete", False)),
        "master_flats": existing_manifest.get("master_flats", {}),
    }
    _write_calibration_manifest(output_dir, manifest)
    return manifest


def path_key(path: object) -> str:
    """Comparable form of a path without touching the filesystem.

    Path.resolve() costs ~11 ms per call on a Windows drive mounted in WSL,
    so resolving every manifest path made a single Keep/Reject take 7+ s on
    a 619-frame run. Manifest paths are already absolute, so abspath gives
    the same string as resolve() for them.
    """
    return os.path.abspath(str(path))


def _frame_index(frames: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {path_key(frame["aligned"]): frame for frame in frames if frame.get("aligned")}


def _find_frame(index: dict[str, dict[str, object]], aligned_path: object) -> dict[str, object] | None:
    frame = index.get(path_key(aligned_path))
    if frame is None:  # e.g. a symlinked spelling: one real resolve as a fallback
        frame = index.get(path_key(Path(aligned_path).resolve()))
    return frame


def apply_frame_reviews(
    output_dir: Path,
    decisions: list[tuple[object, bool]],
) -> tuple[dict[str, object], list[dict[str, str]]]:
    """Apply many Keep/Reject decisions with one manifest read and one write.

    Returns the manifest and the decisions that were refused (failed
    registration cannot be kept).
    """
    output_dir = Path(output_dir)
    _cancel_background_scout(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    index = _frame_index(manifest.get("frames", []))
    skipped = []
    for aligned_path, included in decisions:
        frame = _find_frame(index, aligned_path)
        if frame is None:
            skipped.append({"aligned": str(aligned_path),
                            "reason": f"Aligned frame is not present in the manifest: {aligned_path}"})
            continue
        if included and not frame.get("alignment_reliable", True):
            skipped.append({"aligned": str(aligned_path), "reason": (
                f"{Path(str(aligned_path)).name} failed star-pattern registration, so its aligned pixels do not "
                "line up with the reference and it cannot be stacked. Run Execute Calibration again "
                "(alignment now handles camera rotation), or leave it excluded.")})
            continue
        frame["included"] = bool(included)
        frame["review_decision"] = "keep" if included else "exclude"
    if len(skipped) == len(decisions):
        return manifest, skipped  # nothing changed; leave the manifest untouched
    return _finish_frame_review(output_dir, manifest), skipped


def apply_frame_review(
    output_dir: Path,
    aligned_path: Path,
    included: bool,
) -> dict[str, object]:
    manifest, skipped = apply_frame_reviews(output_dir, [(aligned_path, included)])
    if skipped:
        raise ValueError(skipped[0]["reason"])
    return manifest


def _finish_frame_review(output_dir: Path, manifest: dict[str, object]) -> dict[str, object]:
    frames = manifest.get("frames", [])
    manifest["stacked_frame_count"] = sum(item.get("included", True) for item in frames)
    manifest["excluded_frame_count"] = sum(
        not item.get("included", True) for item in frames
    )
    manifest["review_pending_count"] = sum(
        bool(item.get("quality_flags")) and not item.get("review_decision")
        for item in frames
    )
    for stale_key in [
        "aligned_stack",
        "aligned_stack_preview",
        "variability_rms",
        "variability_rms_preview",
        "variability_noise_ratio", "variability_noise_preview", "variability_sky_noise", "variability_noise",
        "rms_candidates",
        "photometry_sources",
        "vetting_summary",
        "wcs_candidate_identities",
        "wcs_source_identities",
        "stack_method",
        "imaging_products",
        "color_products",
        "stack_normalization",
    ]:
        manifest.pop(stale_key, None)
    # Weights and scales are relative to the stack's reference frame, which
    # a review change may remove; the next build recomputes them.
    _clear_stack_normalization(frames)
    return _write_calibration_manifest(output_dir, manifest)


def rebuild_reviewed_calibration_products(
    output_dir: Path,
    log: Log = print,
    progress: Progress = lambda _: None,
    stack_method: str | None = None,
    background_scout: bool = False,
    stack_options: dict[str, object] | None = None,
) -> dict[str, object]:
    """Stack the reviewed frames.

    ``stack_method`` None or "auto" picks the preset default (weighted
    winsorized mean for DSO, median otherwise). ``stack_options`` may set
    "normalize" (default True), "background" ("offset" or "plane"),
    "fwhm_weighting", "color_fallback" and, for DSO, "ha_strength" (0-5,
    default 1: how much continuum-subtracted Hα the preview adds to red).
    """
    output_dir = Path(output_dir)
    _cancel_background_scout(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    products = list(manifest.get("frames", []))
    aligned_paths = [
        Path(item["aligned"]) for item in products if item.get("included", True)
    ]
    if not aligned_paths:
        raise ValueError("At least one reviewed light must remain included")
    _require_current_alignment(aligned_paths, output_dir / "calibrated")
    with fits.open(aligned_paths[0], memmap=False) as hdul:
        header = next(
            hdu.header.copy()
            for hdu in hdul
            if hdu.data is not None and np.asarray(hdu.data).ndim == 2
        )
    log(
        "Preparing reference field from "
        f"{len(aligned_paths)} accepted exposures; light curves measure each exposure separately"
    )
    return _finalize_calibration_products(
        output_dir,
        aligned_paths,
        header,
        Path(manifest["master_dark"]),
        Path(manifest["master_flat"]),
        products,
        log,
        progress,
        stack_method=stack_method,
        background_scout=background_scout,
        workflow_mode=normalize_science_preset(manifest.get("workflow_mode", "variable_star")),
        staging_root=Path(str(manifest["staging_root"])) if manifest.get("staging_root") else None,
        archive_dir=Path(str(manifest["archive_dir"])) if manifest.get("archive_dir") else None,
        archive_on_complete=bool(manifest.get("archive_on_complete", False)),
        stack_options=stack_options,
        detail=verbose_logger(log, bool(manifest.get("verbose", False))),
    )


def _calibration_options(config: CalibrationConfig) -> dict[str, object]:
    """Corrections, beyond the input file lists, that change calibrated pixels.

    Cosmetic correction defaults on for DSO imaging and off for photometry,
    which flags apertures touching masked pixels instead (see
    calibration.bad_pixels_in_aperture). Dark scaling is off by default.
    """
    cosmetic = getattr(config, "cosmetic_correction", None)
    flat_map, _, start, end = flat_filter_mapping(config)
    return {
        "cosmetic_correction": bool(config.workflow_mode in COLOR_PRESETS) if cosmetic is None else bool(cosmetic),
        "dark_scaling": bool(getattr(config, "dark_scaling", False)),
        "dark_offset_shift": bool(getattr(config, "dark_offset_shift", False)),
        "dark_optimization": bool(getattr(config, "dark_optimization", False)),
        "flat_filter_map": flat_map,
        "flat_map_nights": [start, end] if flat_map != "labelled" and (start or end) else None,
    }


def _light_offset_pedestal(config: CalibrationConfig, light_header: fits.Header, master_bias, bias_header,
                           log: Log) -> tuple[float, str]:
    """Pedestal at the lights' offset, from a matching master bias or dark flats."""
    if master_bias is not None and bias_header is not None and bias_matches(light_header, bias_header):
        return float(np.nanmedian(master_bias[::4, ::4])), "master bias"
    matching = []
    for path in config.dark_flats:
        header = frame_header(path)
        exposure = header.get("EXPTIME", header.get("EXPOSURE"))
        if bias_matches(light_header, header) and exposure is not None and float(exposure) <= 1.0:
            matching.append(path)
    if matching:
        return pedestal_level(matching), f"{len(matching)} dark flat(s) (short exposures at the light offset)"
    raise ValueError(
        "Shifting darks to the light offset needs a pedestal reference at the lights' gain and offset: bias frames, "
        "or short dark flats taken at that offset. None were found. Take bias frames at the lights' offset, or "
        "take darks at the lights' offset.")


def _check_calibration_inputs(config: CalibrationConfig, masters_dir: Path) -> None:
    """Never silently reuse intermediates after a change of calibration inputs."""
    path = config.output_dir / "calibration_inputs.json"
    current = {key: [str(p.resolve()) for p in getattr(config, key, [])]
               for key in ("darks", "flats", "dark_flats", "biases")}
    options = _calibration_options(config)
    previous = json.loads(path.read_text()) if path.exists() else _load_calibration_manifest(config.output_dir)
    if previous is not None and all(key in previous for key in ("darks", "flats")):
        if any(previous.get(key, []) != current[key] for key in current):
            raise ValueError("Calibration inputs changed. Choose a new output directory to avoid reusing old calibrated images.")
        saved_options = previous.get("calibration_options")
        if isinstance(saved_options, dict) and any(saved_options.get(key, value) != value for key, value in options.items()):
            raise ValueError("Calibration options changed (cosmetic correction, dark scaling or flat filter labels). "
                             "Choose a new output directory; the calibrated checkpoints were made with different options.")
    else:
        legacy_flats = list(masters_dir.glob("master_flat*.fits"))
        if legacy_flats and (config.dark_flats or any(
            fits.getheader(master).get("FLATDSRC") == "DARKFLAT" for master in legacy_flats
        )):
            raise ValueError("Dark-flat inputs cannot be verified for this old checkpoint. Choose a new output directory to rebuild calibration.")
        for key, filename in (("darks", "master_dark.fits"), ("flats", "master_flat.fits")):
            master = masters_dir / filename
            if master.exists() and bool(fits.getheader(master).get("NEONSKIP", False)) != (not current[key]):
                raise ValueError("Calibration corrections changed. Choose a new output directory; this checkpoint uses different corrections.")
    if config.flats:
        for master in masters_dir.glob("master_flat*.fits"):
            header = fits.getheader(master)
            if header.get("FLATVER") != FLAT_CALIBRATION_VERSION:
                raise ValueError("Flat calibration has changed. Choose a new output directory to rebuild the masters and calibrated images with exposure-aware flat correction.")
            # Masters from before the option was recorded were built as labelled.
            if str(header.get("FLATMAP", "labelled")).lower() != options["flat_filter_map"]:
                raise ValueError(f"The master flats in this output directory were built with flat filter labels "
                                 f"'{header.get('FLATMAP', 'labelled')}', not '{options['flat_filter_map']}'. Choose a new "
                                 "output directory so the flats and the lights calibrated with them are rebuilt.")
    stale = []
    for master in (masters_dir / "master_dark.fits", masters_dir / "master_bias.fits",
                   *sorted(masters_dir.glob("master_bias_*.fits")),
                   *sorted(masters_dir.glob("master_dark_flat_*.fits")),
                   *sorted(masters_dir.glob("master_dark_*s.fits"))):
        if master.exists():
            header = fits.getheader(master)
            if not header.get("NEONSKIP", False) and header.get("MASTVER") != MASTER_CALIBRATION_VERSION:
                stale.append(master.name)
    if stale:
        raise ValueError(f"Master calibration frames ({', '.join(stale)}) were median-combined by an older version. "
                         "Choose a new output directory to rebuild them with the sigma-clipped mean "
                         "(lower noise, no posterization of quantized data).")
    _write_json_atomic(path, {**current, "calibration_options": options})


def _require_current_alignment(paths: list[Path], calibrated_dir: Path) -> None:
    for path in paths:
        if (calibrated_dir / path.name).exists() and fits.getheader(path).get("ALNVER") != ALIGNMENT_VERSION:
            raise ValueError("These aligned files predate meridian-flip handling. Run Execute Calibration "
                             "with the same inputs and output directory to rebuild alignment from the calibrated frames.")


def alignment_interpolation(workflow_mode: str) -> str:
    """Cubic for imaging stacks; bilinear keeps the variability noise model valid."""
    return "cubic" if normalize_science_preset(workflow_mode) in COLOR_PRESETS else "bilinear"


def _alignment_checkpoint_current(path: Path, enabled: bool, reference_name: str,
                                  interpolation: str | None = None) -> bool:
    if not path.exists():
        return False
    header = fits.getheader(path)
    return (header.get("ALNVER") == ALIGNMENT_VERSION
            and bool(header.get("ALNEN")) == enabled
            and header.get("ALNREF") == reference_name
            # Frames aligned before ALNINTP existed were resampled bilinearly.
            and (interpolation is None or not enabled
                 or str(header.get("ALNINTP", "bilinear")).lower() == interpolation))


_CLOUD_FOLDERS = (("onedrive", "OneDrive"), ("dropbox", "Dropbox"), ("icloud", "iCloud Drive"),
                  ("google drive", "Google Drive"), ("googledrive", "Google Drive"), ("my drive", "Google Drive"))


def cloud_sync_folder(path: Path) -> str | None:
    """Name of the file-sync service whose folder contains ``path``, if any."""
    resolved = Path(path).resolve()
    for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(variable)
        if root:
            try:
                if resolved.is_relative_to(Path(root).resolve()):
                    return "OneDrive"
            except (OSError, ValueError):
                pass
    for part in resolved.parts:
        name = part.strip().lower()
        for marker, service in _CLOUD_FOLDERS:
            if name.startswith(marker):
                return service
    return None


def _warn_cloud_output(config: CalibrationConfig, log: Log) -> None:
    service = cloud_sync_folder(config.output_dir)
    if service is None:
        return
    try:
        header = fits.getheader(config.lights[0])
        pixels = int(header["NAXIS1"]) * int(header["NAXIS2"])
    except (OSError, KeyError, TypeError, ValueError):
        pixels = 0
    gigabytes = 2 * len(config.lights) * pixels * 4 / 1e9
    amount = f"about {gigabytes:.0f} GB of" if gigabytes >= 1 else "its"
    log(f"WARNING: output directory {config.output_dir} is inside a {service} folder. Calibration writes {amount} "
        f"calibrated and aligned frames there; syncing them slows the run, can lock files while they are written "
        f"and fills cloud storage. Choose a local folder outside {service}; archive_dir can still copy the "
        "finished products somewhere synced.")


def _calibration_workers(config: CalibrationConfig, shape: tuple[int, int], log: Log) -> int:
    """Bounded calibrate+align worker count: requested, CPU and free-RAM limits.

    Set CalibrationConfig.parallel_workers (or NEON_CALIBRATION_WORKERS) to a
    count or "auto"; the default 1 keeps the sequential path.
    """
    requested = getattr(config, "parallel_workers", None)
    if requested is None:
        requested = os.environ.get("NEON_CALIBRATION_WORKERS") or 1
    text = str(requested).strip().lower()
    try:
        wanted = CALIBRATION_WORKERS_MAX if text in ("auto", "0") else int(text)
    except ValueError:
        log(f"WARNING: ignoring invalid calibration worker count {requested!r}; calibrating sequentially")
        return 1
    if wanted <= 1:
        return 1
    per_worker_mb = shape[0] * shape[1] * CALIBRATION_WORKER_BYTES_PER_PIXEL / 2 ** 20
    available = _available_memory_mb()
    memory_limit = max(1, int(available * 0.5 // max(per_worker_mb, 1.0))) if available is not None else 2
    cpu_limit = max(1, (os.cpu_count() or 2) // 2)
    workers = max(1, min(wanted, CALIBRATION_WORKERS_MAX, cpu_limit, memory_limit))
    log(f"Parallel calibrate+align: {workers} worker(s) (requested {requested}; about {per_worker_mb:.0f} MB per "
        f"worker, {'unknown' if available is None else f'{available} MB'} RAM available). Frames are checkpointed "
        "and quality-reviewed in acquisition order.")
    return workers


@dataclass(eq=False)
class _DarkGroup:
    """One master dark: the camera mode and exposure it was taken at, and its file."""
    exposure: float | None
    master: np.ndarray
    header: fits.Header
    level: float = 0.0
    hot: tuple[np.ndarray, np.ndarray] | None = None
    mode: CameraMode | None = None
    path: Path | None = None          # the file this master dark was written to; None without darks
    tag: str = ""                     # camera-mode tag; '' when the run has one mode
    bias: np.ndarray | None = None    # master bias of the same camera mode
    bias_path: Path | None = None


@dataclass
class _DarkPlan:
    """A master dark to build or reuse: its camera mode, exposure, frames and file."""
    mode: CameraMode
    exposure: float | None
    members: list[Path]
    tag: str = ""
    path: Path | None = None
    labels: Counter = field(default_factory=Counter)   # (mode label, source) -> frames


@dataclass
class _BiasPlan:
    """A master bias of one camera mode."""
    mode: CameraMode
    members: list[Path]
    path: Path
    tag: str = ""
    master: np.ndarray | None = None
    header: fits.Header | None = None
    labels: Counter = field(default_factory=Counter)


def _exposure_label(exposure: float | None) -> str:
    return f"{exposure:g} s" if exposure is not None else "unknown-exposure"


def _label_counts(headers) -> Counter:
    """(HCG/LCG/HDR, source) -> number of frames, for frames whose header carries a mode label."""
    return Counter((str(header[MODE_LABEL_CARD]), str(header.get(MODE_SOURCE_CARD, "")))
                   for header in headers if MODE_LABEL_CARD in header)


def _label_text(counts: Counter, total: int) -> str:
    parts = [f"{label} from {MODE_SOURCES.get(source, 'an earlier run')} ({count})"
             for (label, source), count in sorted(counts.items())]
    unlabelled = total - sum(counts.values())
    if unlabelled:
        parts.append(f"no mode label ({unlabelled})")
    return ", ".join(parts)


def _require_reusable_master(path: Path, members: list[Path]) -> None:
    """Refuse a checkpointed master combined from another number of frames.

    A run made before darks and biases were kept apart by camera mode may hold
    one master averaged over HCG and LCG frames; its calibrated lights do not
    record which master they used, so only a fresh output directory is safe.
    """
    header = fits.getheader(path)
    combined = header.get("NCOMBINE")
    if header.get("NEONSKIP") or combined is None or int(combined) == len(members):
        return
    raise ValueError(f"{path.name} in this output directory was combined from {int(combined)} frame(s), but its "
                     f"camera-mode and exposure group now has {len(members)} (masters are built per camera mode, "
                     "e.g. HCG and LCG apart). Choose a new output directory so the masters and the lights "
                     "calibrated with them are rebuilt.")


def _dark_exposure_groups(darks: list[Path]) -> list[tuple[float | None, list[Path]]]:
    """Dark frames grouped by exposure, longest first."""
    groups: list[tuple[float | None, list[Path]]] = []
    for path in darks:
        exposure = _exposure(fits.getheader(path))
        for known, members in groups:
            if (known is None and exposure is None) or (
                    known is not None and exposure is not None and np.isclose(known, exposure, rtol=1e-4, atol=1e-4)):
                members.append(path)
                break
        else:
            groups.append((exposure, [path]))
    return sorted(groups, key=lambda group: -(group[0] or 0.0))


def _used_exposure_groups(groups: list[tuple[float | None, list[Path]]], light_exposures: set[float | None],
                          scaling: bool, log: Log, where: str = "") -> list[tuple[float | None, list[Path]]]:
    """The exposure groups of one camera mode's darks that some light needs, longest first.

    Without scaling a light uses the dark of its own exposure; with scaling,
    the nearest exposure. ``where`` names the mode in the log.
    """
    if len(groups) <= 1:
        return groups
    used = []
    for exposure, members in groups:
        if exposure is None:
            continue
        wanted = any(value is not None and np.isclose(value, exposure, rtol=1e-4, atol=1e-4) for value in light_exposures)
        if not wanted and scaling:
            wanted = any(value is not None and min(groups, key=lambda group: abs(np.log((group[0] or 1e-9) / value)))[0]
                         == exposure for value in light_exposures)
        if wanted:
            used.append((exposure, members))
        else:
            log(f"Dark group {exposure:g} s{where} ({len(members)} frame(s)) is not used: no lights at that exposure"
                + (" in that mode" if where else ""))
    if not used:
        return groups[:1]
    if len(used) > 1:
        log(f"Master darks per exposure{where}: " + ", ".join(f"{exposure:g} s from {len(members)} frame(s)"
                                                              for exposure, members in used))
    return used


def _light_dark_modes(lights: list[Path], light_headers: dict[Path, fits.Header], modes: list[CameraMode],
                      ignore: tuple[str, ...] = ()) -> dict[Path, CameraMode]:
    """The dark camera mode each light is calibrated in; never another mode's darks."""
    result = {}
    for path in lights:
        mode = camera_mode(light_headers[path])
        matches = match_camera_mode(mode, modes, ignore)
        if len(matches) != 1:
            raise ValueError(f"No single master-dark camera mode for {path.name} ({mode.label()}): "
                             + ("no darks were taken in that mode." if not matches else
                                "its header cannot tell " + " | ".join(m.label() for m in matches) + " apart.")
                             + " Darks are never used across camera modes.")
        result[path] = matches[0]
    return result


def _used_dark_groups(darks: list[Path], lights: list[Path], scaling: bool, log: Log,
                      light_headers: dict[Path, fits.Header] | None = None,
                      ignore: tuple[str, ...] = ()) -> list[_DarkPlan]:
    """Master darks some light needs, one per camera mode and exposure; the first is master_dark.fits.

    A light uses the darks of its own camera mode (calibration.camera_mode)
    only: those of its own exposure, or with scaling the nearest exposure.
    With one camera mode (the usual case) the plans, file names and log lines
    are those of exposure-only grouping. With several, the mode most lights
    use comes first; ``ignore`` lists cards a light may differ in (OFFSET when
    darks are shifted to the light offset).
    """
    if light_headers is None:
        light_headers = {path: frame_header(path) for path in lights}
    dark_headers = {path: frame_header(path) for path in darks}
    by_mode = group_by_mode([(path, dark_headers[path]) for path in darks])

    def labels(group: list[Path]) -> Counter:
        return _label_counts(dark_headers[path] for path in group)

    if len(by_mode) == 1:
        mode, members = by_mode[0]
        exposures = {_exposure(light_headers[path]) for path in lights}
        return [_DarkPlan(mode, exposure, group, labels=labels(group))
                for exposure, group in _used_exposure_groups(_dark_exposure_groups(members), exposures, scaling, log)]
    modes = [mode for mode, _ in by_mode]
    light_modes = _light_dark_modes(lights, light_headers, modes, ignore)
    counts = Counter(light_modes[path] for path in lights)
    first_light = {mode: next((index for index, path in enumerate(lights) if light_modes[path] == mode), len(lights))
                   for mode in modes}
    used_modes = sorted((mode for mode in modes if counts[mode]), key=lambda mode: (-counts[mode], first_light[mode]))
    tags = mode_tags(used_modes)
    plans: list[_DarkPlan] = []
    for mode, members in by_mode:
        if not counts[mode]:
            log(f"Darks in camera mode {mode.label()} ({len(members)} frame(s)) are not used: no lights in that mode")
    for mode in used_modes:
        members = dict(by_mode)[mode]
        exposures = {_exposure(light_headers[path]) for path in lights if light_modes[path] == mode}
        where = f" in camera mode {tags[mode]}" if tags[mode] else ""
        for exposure, group in _used_exposure_groups(_dark_exposure_groups(members), exposures, scaling, log, where):
            plans.append(_DarkPlan(mode, exposure, group, tags[mode], labels=labels(group)))
    return plans


def _bias_plans(biases: list[Path], masters_dir: Path, primary_mode: CameraMode | None) -> list[_BiasPlan]:
    """One master bias per camera mode; master_bias.fits is the one matching the main darks' mode."""
    headers = {path: frame_header(path) for path in biases}
    groups = group_by_mode([(path, headers[path]) for path in biases])

    def labels(group: list[Path]) -> Counter:
        return _label_counts(headers[path] for path in group)

    if len(groups) <= 1:
        return [_BiasPlan(mode, members, masters_dir / "master_bias.fits", labels=labels(members))
                for mode, members in groups]
    modes = [mode for mode, _ in groups]
    matches = match_camera_mode(primary_mode, modes) if primary_mode is not None else []
    primary = matches[0] if len(matches) == 1 else modes[0]
    tags = mode_tags(modes)
    members = dict(groups)
    return [_BiasPlan(mode, members[mode], masters_dir / ("master_bias.fits" if mode == primary
                                                          else f"master_bias_{tags[mode]}.fits"), tags[mode],
                      labels=labels(members[mode]))
            for mode in [primary, *(mode for mode in modes if mode != primary)]]


def _bias_for(mode: CameraMode | None, plans: list[_BiasPlan], ignore: tuple[str, ...] = ()) -> _BiasPlan | None:
    """The master bias of a camera mode, or None when no bias (or no single one) matches it."""
    if mode is None or not plans:
        return None
    matches = match_camera_mode(mode, [plan.mode for plan in plans], ignore)
    return next(plan for plan in plans if plan.mode == matches[0]) if len(matches) == 1 else None


def _log_camera_modes(plans: list[_DarkPlan], bias_plans: list[_BiasPlan], groups: list[_DarkGroup],
                      lights: list[Path], light_headers: dict[Path, fits.Header], darks: "_DarkSelector",
                      log: Log) -> None:
    """Say where each group's HCG/LCG/HDR label came from, and which masters each mode's lights use."""
    light_labels = _label_counts(light_headers[path] for path in lights)
    if light_labels or any(plan.labels for plan in (*plans, *bias_plans)):
        log("Camera mode labels (HCG/LCG/HDR from a mode folder on the path, else a header card naming the mode): "
            f"lights: {_label_text(light_labels, len(lights))}")
        for plan in plans:
            log(f"Camera mode label of {plan.path.name} ({_exposure_label(plan.exposure)} darks): "
                f"{_label_text(plan.labels, len(plan.members))}")
        for plan in bias_plans:
            log(f"Camera mode label of {plan.path.name} (biases): {_label_text(plan.labels, len(plan.members))}")
    modes = list(dict.fromkeys(group.mode for group in groups if group.mode is not None))
    if len(modes) <= 1:
        return
    used = Counter(id(darks.group_for(light_headers[path])) for path in lights)
    log(f"Camera modes: {len(modes)}; each light is calibrated with the darks and bias of its own mode only.")
    for mode in modes:
        mode_groups = [group for group in groups if group.mode == mode]
        lights_in_mode = sum(used[id(group)] for group in mode_groups)
        masters = ", ".join(f"{group.path.name} ({_exposure_label(group.exposure)}, {used[id(group)]} light(s))"
                            for group in mode_groups if group.path is not None)
        bias = _bias_for(mode, bias_plans)
        log(f"Camera mode {mode_groups[0].tag}: {mode.label()}: {lights_in_mode} light(s); master dark(s) {masters}; "
            f"master bias {bias.path.name if bias else 'none'}")


def _camera_mode_records(groups: list[_DarkGroup], plans: list[_DarkPlan], bias_plans: list[_BiasPlan],
                         lights: list[Path], light_headers: dict[Path, fits.Header],
                         darks: "_DarkSelector") -> list[dict[str, object]]:
    """Manifest summary: each camera mode's settings, light count and the master darks and bias it uses."""
    used = Counter(id(darks.group_for(light_headers[path])) for path in lights)
    records = []
    for mode in dict.fromkeys(group.mode for group in groups if group.mode is not None):
        mode_groups = [group for group in groups if group.mode == mode]
        sources = Counter()
        for plan in plans:
            if plan.mode == mode:
                sources.update({MODE_SOURCES.get(source, source): count for (_, source), count in plan.labels.items()})
        bias = _bias_for(mode, bias_plans)
        records.append({
            "tag": mode_groups[0].tag or None,
            "label": mode.label(),
            "settings": dict(mode.cards),
            "mode_label": mode.mode_label,
            "mode_label_sources": dict(sources),   # where the darks' label came from: frames per source
            "lights": sum(used[id(group)] for group in mode_groups),
            "master_darks": {(f"{group.exposure:g}" if group.exposure is not None else "unknown"):
                             os.path.abspath(group.path) for group in mode_groups if group.path is not None},
            "master_bias": os.path.abspath(bias.path) if bias is not None else None,
        })
    return records


def _remove_leaked_dark_light(entries: list[tuple[np.ndarray, fits.Header, Path]], master_bias: np.ndarray,
                              log: Log) -> list[tuple[np.ndarray, fits.Header, Path]]:
    """Take the leaked light out of master darks that saw it (calibration.find_light_leaked_darks).

    The leaked master is kept beside it as ``<name>_light_leaked.fits``; the
    cleaned one carries DARKSRC, which calibrated lights record, so lights
    calibrated with the leaked dark are calibrated again.
    """
    leaked = find_light_leaked_darks([(_exposure(header), master, header) for master, header, _ in entries], master_bias)
    result = list(entries)
    for index, info in sorted(leaked.items()):
        master, header, path = entries[index]
        kept = path.with_name(f"{path.stem}_light_leaked.fits")
        write_fits(kept, master, header)
        thermal = info["clean_rate"] * info["exposure"]
        cleaned = remove_dark_light(master, master_bias, thermal)
        header = header.copy()
        header["DARKSRC"] = (f"leak removed; thermal {info['clean_rate']:.3g} ADU/s from {info['clean_exposure']:g} s",
                             "large-scale light taken out")
        header["DARKLEAK"] = (round(float(info["rate"]), 3), "ADU/s above bias before cleaning (saw light)")
        write_fits(path, cleaned, header)
        result[index] = (cleaned, fits.getheader(path), path)
        log(f"WARNING: the {info['exposure']:g} s darks saw light: their signal above bias builds at "
            f"{info['rate']:.1f} ADU/s with a {info['structure']:.0f} ADU large-scale pattern, against "
            f"{info['clean_rate']:.2f} ADU/s in the {info['clean_exposure']:g} s darks. Subtracting them would print "
            "that pattern on every light as blotches no background extraction can remove. Its smooth light was taken "
            "out (hot pixels and the pixel pattern kept); the original master is kept as "
            f"{kept.name}. Take darks with the telescope capped and the camera covered, in the dark.")
    return result


def _stamp_dark_source(header: fits.Header, darks: "_DarkSelector", source_header: fits.Header) -> None:
    """Record the master dark (and bias, camera mode) a light was calibrated with in its header."""
    group = darks.group_for(source_header)
    source = group.header.get("DARKSRC")
    if source:
        header["DARKSRC"] = (str(source)[:68], "master dark used (cleaned of leaked light)")
    if group.path is not None:
        header["DARKMAST"] = (group.path.name[:68], "master dark used for this light")
    if group.tag:
        header["CAMMODE"] = (group.tag[:68], "camera mode of the master dark used")
    if darks.enabled and group.bias_path is not None:
        header["BIASMAST"] = (group.bias_path.name[:68], "master bias used to scale the dark")
    for key in (MODE_LABEL_CARD, MODE_SOURCE_CARD):
        if key in source_header:
            header[key] = (source_header[key], source_header.comments[key])


def _calibrated_current(calibrated_path: Path, darks: "_DarkSelector", source_header: fits.Header) -> bool:
    """A calibrated light can be reused while the master dark it was made with is still the one in use.

    Lights calibrated before DARKMAST was recorded are judged on DARKSRC alone.
    """
    if not calibrated_path.exists():
        return False
    header = fits.getheader(calibrated_path)
    group = darks.group_for(source_header)
    if str(header.get("DARKSRC", "")) != str(group.header.get("DARKSRC", "")):
        return False
    used = header.get("DARKMAST")
    return used is None or group.path is None or str(used) == group.path.name


def _group_dark_path(masters_dir: Path, exposure: float | None, primary: bool, suffix: str = "",
                     tag: str = "") -> Path:
    """master_dark.fits for the main group; master_dark[_<mode tag>]_<exposure>s.fits for the others."""
    if primary:
        return masters_dir / f"master_dark{suffix}.fits"
    stem = f"master_dark_{tag}" if tag else "master_dark"
    return masters_dir / (f"{stem}_{exposure:g}s{suffix}.fits" if exposure is not None else f"{stem}{suffix}.fits")


class _DarkSelector:
    """The master dark for each light, optionally scaled from a bias-subtracted dark.

    Each light gets a master dark of its own camera mode only (several modes,
    e.g. HCG and LCG lights in one run). Within the mode, with several master
    darks (one per exposure), the one at its own exposure; with dark scaling,
    the nearest exposure, scaled with that mode's bias. ``ignore`` lists the
    cards a light may differ in from its darks (OFFSET when they are shifted).
    """

    def __init__(self, groups: list[_DarkGroup], enabled: bool, optimize: bool = False,
                 ignore: tuple[str, ...] = ()) -> None:
        self.enabled = enabled and all(group.bias is not None for group in groups)
        self._lock = threading.Lock()
        self._cache: dict[tuple[int, float], np.ndarray] = {}
        self.optimize = optimize
        self.ignore = ignore
        self.groups = [self._prepare(group) for group in groups]
        self.modes = list(dict.fromkeys(group.mode for group in self.groups if group.mode is not None))

    def _prepare(self, group: _DarkGroup) -> _DarkGroup:
        master = group.master
        if self.optimize:
            # Hot pixels carry the dark-current signal the fit uses. The
            # median level stands in for the dark's pedestal: only the excess
            # above it is scaled.
            group.level = float(np.median(master[::4, ::4]))
            excess = master - group.level
            rows, columns = np.nonzero(excess > DARK_OPTIMIZE_MIN_EXCESS)
            strongest = np.argsort(excess[rows, columns])[::-1][:DARK_OPTIMIZE_PIXELS]
            group.hot = (rows[strongest], columns[strongest])
        return group

    def group_for(self, header: fits.Header) -> _DarkGroup:
        """The light's master dark: its own camera mode, then its own (or the nearest) exposure.

        ``header`` should carry the folder-name mode (calibration.frame_header).
        """
        groups = self.groups
        if len(self.modes) > 1:
            mode = camera_mode(header)
            matches = match_camera_mode(mode, self.modes, self.ignore)
            if len(matches) != 1:
                raise ValueError(f"No master dark in the light's camera mode ({mode.label()}): "
                                 + ("none was built for it" if not matches else "its header cannot tell "
                                    + " | ".join(match.label() for match in matches) + " apart")
                                 + ". Darks are never used across camera modes.")
            groups = [group for group in self.groups if group.mode == matches[0]]
        if len(groups) == 1:
            return groups[0]
        exposure = _exposure(header)
        if exposure is None:
            return groups[0]
        for group in groups:
            if group.exposure is not None and np.isclose(group.exposure, exposure, rtol=1e-4, atol=1e-4):
                return group
        return min(groups, key=lambda group: abs(np.log(group.exposure / exposure)) if group.exposure else np.inf)

    def for_light(self, header: fits.Header, light_path: Path | None = None,
                  flat: np.ndarray | None = None) -> tuple[np.ndarray, float | None, str]:
        group = self.group_for(header)
        which = (f"{group.exposure:g} s master dark" if len(self.groups) > 1 and group.exposure else "")
        if which and group.tag:
            which = f"{which} of camera mode {group.tag} ({group.path.name if group.path else 'unsaved'})"
        if self.optimize and light_path is not None:
            light, _ = read_fits(light_path)
            fitted, used = fit_dark_scale(light, group.master, flat, group.hot, group.level)
            if fitted is None:
                return group.master, None, f"dark optimization skipped: only {used} usable hot pixel(s)"
            low, high = DARK_OPTIMIZE_RANGE
            factor = round(min(max(fitted, low), high), 3)
            dark = (np.float32(group.level) + (group.master - np.float32(group.level)) * np.float32(factor)).astype(np.float32)
            clamp = f" (fit {fitted:.3f} clamped)" if factor != round(fitted, 3) else ""
            return dark, factor, f"{which + ' ' if which else ''}dark optimized from {used} hot pixels{clamp}"
        if not self.enabled:
            return group.master, None, which
        factor, reason = dark_scale_factor(group.header, header)
        # Round so lights at nearly equal settings share one scaled dark;
        # scaling by the rounded factor keeps parallel runs deterministic.
        factor = round(factor, 3)
        if abs(factor - 1.0) < 0.005:
            return group.master, 1.0, which
        key = (self.groups.index(group), factor)
        with self._lock:
            if key not in self._cache:
                if len(self._cache) >= 4:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = scale_master_dark(group.master, group.bias, factor)
            return self._cache[key], factor, f"{which}: {reason}" if which else reason


@dataclass
class _LightJob:
    index: int
    light_path: Path
    calibrated_path: Path
    aligned_path: Path
    source_header: fits.Header
    night: str | None
    filter_name: str
    master_flat: np.ndarray | None
    reuse: bool
    recalibrate: bool = False      # the calibrated file was made with a master dark since replaced
    dark_group: _DarkGroup | None = None


@dataclass
class _LightResult:
    header: fits.Header
    aligned: np.ndarray
    aligned_header: fits.Header
    registration: FrameAlignment
    metrics: dict[str, object]
    messages: list[tuple[bool, str]]
    elapsed: float
    wcs_at_write: bool
    dark_scale: float | None = None
    cosmetic_pixels: int | None = None


@dataclass
class _CalibrationContext:
    config: CalibrationConfig
    total: int
    reference_light: Path
    registration_reference: TranslationReference
    interpolation: str
    darks: _DarkSelector
    bad_pixel_mask: np.ndarray | None
    # Replaced by the main thread when the aligned WCS is locked.
    reference_header: fits.Header


def _process_light(job: _LightJob, context: _CalibrationContext) -> _LightResult:
    """Calibrate, align, checkpoint and quality-scan one light.

    Runs in a worker thread when parallel: log lines are buffered and replayed
    by the main thread in acquisition order; nothing here touches the
    sequence state (quality baselines, pointing history, WCS locking).
    """
    started = time.monotonic()
    messages: list[tuple[bool, str]] = []

    def say(text: str) -> None:
        messages.append((False, text))

    def note(text: str) -> None:
        messages.append((True, text))

    config, name = context.config, job.light_path.name
    frame = f"{job.index + 1:03d}/{context.total:03d}"
    if job.calibrated_path.exists() and not job.recalibrate:
        say(f"Stage 02/05: reusing calibrated light {frame}: {name}")
        calibrated, header = read_fits(job.calibrated_path)
    else:
        say(f"Stage 02/05: {'re' if job.recalibrate else ''}calibrating light {frame}: {name}"
            + (" (its master dark was replaced)" if job.recalibrate else ""))
        dark, dark_scale, reason = context.darks.for_light(job.source_header, job.light_path, job.master_flat)
        if reason:
            note(f"{name}: {reason}" if dark_scale is None else f"{name}: master dark thermal signal x{dark_scale:.3f} ({reason})")
        calibrated, header = calibrate_light(job.light_path, dark, job.master_flat, detail=note,
                                             bad_pixel_mask=context.bad_pixel_mask)
        if dark_scale is not None:
            header["DARKSCAL"] = (dark_scale, "master dark thermal-signal scale")
            header["DARKOPT"] = (bool(context.darks.optimize), "scale fitted on hot pixels (dark optimization)")
        _stamp_dark_source(header, context.darks, job.source_header)
        write_fits(job.calibrated_path, calibrated, header)
    note(f"{name}: filter {job.filter_name}, observing night {job.night or 'unknown'}")
    registration = FrameAlignment()
    aligned = calibrated
    if config.align_frames and job.light_path != context.reference_light:
        registration = estimate_alignment(context.registration_reference, calibrated, log=note)
        aligned = apply_alignment(calibrated, registration, interpolation=context.interpolation)
        say(f"Stage 04/05: aligned {name}: dx={registration.shift_x:+.2f}, dy={registration.shift_y:+.2f}, "
            f"{registration.describe()}, reliable={registration.reliable}")
    # All aligned outputs live on the same reference pixel grid. Solve an
    # aligned product once, then copy only its celestial WCS cards.
    reference_header = context.reference_header
    aligned_header = propagate_celestial_wcs(header, reference_header)
    aligned_header = registration.write_header(aligned_header, config.align_frames)
    aligned_header["ALNREF"] = context.reference_light.name
    if config.align_frames:
        aligned_header["ALNINTP"] = (context.interpolation, "alignment resampling kernel")
    write_fits(job.aligned_path, aligned, aligned_header)
    metrics = measure_frame_quality(np.asarray(aligned))
    return _LightResult(
        header=header, aligned=aligned, aligned_header=aligned_header, registration=registration,
        metrics=metrics, messages=messages, elapsed=time.monotonic() - started,
        wcs_at_write=header_has_wcs(reference_header),
        dark_scale=float(header["DARKSCAL"]) if "DARKSCAL" in header else None,
        cosmetic_pixels=int(header["NEONCOSM"]) if "NEONCOSM" in header else None,
    )


def _light_results(jobs: list[_LightJob], context: _CalibrationContext, workers: int):
    """Yield (job, result) in acquisition order; checkpoint reuses have no result.

    With several workers at most workers + 1 fresh frames are in flight, which
    bounds memory, and every frame finishes writing before an error propagates.
    """
    if workers <= 1:
        for job in jobs:
            yield job, None if job.reuse else _process_light(job, context)
        return
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="calibrate")
    futures: dict[int, object] = {}
    next_job = 0
    try:
        for job in jobs:
            while next_job < len(jobs) and len(futures) < workers + 1:
                candidate = jobs[next_job]
                next_job += 1
                if not candidate.reuse:
                    futures[candidate.index] = executor.submit(_process_light, candidate, context)
            yield job, None if job.reuse else futures.pop(job.index).result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _dark_subtracted(path: Path, darks: _DarkSelector) -> np.ndarray:
    data, header = read_fits(path)
    dark = darks.for_light(with_frame_mode(header, path))[0]
    return data - dark if dark.shape == data.shape else data


def _light_masters(group: _DarkGroup, darks: _DarkSelector, camera_mode_tag: str | None) -> dict[str, object]:
    """Manifest record of a light's own camera mode and the masters it was calibrated with.

    ``camera_mode`` is the light's mode tag among the run's lights (None when
    they share one mode); quality review and stacking compare frames within it.
    """
    return {
        "camera_mode": camera_mode_tag,
        "master_dark_used": os.path.abspath(group.path) if group.path is not None else None,
        "master_bias_used": os.path.abspath(group.bias_path) if darks.enabled and group.bias_path is not None else None,
    }


def _master_provenance(path: Path, keys: tuple[str, ...]) -> dict[str, object] | None:
    if not path.exists():
        return None
    header = fits.getheader(path)
    return {"path": str(path.resolve()), **{key: header[key] for key in keys if key in header}}


CALIBRATION_INPUT_ROLES = ("darks", "flats", "dark_flats", "biases", "lights")


def run_calibration_pipeline(
    config: CalibrationConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    """Calibrate and align a run; frames given as ``<tarball>::<member>`` are extracted for the run.

    Tarball members are extracted below ``<output>/raw_extracted`` and deleted
    when the run ends, so raw frames only take their full size on disk while
    they are being calibrated; the tarballs are never changed. The manifest
    records each light's tarball address as its source, which photometry uses
    to re-extract the raw frames it checks for saturation.
    """
    config.validate()
    inputs = [path for role in CALIBRATION_INPUT_ROLES for path in getattr(config, role)]
    if not any(is_member_path(path) for path in inputs):
        return _run_calibration_pipeline(config, log, progress)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with extracted_inputs(inputs, config.output_dir / RAW_EXTRACTION_DIR, log) as mapping:
        staged = replace(config, **{role: [resolve_archive_path(path, mapping) for path in getattr(config, role)]
                                    for role in CALIBRATION_INPUT_ROLES})
        manifest = _run_calibration_pipeline(staged, log, progress)
        manifest = _record_archive_sources(config.output_dir, manifest, mapping)
    return manifest


def _record_archive_sources(output_dir: Path, manifest: dict[str, object],
                            mapping: dict[str, Path]) -> dict[str, object]:
    """Point the manifest's raw-frame paths at their tarball members instead of the deleted extracted copies."""
    # The manifest holds resolved paths; compare canonical forms so a symlinked
    # output folder, a Windows 8.3 short name or a different letter case still match.
    def canonical(value: object) -> str:
        return os.path.normcase(os.path.realpath(str(value)))

    original = {canonical(path): member for member, path in mapping.items()}

    def persistent(value: object) -> object:
        return original.get(canonical(value), value) if value else value

    for frame in manifest.get("frames", []) or []:
        if frame.get("source"):
            frame["source"] = persistent(frame["source"])
    for role in CALIBRATION_INPUT_ROLES:
        if isinstance(manifest.get(role), list):
            manifest[role] = [persistent(path) for path in manifest[role]]
    if manifest.get("alignment_reference"):
        manifest["alignment_reference"] = persistent(manifest["alignment_reference"])
    manifest["raw_archives"] = sorted({member.split("::", 1)[0] for member in mapping})
    return _write_calibration_manifest(output_dir, manifest)


def _run_calibration_pipeline(
    config: CalibrationConfig,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    config.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    masters_dir = config.output_dir / "masters"
    calibrated_dir = config.output_dir / "calibrated"
    aligned_dir = config.output_dir / "aligned"
    for directory in (masters_dir, calibrated_dir, aligned_dir):
        directory.mkdir(exist_ok=True)
    if config.verbose:
        log_path = config.output_dir / "logs" / f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log = _tee_log(log, log_path)
        log(f"Verbose logging ON: per-frame detail is shown here and saved to {log_path}")
    detail = verbose_logger(log, config.verbose)
    biases = list(getattr(config, "biases", []) or [])
    options = _calibration_options(config)
    interpolation = alignment_interpolation(config.workflow_mode)
    detail(f"inputs: {len(config.lights)} light(s), {len(config.darks)} dark(s), {len(config.flats)} flat(s), "
           f"{len(config.dark_flats)} dark flat(s), {len(biases)} bias(es); preset={config.workflow_mode}, "
           f"align={config.align_frames} ({interpolation}), solve_wcs={config.solve_wcs}, "
           f"solver={config.solve_field_executable!r}, cosmetic={options['cosmetic_correction']}, "
           f"dark_scaling={options['dark_scaling']}")
    started = time.monotonic()
    _warn_cloud_output(config, log)

    dark_scaling = bool(options["dark_scaling"] and config.darks)
    if options["dark_scaling"] and not biases:
        log("WARNING: dark scaling needs bias frames to remove the pedestal before scaling; darks are used unscaled.")
        dark_scaling = False
    offset_shift = bool(options["dark_offset_shift"] and config.darks)
    dark_optimization = bool(options["dark_optimization"] and config.darks)
    if dark_optimization and dark_scaling:
        raise ValueError("Use either dark scaling (from exposure/temperature headers) or dark optimization "
                         "(fitted on hot pixels), not both.")
    if offset_shift and dark_scaling:
        raise ValueError("Use either dark scaling or the dark offset shift, not both: scaling needs biases at the "
                         "darks' offset, the shift moves darks to the lights' offset.")
    validate_calibration_metadata(config.darks, config.flats, config.lights, log, config.dark_flats,
                                  allow_dark_scaling=dark_scaling, allow_offset_shift=offset_shift,
                                  per_mode_masters=True)
    _check_calibration_inputs(config, masters_dir)
    log(f"Calibration corrections: dark={'ON' if config.darks else 'SKIPPED'}"
        f"{' (scaled per light)' if dark_scaling else ''}, flat={'ON' if config.flats else 'SKIPPED'}, "
        f"bias={'ON' if biases else 'NONE'}, cosmetic={'ON' if options['cosmetic_correction'] else 'OFF'}")
    master_dark_path = masters_dir / "master_dark.fits"
    master_flat_path = masters_dir / "master_flat.fits"
    master_bias_path = masters_dir / "master_bias.fits"
    mask_path = bad_pixel_mask_path(config.output_dir)
    lights = sorted(config.lights, key=frame_sort_key)
    # Light headers with their HCG/LCG/HDR label (mode folder, else a header card).
    light_headers = {path: frame_header(path) for path in lights}
    # Each light's own camera-mode tag (None when all lights share one mode),
    # used to compare frame quality and brightness within a mode.
    light_mode_groups = group_by_mode([(path, light_headers[path]) for path in lights])
    light_tags = mode_tags([mode for mode, _ in light_mode_groups])
    light_mode_tags = {path: light_tags[mode] or None for mode, members in light_mode_groups for path in members}
    light_shape = read_fits(config.lights[0])[0].shape
    mode_ignore = ("OFFSET",) if offset_shift else ()
    # One master dark per camera mode and light exposure (e.g. HCG and LCG
    # lights, short star-core frames beside long ones); master_dark.fits is
    # the longest exposure of the mode most lights use.
    dark_plans = (_used_dark_groups(list(config.darks), lights, dark_scaling, log, light_headers, mode_ignore)
                  if config.darks else [])
    for index, plan in enumerate(dark_plans):
        plan.path = _group_dark_path(masters_dir, plan.exposure, index == 0, tag=plan.tag)
    several_modes = len({plan.mode for plan in dark_plans}) > 1
    bias_plans = _bias_plans(biases, masters_dir, dark_plans[0].mode if dark_plans else None) if biases else []
    for plan in bias_plans:
        which = f" for camera mode {plan.tag} ({plan.path.name})" if len(bias_plans) > 1 else ""
        if plan.path.exists():
            log(f"Stage 01/05: reusing checkpointed master bias{which}")
            _require_reusable_master(plan.path, plan.members)
            plan.master = read_fits(plan.path)[0]
        else:
            log(f"Stage 01/05: building master bias{which} from {len(plan.members)} frame(s)")
            bias_cards: dict[str, object] = {"CAMMODE": plan.tag} if plan.tag else {}
            plan.master = create_master_bias(plan.members, log, detail, provenance=bias_cards)
            write_fits(plan.path, plan.master, header=bias_cards)
        plan.header = fits.getheader(plan.path)
        if plan.master.shape != light_shape:
            raise ValueError("Bias frames do not match the light image size")
    master_bias = bias_plans[0].master if bias_plans else None
    bias_header = bias_plans[0].header if bias_plans else None
    primary_darks = dark_plans[0].members if dark_plans else []
    if master_dark_path.exists() and master_flat_path.exists():
        log("Stage 01/05: reusing checkpointed master calibration frames")
        if primary_darks:
            _require_reusable_master(master_dark_path, primary_darks)
        master_dark, _ = read_fits(master_dark_path)
    else:
        log("Stage 01/05: building master calibration frames")
        dark_cards: dict[str, object] = {"CAMMODE": dark_plans[0].tag} if dark_plans and dark_plans[0].tag else {}
        master_dark = create_master_dark(primary_darks, log, light_shape, detail=detail, provenance=dark_cards)
        write_fits(master_dark_path, master_dark, header=dark_cards)
    entries: list[tuple[np.ndarray, fits.Header, Path]] = [(master_dark, fits.getheader(master_dark_path),
                                                            master_dark_path)]
    for plan in dark_plans[1:]:
        label = _exposure_label(plan.exposure) + (f" {plan.tag}" if plan.tag else "")
        if plan.path.exists():
            log(f"Stage 01/05: reusing checkpointed {label} master dark")
            _require_reusable_master(plan.path, plan.members)
            other_master = read_fits(plan.path)[0]
        else:
            log(f"Stage 01/05: building {label} master dark from {len(plan.members)} frame(s)")
            cards: dict[str, object] = {"CAMMODE": plan.tag} if plan.tag else {}
            other_master = create_master_dark(plan.members, log, light_shape, detail=detail, provenance=cards)
            write_fits(plan.path, other_master, header=cards)
        entries.append((other_master, fits.getheader(plan.path), plan.path))
    plan_modes = list(dict.fromkeys(plan.mode for plan in dark_plans))
    # Leaked light shows as a dark-current rate far above the other exposures'
    # at the same settings, so the exposures are compared within one mode.
    for mode in plan_modes:
        indices = [index for index, plan in enumerate(dark_plans) if plan.mode == mode]
        bias = _bias_for(mode, bias_plans)
        if bias is not None and len(indices) > 1:
            for index, entry in zip(indices, _remove_leaked_dark_light([entries[index] for index in indices],
                                                                       bias.master, log)):
                entries[index] = entry
    master_dark, dark_header = entries[0][0], entries[0][1]
    master_dark_paths = {(f"{plan.tag}/" if several_modes else "")
                         + (f"{plan.exposure:g}" if plan.exposure is not None else "unknown"): str(plan.path.resolve())
                         for plan in dark_plans}
    # Flats may reuse the light dark only when their exposure and settings
    # match the darks themselves, so they always get the unmodified master;
    # offset shifting and dark optimization apply to lights only.
    flat_master_dark = master_dark
    # Each mode's longest master dark is a candidate for flats of that mode.
    first_of_mode: dict[CameraMode, int] = {}
    for index, plan in enumerate(dark_plans):
        first_of_mode.setdefault(plan.mode, index)
    flat_light_darks = [(entries[index][0], dark_plans[index].members) for index in first_of_mode.values()]
    if offset_shift:
        light_modes = ({path: dark_plans[0].mode for path in lights} if not several_modes else
                       _light_dark_modes(lights, light_headers, plan_modes, mode_ignore))
        for mode in plan_modes:
            mode_lights = [path for path in lights if light_modes[path] == mode]
            if not mode_lights:
                continue
            where = f" (camera mode {dark_plans[first_of_mode[mode]].tag})" if several_modes else ""
            light_header = light_headers[mode_lights[0]]
            light_offsets = {_offset(light_headers[path]) for path in mode_lights}
            indices = [index for index, plan in enumerate(dark_plans) if plan.mode == mode]
            dark_offset = _offset(frame_header(dark_plans[indices[0]].members[0]))
            light_offset = _offset(light_header)
            if len(light_offsets) > 1:
                raise ValueError(f"Lights{where} mix offsets {sorted(o for o in light_offsets if o is not None)}; "
                                 "calibrate each offset group separately.")
            if dark_offset is not None and light_offset is not None and not np.isclose(dark_offset, light_offset):
                light_bias = _bias_for(camera_mode(light_header), bias_plans)
                pedestal, reference = _light_offset_pedestal(
                    config, light_header, light_bias.master if light_bias else None,
                    light_bias.header if light_bias else None, log)
                for index in indices:
                    master, header, path = entries[index]
                    master, shift_cards = offset_shifted_dark(master, dark_offset, light_offset, pedestal, reference, log)
                    header = header.copy()
                    for key, value in shift_cards.items():
                        header[key] = value
                    # Kept beside the unshifted master for provenance; lights use this one.
                    shifted_path = path.with_name(f"{path.stem}_offset_shifted.fits")
                    write_fits(shifted_path, master, header)
                    entries[index] = (master, header, shifted_path)
            else:
                log(f"Dark offset shift{where}: darks and lights already share an offset; no shift applied")
        master_dark, dark_header = entries[0][0], entries[0][1]
    if dark_scaling:
        for mode in plan_modes:
            if _bias_for(mode, bias_plans) is None:
                raise ValueError("Dark scaling needs bias frames taken with the darks' gain, offset and binning; "
                                 "the selected biases differ. Select matching biases or turn dark scaling off."
                                 + (f" No master bias matches the darks of camera mode {mode.label()}; biases are "
                                    "never used across camera modes." if several_modes else ""))
    dark_groups = []
    for plan, (master, header, path) in zip(dark_plans or [None], entries):
        bias = _bias_for(plan.mode, bias_plans) if plan is not None else None
        dark_groups.append(_DarkGroup(_exposure(header), master, header,
                                      mode=plan.mode if plan is not None else None,
                                      path=path if plan is not None else None,
                                      tag=plan.tag if plan is not None else "",
                                      bias=bias.master if bias is not None else None,
                                      bias_path=bias.path if bias is not None else None))
    darks = _DarkSelector(dark_groups, dark_scaling, optimize=dark_optimization, ignore=mode_ignore)
    _log_camera_modes(dark_plans, bias_plans, dark_groups, lights, light_headers, darks, log)
    # Raw lights carry thousands of fixed hot-pixel clusters that crowd real
    # stars out of the registration source list; choose on dark-subtracted data.
    reference_index = (select_reference_index(_dark_subtracted(path, darks) for path in lights[:5])
                       if config.align_frames else 0)
    reference_light = lights[reference_index]
    detail(f"reference candidates: {', '.join(path.name for path in lights[:5])}; chose #{reference_index + 1}")
    expected_aligned = [aligned_dir / path.name for path in lights]
    if (
        master_flat_path.exists()
        and expected_aligned
        and all(_alignment_checkpoint_current(path, config.align_frames, reference_light.name, interpolation)
                for path in expected_aligned)
        and all(_calibrated_current(calibrated_dir / path.name, darks, light_headers[path]) for path in lights)
    ):
        log("Resume checkpoint: all aligned lights already exist; skipping calibration and alignment")
        manifest = resume_calibration_products(config.output_dir, log, progress)
        manifest.update(_serialize_calibration_config(config))
        manifest["camera_modes"] = _camera_mode_records(dark_groups, dark_plans, bias_plans, lights, light_headers, darks)
        return _write_calibration_manifest(config.output_dir, manifest)

    flat_invalid: list[np.ndarray] = []
    master_flats, master_flat_paths = _build_master_flats(
        config,
        flat_master_dark,
        masters_dir,
        log,
        detail,
        master_bias=master_bias,
        bias_header=bias_header,
        invalid_pixels=flat_invalid,
        dark_paths=primary_darks,
        light_darks=flat_light_darks,
        biases=[(plan.master, plan.header) for plan in bias_plans],
    )
    bad_pixel_mask = None
    if mask_path.exists() and fits.getheader(mask_path).get("BPMVER") == BAD_PIXEL_MASK_VERSION:
        # memmap=False: an open memory map would lock the file on Windows.
        bad_pixel_mask = np.asarray(fits.getdata(mask_path, memmap=False), dtype=np.uint8)
        detail(f"bad-pixel mask: reusing {mask_path.name} ({int(np.count_nonzero(bad_pixel_mask))} pixel(s))")
    elif config.darks or config.flats:
        mask_cards: dict[str, object] = {}
        bad_pixel_mask = build_bad_pixel_mask(
            flat_master_dark if config.darks else None,
            list(master_flats.values()) if config.flats else [],
            flat_invalid=flat_invalid,
            dark_noise=dark_header.get("DARKNOIS"),
            provenance=mask_cards,
            detail=detail,
        )
        write_bad_pixel_mask(mask_path, bad_pixel_mask, mask_cards)
        log(f"Stage 01/05: bad-pixel mask written: {int(np.count_nonzero(bad_pixel_mask))} pixel(s) "
            f"({mask_cards.get('BPMHOT', 0)} hot, {mask_cards.get('BPMLOW', 0)} low, "
            f"{mask_cards.get('BPMHIGH', 0)} high response)")
    cosmetic_mask = bad_pixel_mask if options["cosmetic_correction"] else None
    if options["cosmetic_correction"] and bad_pixel_mask is None:
        log("Cosmetic correction skipped: no master dark or flat to build a bad-pixel mask from")
    flat_nights = _master_flat_nights(master_flat_paths)
    flat_warnings: set[tuple[str, str]] = set()
    for key, nights in sorted(flat_nights.items()):
        detail(f"master flat {key}: {master_flat_paths[key].name}, observing night(s) {', '.join(nights) or 'unknown'}")
    provenance = {
        "master_dark": _master_provenance(master_dark_path, ("NEONSKIP", "MASTVER", "MASTCMB", "MASTSIG", "NCOMBINE",
                                                             "EXPTIME", "CCD-TEMP", "DARKNOIS")),
        "master_darks_by_exposure": master_dark_paths if len(master_dark_paths) > 1 else None,
        "master_bias": _master_provenance(master_bias_path, ("MASTVER", "MASTCMB", "NCOMBINE", "GAIN", "OFFSET"))
        if biases else None,
        "master_biases_by_mode": {plan.tag: str(plan.path.resolve()) for plan in bias_plans}
        if len(bias_plans) > 1 else None,
        "master_flats": {key: _master_provenance(path, ("FLATVER", "MASTVER", "FLATDSRC", "FLATDCOR", "FLATBIAS",
                                                         "DFCOUNT", "NCOMBINE", "FLATNITE", "FLATNBAD", "FLATMAP",
                                                         "FLATFREC"))
                         for key, path in master_flat_paths.items()},
        "bad_pixel_mask": _master_provenance(mask_path, ("BPMVER", "BPMNBAD", "BPMHOT", "BPMLOW", "BPMHIGH", "BPMHADU")),
        "cosmetic_correction": bool(cosmetic_mask is not None),
        "dark_scaling": {"enabled": dark_scaling, "temperature_doubling_c": DARK_DOUBLING_C if dark_scaling else None},
        "alignment_interpolation": interpolation if config.align_frames else None,
    }
    for name, value in provenance.items():
        detail(f"provenance {name}: {value}")
    log(
        "Calibration engine ready: "
        + ("optional C++ accelerator" if native_core.accelerated else "Python/numpy core")
    )
    detail(f"master frames ready after {time.monotonic() - started:.1f} s")

    reference_header: fits.Header | None = None
    aligned_paths: list[Path] = []
    products: list[dict[str, object]] = []
    # Pointing jumps are judged per night and orientation: re-centring the
    # target between nights is normal and not a registration failure.
    shifts_by_orientation: dict[tuple[bool, str | None], list[tuple[float, float]]] = {}
    accepted_metrics_by_filter: dict[tuple[str, str | None], list[dict[str, object]]] = {}
    written_aligned_paths: list[Path] = []
    wcs_candidates: list[tuple[dict[str, object], Path, fits.Header]] = []
    attempted_wcs_paths: set[Path] = set()
    existing_manifest = _load_calibration_manifest(config.output_dir) or {}
    existing_by_path = {
        path_key(item["aligned"]): dict(item)
        for item in existing_manifest.get("frames", [])
        if item.get("aligned")
    }
    total = len(lights)
    reference_calibrated = calibrated_dir / reference_light.name
    if _calibrated_current(reference_calibrated, darks, light_headers[reference_light]):
        reference, reference_header = read_fits(reference_calibrated)
    else:
        source_header = light_headers[reference_light]
        reference_flat = _select_master_flat(infer_filter_name(reference_light, source_header), master_flats, log,
                                             observing_night(source_header), flat_nights, flat_warnings)
        reference_dark, reference_scale, reference_reason = darks.for_light(source_header, reference_light, reference_flat)
        if reference_reason:
            detail(f"{reference_light.name}: {reference_reason}")
        reference, reference_header = calibrate_light(reference_light, reference_dark, reference_flat,
            detail=detail, bad_pixel_mask=cosmetic_mask)
        if reference_scale is not None:
            reference_header["DARKSCAL"] = (reference_scale, "master dark thermal-signal scale")
            reference_header["DARKOPT"] = (bool(darks.optimize), "scale fitted on hot pixels (dark optimization)")
        _stamp_dark_source(reference_header, darks, source_header)
        write_fits(reference_calibrated, reference, reference_header)
    reference_aligned = aligned_dir / reference_light.name
    if _alignment_checkpoint_current(reference_aligned, config.align_frames, reference_light.name, interpolation):
        reference_header = fits.getheader(reference_aligned)
    registration_reference = prepare_translation_reference(reference)
    log(f"Alignment reference selected from the initial star fields: {reference_light.name}")
    workers = _calibration_workers(config, reference.shape, log)

    jobs: list[_LightJob] = []
    for index, light_path in enumerate(lights):
        source_header = light_headers[light_path]
        night = observing_night(source_header)
        light_filter = infer_filter_name(light_path, source_header)
        calibrated_path = calibrated_dir / light_path.name
        aligned_path = aligned_dir / light_path.name
        current = _calibrated_current(calibrated_path, darks, source_header)
        reuse = current and _alignment_checkpoint_current(
            aligned_path, config.align_frames, reference_light.name, interpolation)
        master_flat = None if current else _select_master_flat(
            light_filter, master_flats, log, night, flat_nights, flat_warnings)
        jobs.append(_LightJob(index, light_path, calibrated_path, aligned_path, source_header, night,
                              light_filter, master_flat, reuse, recalibrate=calibrated_path.exists() and not current,
                              dark_group=darks.group_for(source_header)))
    context = _CalibrationContext(config, total, reference_light, registration_reference, interpolation,
                                  darks, cosmetic_mask, reference_header)

    with closing(_light_results(jobs, context, workers)) as results:
        for job, result in results:
            light_path, calibrated_path, aligned_path, night = job.light_path, job.calibrated_path, job.aligned_path, job.night
            frame_number = job.index + 1
            # Sky level and star counts differ strongly between filters, so the
            # running quality baseline compares a frame only with its own filter.
            # ... and, with HCG and LCG lights in one run, only with its own camera mode.
            accepted_metrics = accepted_metrics_by_filter.setdefault((job.filter_name, light_mode_tags[light_path]), [])
            if result is None:
                log(f"Resume checkpoint: reusing aligned light {frame_number:03d}/{total:03d}: {light_path.name}")
                product = _frame_product(
                    config.output_dir,
                    light_path,
                    calibrated_path,
                    aligned_path,
                    accepted_metrics,
                    previous=existing_by_path.get(path_key(aligned_path)),
                )
                product["observing_night"] = night
                product.update(_light_masters(job.dark_group, darks, light_mode_tags[light_path]))
                written_aligned_paths.append(aligned_path)
                products.append(product)
                if product.get("included", True):
                    aligned_paths.append(aligned_path)
                    accepted_metrics.append(dict(product["quality_metrics"]))
                    previous_x = product.get("shift_x")
                    previous_y = product.get("shift_y")
                    if previous_x is not None and previous_y is not None:
                        shifts_by_orientation.setdefault((bool(product.get("meridian_flipped")), night), []).append(
                            (float(previous_x), float(previous_y)))
                progress(frame_number / total * 0.9)
                continue

            for is_detail, text in result.messages:
                (detail if is_detail else log)(text)
            reference_header = context.reference_header
            aligned_header = result.aligned_header
            if not result.wcs_at_write and header_has_wcs(reference_header or fits.Header()):
                # A worker wrote this frame before the aligned WCS was locked.
                update_fits_celestial_wcs(aligned_path, reference_header)
                aligned_header = propagate_celestial_wcs(aligned_header, reference_header)
            registration = result.registration
            shift_x, shift_y = registration.shift_x, registration.shift_y
            accepted_shifts = shifts_by_orientation.setdefault((registration.meridian_flipped, night), [])
            alignment_flags = _alignment_quality_flags(shift_x, shift_y, accepted_shifts)
            if not registration.reliable:
                alignment_flags.append("alignment_uncertain")
            written_aligned_paths.append(aligned_path)
            existing = existing_by_path.get(path_key(aligned_path), {})
            # Recomputed geometry invalidates prior automatic quality metrics.
            previous = {key: value for key, value in existing.items() if key in {"review_decision", "included"}} \
                if existing.get("review_decision") else {}
            product = _frame_product(
                config.output_dir,
                light_path,
                calibrated_path,
                aligned_path,
                accepted_metrics,
                aligned_data=result.aligned,
                shift_x=shift_x,
                shift_y=shift_y,
                alignment_flags=alignment_flags,
                previous={**previous, "quality_metrics": result.metrics},
                filter_name=infer_filter_name(light_path, result.header),
            )
            product["observing_night"] = night
            product.update(_light_masters(job.dark_group, darks, light_mode_tags[light_path]))
            product["alignment_interpolation"] = interpolation if config.align_frames else None
            if result.dark_scale is not None:
                product["dark_scale"] = result.dark_scale
            if result.cosmetic_pixels is not None:
                product["cosmetic_pixels"] = result.cosmetic_pixels
            detail(f"{light_path.name}: quality {_quality_summary(product)}; frame took {result.elapsed:.1f} s")
            if config.solve_wcs and not header_has_wcs(reference_header or fits.Header()):
                if _is_trusted_wcs_candidate(product):
                    wcs_candidates.append((product, aligned_path, aligned_header))
                if (
                    frame_number >= min(total, WCS_REFERENCE_WINDOW)
                    and wcs_candidates
                    and len(attempted_wcs_paths) < WCS_SOLVE_ATTEMPTS
                ):
                    context.reference_header = _lock_aligned_reference_wcs(
                        wcs_candidates,
                        attempted_wcs_paths,
                        reference_header or result.header,
                        written_aligned_paths,
                        config,
                        log,
                        detail,
                    )
                elif frame_number == min(total, WCS_REFERENCE_WINDOW) and not wcs_candidates:
                    log(
                        "Stage 03/05: no trusted WCS candidate in the initial "
                        f"{min(total, WCS_REFERENCE_WINDOW)} aligned frame(s); "
                        "waiting for a clean frame"
                    )
            elif config.solve_wcs:
                log(f"Stage 03/05: propagated trusted aligned WCS: {light_path.name}")
            included = bool(product.get("included", True))
            if included:
                aligned_paths.append(aligned_path)
                accepted_shifts.append((shift_x, shift_y))
                accepted_metrics.append(dict(product["quality_metrics"]))
            elif product.get("quality_flags"):
                log(
                    "Stage 04/05: quality exclusion "
                    f"{light_path.name}: {', '.join(product['quality_flags'])}"
                )
            products.append(product)
            progress(frame_number / total * 0.9)
    reference_header = context.reference_header

    products = _apply_sequence_frame_quality_flags(config.output_dir, products)
    aligned_paths = [
        Path(item["aligned"]) for item in products if item.get("included", True)
    ]
    if config.align_frames:
        _log_alignment_summary(products, log)
    if config.solve_wcs and not header_has_wcs(reference_header or fits.Header()):
        log("WARNING: no celestial WCS was solved for this run; previews and catalog tools will use pixel "
            "coordinates. Enable verbose logging to see the plate-solver commands and output.")
    detail(f"calibration and alignment finished in {time.monotonic() - started:.1f} s")
    manifest = {
        "master_dark": str(master_dark_path.resolve()),
        "master_darks": master_dark_paths,
        "master_flat": str(master_flat_path.resolve()),
        "master_bias": str(master_bias_path.resolve()) if biases else None,
        "camera_modes": _camera_mode_records(dark_groups, dark_plans, bias_plans, lights, light_headers, darks),
        "bad_pixel_mask": str(mask_path.resolve()) if mask_path.exists() else None,
        "master_flats": {
            filter_name: str(path.resolve())
            for filter_name, path in master_flat_paths.items()
        },
        "calibration_provenance": provenance,
        "calibration_workers": workers,
        "calibrated_dir": str(calibrated_dir.resolve()),
        "aligned_dir": str(aligned_dir.resolve()),
        "frames": products,
        "stacked_frame_count": len(aligned_paths),
        "excluded_frame_count": sum(not item.get("included", True) for item in products),
        "review_pending_count": sum(
            bool(item.get("quality_flags")) and not item.get("review_decision")
            for item in products
        ),
        "align_frames": bool(config.align_frames),
        "alignment_reference": str(reference_light.resolve()),
        "alignment_interpolation": interpolation if config.align_frames else None,
        "solve_wcs": bool(config.solve_wcs),
        "solve_field_executable": str(config.solve_field_executable),
        "darks": [str(path.resolve()) for path in config.darks],
        "flats": [str(path.resolve()) for path in config.flats],
        "dark_flats": [str(path.resolve()) for path in config.dark_flats],
        "lights": [str(path.resolve()) for path in config.lights],
        "preview_frame_width": int(reference.shape[1]) if reference is not None else None,
        "preview_frame_height": int(reference.shape[0]) if reference is not None else None,
        **_serialize_calibration_config(config),
    }
    _write_calibration_manifest(config.output_dir, manifest)
    log(
        "Calibration complete: aligned frames and quality review manifest written. "
        "Use the review controls to keep/exclude frames and then finalize the stack."
    )
    return manifest
