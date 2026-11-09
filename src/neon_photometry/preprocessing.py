from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
import ctypes
from dataclasses import dataclass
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
    _FitsImageLayout,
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
    scale_master_dark,
    sigma_clipped_mean,
    validate_calibration_metadata,
    verbose_logger,
    write_bad_pixel_mask,
)
from .fitsio import frame_sort_key, header_has_wcs, read_fits, write_fits
from .imaging import (
    BACKGROUND_MODELS,
    STACK_NORMALIZATION_VERSION,
    COLOR_FALLBACKS,
    complete_rgb_channels,
    compute_stack_normalization,
    flatten_background,
    infer_filter_name,
    write_lrgb_preview,
)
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
) -> tuple[dict[str, np.ndarray], dict[str, Path]]:
    """Build one master flat per filter and, when flats span nights, per night.

    Keys are the filter name (or DEFAULT), with "@<night>" appended only when
    one filter has flats from more than one observing night. A master bias
    corrects flats that have no matching dark flat or dark.
    """
    if not config.flats:
        path = masters_dir / "master_flat.fits"
        flat = create_master_flat([], master_dark, log)
        write_fits(path, flat, header={"NEONSKIP": True})
        return {"DEFAULT": flat}, {"DEFAULT": path}
    grouped_flats: dict[str, dict[str | None, list[Path]]] = {}
    for path in config.flats:
        try:
            header = fits.getheader(path)
        except OSError:
            header = None
        grouped_flats.setdefault(infer_filter_name(path, header), {}).setdefault(
            observing_night(header), []).append(path)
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
                master_flat = create_master_flat(paths, master_dark, log, dark_paths=config.darks, provenance=flat_header,
                                                 dark_flat_paths=config.dark_flats, masters_dir=masters_dir, detail=detail,
                                                 master_bias=master_bias, bias_header=bias_header,
                                                 invalid_pixels=invalid_pixels)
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
            _frame_quality_flags_against_baseline(metrics, [
                dict(item["quality_metrics"]) for item in products
                if isinstance(item.get("quality_metrics"), dict)
                and item.get("filter_name") == product.get("filter_name")
                and item.get("exposure") == product.get("exposure")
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
    background = str(options.get("background") or ("plane" if preset in COLOR_PRESETS else "offset")).lower()
    if background not in BACKGROUND_MODELS:
        raise ValueError(f"Unsupported stack background model: {background}")
    color_fallback = str(options.get("color_fallback") or "synthetic").lower()
    if color_fallback not in COLOR_FALLBACKS:
        raise ValueError(f"Unsupported color fallback: {color_fallback}")
    return {
        "normalize": bool(options.get("normalize", True)),
        "background": background,
        "fwhm_weighting": bool(options.get("fwhm_weighting", False)),
        "color_fallback": color_fallback,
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
    a, b, c = (float(value) for value in entry.get("background_plane") or (entry.get("background_offset", 0.0), 0.0, 0.0))
    u = (np.arange(width, dtype=np.float32) - (width - 1) / 2) / width
    v = (np.arange(y0, y1, dtype=np.float32) - (height - 1) / 2) / height
    return float(entry.get("scale", 1.0)), (a + b * u[None, :] + c * v[:, None]).astype(np.float32)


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
    with ExitStack() as stack:
        streams = [stack.enter_context(layout.path.open("rb")) for layout in layouts]
        for block_index, y0 in enumerate(range(0, height, chunk_rows), start=1):
            y1 = min(height, y0 + chunk_rows)
            cube = np.empty((len(aligned_paths), y1 - y0, width), dtype=np.float32)
            for frame_index, (stream, layout) in enumerate(zip(streams, layouts)):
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
    grouped_paths: dict[str, list[Path]] = {}
    for product in products:
        if product.get("included", True):
            filter_name = str(product.get("filter_name") or "UNKNOWN")
            grouped_paths.setdefault(filter_name, []).append(Path(product["aligned"]))
    if not grouped_paths:
        raise ValueError("At least one reviewed DSO light must remain included")
    _clear_stack_normalization(products)

    channel_stacks: dict[str, np.ndarray] = {}
    channel_paths: dict[str, str] = {}
    channel_previews: dict[str, str] = {}
    groups = sorted(grouped_paths.items())
    for group_index, (filter_name, paths) in enumerate(groups):
        log(
            f"DSO color combine: stacking {len(paths)} {filter_name} light(s) "
            f"with {stack_method} combine"
        )
        normalization = _stack_normalization(products, paths, options, log, detail)
        _record_stack_normalization(products, paths, normalization)
        stack, _ = _blockwise_stack_and_rms(
            paths,
            log,
            progress=lambda value, index=group_index: progress(
                0.9 + 0.08 * (index + value) / len(groups)
            ),
            stack_method=stack_method,
            normalization=normalization,
        )
        stack_path = imaging_dir / f"{filter_name.lower()}_stack.fits"
        preview_path = imaging_dir / f"{filter_name.lower()}_stack_preview.png"
        write_fits(stack_path, stack, _stack_header(reference_header, stack_method, paths, normalization, options))
        write_stack_preview(stack, preview_path)
        channel_stacks[filter_name] = stack
        channel_paths[filter_name] = str(stack_path.resolve())
        channel_previews[filter_name] = str(preview_path.resolve())

    true_color = all(c in channel_stacks for c in ("R", "G", "B"))
    display_stacks, color_note = complete_rgb_channels(channel_stacks, str(options.get("color_fallback", "synthetic")))
    lrgb_preview_path, lrgb_cube = write_lrgb_preview(
        display_stacks,
        imaging_dir / "lrgb_preview.png",
    )
    synthetic_cube = imaging_dir / "rgb_linear_synthetic.fits"
    if true_color:
        # Only real R, G and B stacks make the linear science-grade cube.
        fits.PrimaryHDU(np.stack([channel_stacks[c] for c in ("R", "G", "B")]).astype(np.float32), header=reference_header).writeto(imaging_dir / "rgb_linear.fits", overwrite=True)
        synthetic_cube.unlink(missing_ok=True)
    else:
        (imaging_dir / "rgb_linear.fits").unlink(missing_ok=True)
        if all(c in display_stacks for c in ("R", "G", "B")):
            # Linear, sky-flattened channels for the interactive stretch viewer,
            # under a name that cannot be mistaken for true color.
            synthetic_header = reference_header.copy()
            synthetic_header["COLORMOD"] = ("SYNTHETIC_R" if "SYNTHETIC" in (color_note or "") else "BICOLOR",
                                            "progress preview, not true color")
            cube = np.stack([flatten_background(display_stacks[c]) for c in ("R", "G", "B")]).astype(np.float32)
            # Keep only the footprint every filter covers (nights differ in
            # pointing and camera angle), so edges are blank, not false colour.
            cube[:, ~np.all([np.isfinite(stack) for stack in channel_stacks.values()], axis=0)] = np.nan
            fits.PrimaryHDU(cube, header=synthetic_header).writeto(synthetic_cube, overwrite=True)
    lrgb_stack_path = None
    if lrgb_cube is not None:
        lrgb_stack_path = imaging_dir / "lrgb_stack.fits"
        cube_header = reference_header.copy()
        cube_header["COLORMOD"] = ("TRUE" if true_color else "SYNTHETIC_R" if "SYNTHETIC" in (color_note or "") else "BICOLOR",
                                   "how the red channel was obtained")
        fits.PrimaryHDU(np.asarray(lrgb_cube, dtype=np.float32), header=cube_header).writeto(
            lrgb_stack_path,
            overwrite=True,
        )
        if true_color:
            log("DSO color combine: LRGB preview and RGB FITS cube written")
        else:
            log(f"DSO color combine: no R stack, so the color preview uses a {color_note}. "
                "Capture R frames for true color; rgb_linear.fits is only written from real R, G and B stacks.")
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
        "color_mode": "true" if true_color else ("synthetic_r" if "SYNTHETIC" in (color_note or "") else
                                                 "bicolor" if color_note else None),
        "color_note": color_note,
        "lrgb_stack": str(lrgb_stack_path.resolve()) if lrgb_stack_path else None,
        "preview_stack": channel_paths[preferred_filter],
        "preview_image": channel_previews[preferred_filter],
        "filter_frame_counts": {
            filter_name: len(paths) for filter_name, paths in groups
        },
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
) -> fits.Header:
    header = reference_header.copy()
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
    "normalize" (default True), "background" ("offset" or "plane") and
    "fwhm_weighting".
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
    return {
        "cosmetic_correction": bool(config.workflow_mode in COLOR_PRESETS) if cosmetic is None else bool(cosmetic),
        "dark_scaling": bool(getattr(config, "dark_scaling", False)),
        "dark_offset_shift": bool(getattr(config, "dark_offset_shift", False)),
        "dark_optimization": bool(getattr(config, "dark_optimization", False)),
    }


def _light_offset_pedestal(config: CalibrationConfig, light_header: fits.Header, master_bias, bias_header,
                           log: Log) -> tuple[float, str]:
    """Pedestal at the lights' offset, from a matching master bias or dark flats."""
    if master_bias is not None and bias_header is not None and bias_matches(light_header, bias_header):
        return float(np.nanmedian(master_bias[::4, ::4])), "master bias"
    matching = []
    for path in config.dark_flats:
        header = fits.getheader(path)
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
            raise ValueError("Calibration options changed (cosmetic correction or dark scaling). Choose a new output "
                             "directory; the calibrated checkpoints were made with different options.")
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
            if fits.getheader(master).get("FLATVER") != FLAT_CALIBRATION_VERSION:
                raise ValueError("Flat calibration has changed. Choose a new output directory to rebuild the masters and calibrated images with exposure-aware flat correction.")
    stale = []
    for master in (masters_dir / "master_dark.fits", masters_dir / "master_bias.fits",
                   *sorted(masters_dir.glob("master_dark_flat_*.fits"))):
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


class _DarkSelector:
    """The master dark for each light, optionally scaled from a bias-subtracted dark."""

    def __init__(self, master_dark: np.ndarray, dark_header: fits.Header, master_bias: np.ndarray | None,
                 enabled: bool, optimize: bool = False) -> None:
        self.master_dark, self.dark_header, self.master_bias = master_dark, dark_header, master_bias
        self.enabled = enabled and master_bias is not None
        self._lock = threading.Lock()
        self._cache: dict[float, np.ndarray] = {}
        self.optimize = optimize
        if optimize:
            # Hot pixels carry the dark-current signal the fit uses. The
            # median level stands in for the dark's pedestal: only the excess
            # above it is scaled.
            self.level = float(np.median(master_dark[::4, ::4]))
            excess = master_dark - self.level
            rows, columns = np.nonzero(excess > DARK_OPTIMIZE_MIN_EXCESS)
            strongest = np.argsort(excess[rows, columns])[::-1][:DARK_OPTIMIZE_PIXELS]
            self.hot = (rows[strongest], columns[strongest])

    def for_light(self, header: fits.Header, light_path: Path | None = None,
                  flat: np.ndarray | None = None) -> tuple[np.ndarray, float | None, str]:
        if self.optimize and light_path is not None:
            light, _ = read_fits(light_path)
            fitted, used = fit_dark_scale(light, self.master_dark, flat, self.hot, self.level)
            if fitted is None:
                return self.master_dark, None, f"dark optimization skipped: only {used} usable hot pixel(s)"
            low, high = DARK_OPTIMIZE_RANGE
            factor = round(min(max(fitted, low), high), 3)
            dark = (np.float32(self.level) + (self.master_dark - np.float32(self.level)) * np.float32(factor)).astype(np.float32)
            clamp = f" (fit {fitted:.3f} clamped)" if factor != round(fitted, 3) else ""
            return dark, factor, f"dark optimized from {used} hot pixels{clamp}"
        if not self.enabled:
            return self.master_dark, None, ""
        factor, reason = dark_scale_factor(self.dark_header, header)
        # Round so lights at nearly equal settings share one scaled dark;
        # scaling by the rounded factor keeps parallel runs deterministic.
        factor = round(factor, 3)
        if abs(factor - 1.0) < 0.005:
            return self.master_dark, 1.0, ""
        with self._lock:
            if factor not in self._cache:
                if len(self._cache) >= 4:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[factor] = scale_master_dark(self.master_dark, self.master_bias, factor)
            return self._cache[factor], factor, reason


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
    if job.calibrated_path.exists():
        say(f"Stage 02/05: reusing calibrated light {frame}: {name}")
        calibrated, header = read_fits(job.calibrated_path)
    else:
        say(f"Stage 02/05: calibrating light {frame}: {name}")
        dark, dark_scale, reason = context.darks.for_light(job.source_header, job.light_path, job.master_flat)
        if reason:
            note(f"{name}: {reason}" if dark_scale is None else f"{name}: master dark thermal signal x{dark_scale:.3f} ({reason})")
        calibrated, header = calibrate_light(job.light_path, dark, job.master_flat, detail=note,
                                             bad_pixel_mask=context.bad_pixel_mask)
        if dark_scale is not None:
            header["DARKSCAL"] = (dark_scale, "master dark thermal-signal scale")
            header["DARKOPT"] = (bool(context.darks.optimize), "scale fitted on hot pixels (dark optimization)")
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
    dark = darks.for_light(header)[0]
    return data - dark if dark.shape == data.shape else data


def _master_provenance(path: Path, keys: tuple[str, ...]) -> dict[str, object] | None:
    if not path.exists():
        return None
    header = fits.getheader(path)
    return {"path": str(path.resolve()), **{key: header[key] for key in keys if key in header}}


def run_calibration_pipeline(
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
                                  allow_dark_scaling=dark_scaling, allow_offset_shift=offset_shift)
    _check_calibration_inputs(config, masters_dir)
    log(f"Calibration corrections: dark={'ON' if config.darks else 'SKIPPED'}"
        f"{' (scaled per light)' if dark_scaling else ''}, flat={'ON' if config.flats else 'SKIPPED'}, "
        f"bias={'ON' if biases else 'NONE'}, cosmetic={'ON' if options['cosmetic_correction'] else 'OFF'}")
    master_dark_path = masters_dir / "master_dark.fits"
    master_flat_path = masters_dir / "master_flat.fits"
    master_bias_path = masters_dir / "master_bias.fits"
    mask_path = bad_pixel_mask_path(config.output_dir)
    lights = sorted(config.lights, key=frame_sort_key)
    light_shape = read_fits(config.lights[0])[0].shape
    master_bias = bias_header = None
    if biases:
        if master_bias_path.exists():
            log("Stage 01/05: reusing checkpointed master bias")
            master_bias = read_fits(master_bias_path)[0]
        else:
            log(f"Stage 01/05: building master bias from {len(biases)} frame(s)")
            bias_cards: dict[str, object] = {}
            master_bias = create_master_bias(biases, log, detail, provenance=bias_cards)
            write_fits(master_bias_path, master_bias, header=bias_cards)
        bias_header = fits.getheader(master_bias_path)
        if master_bias.shape != light_shape:
            raise ValueError("Bias frames do not match the light image size")
    if master_dark_path.exists() and master_flat_path.exists():
        log("Stage 01/05: reusing checkpointed master calibration frames")
        master_dark, _ = read_fits(master_dark_path)
    else:
        log("Stage 01/05: building master calibration frames")
        dark_cards: dict[str, object] = {}
        master_dark = create_master_dark(config.darks, log, light_shape, detail=detail, provenance=dark_cards)
        write_fits(master_dark_path, master_dark, header=dark_cards)
    dark_header = fits.getheader(master_dark_path)
    # Flats may reuse the light dark only when their exposure and settings
    # match the darks themselves, so they always get the unmodified master;
    # offset shifting and dark optimization apply to lights only.
    flat_master_dark = master_dark
    if offset_shift:
        light_header = fits.getheader(lights[0])
        light_offsets = {_offset(fits.getheader(path)) for path in lights}
        dark_offset, light_offset = _offset(fits.getheader(config.darks[0])), _offset(light_header)
        if len(light_offsets) > 1:
            raise ValueError(f"Lights mix offsets {sorted(o for o in light_offsets if o is not None)}; "
                             "calibrate each offset group separately.")
        if dark_offset is not None and light_offset is not None and not np.isclose(dark_offset, light_offset):
            pedestal, reference = _light_offset_pedestal(config, light_header, master_bias, bias_header, log)
            master_dark, shift_cards = offset_shifted_dark(master_dark, dark_offset, light_offset, pedestal, reference, log)
            dark_header = dark_header.copy()
            for key, value in shift_cards.items():
                dark_header[key] = value
            # Kept beside the unshifted master for provenance; lights use this one.
            write_fits(masters_dir / "master_dark_offset_shifted.fits", master_dark, dark_header)
        else:
            log("Dark offset shift: darks and lights already share an offset; no shift applied")
    if dark_scaling and not bias_matches(dark_header, bias_header):
        raise ValueError("Dark scaling needs bias frames taken with the darks' gain, offset and binning; "
                         "the selected biases differ. Select matching biases or turn dark scaling off.")
    darks = _DarkSelector(master_dark, dark_header, master_bias, dark_scaling, optimize=dark_optimization)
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
    ):
        log("Resume checkpoint: all aligned lights already exist; skipping calibration and alignment")
        manifest = resume_calibration_products(config.output_dir, log, progress)
        manifest.update(_serialize_calibration_config(config))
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
        "master_bias": _master_provenance(master_bias_path, ("MASTVER", "MASTCMB", "NCOMBINE", "GAIN", "OFFSET"))
        if biases else None,
        "master_flats": {key: _master_provenance(path, ("FLATVER", "MASTVER", "FLATDSRC", "FLATDCOR", "FLATBIAS",
                                                         "DFCOUNT", "NCOMBINE", "FLATNITE", "FLATNBAD"))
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
    accepted_metrics_by_filter: dict[str, list[dict[str, object]]] = {}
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
    if reference_calibrated.exists():
        reference, reference_header = read_fits(reference_calibrated)
    else:
        source_header = fits.getheader(reference_light)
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
        write_fits(reference_calibrated, reference, reference_header)
    reference_aligned = aligned_dir / reference_light.name
    if _alignment_checkpoint_current(reference_aligned, config.align_frames, reference_light.name, interpolation):
        reference_header = fits.getheader(reference_aligned)
    registration_reference = prepare_translation_reference(reference)
    log(f"Alignment reference selected from the initial star fields: {reference_light.name}")
    workers = _calibration_workers(config, reference.shape, log)

    jobs: list[_LightJob] = []
    for index, light_path in enumerate(lights):
        source_header = fits.getheader(light_path)
        night = observing_night(source_header)
        light_filter = infer_filter_name(light_path, source_header)
        calibrated_path = calibrated_dir / light_path.name
        aligned_path = aligned_dir / light_path.name
        reuse = calibrated_path.exists() and _alignment_checkpoint_current(
            aligned_path, config.align_frames, reference_light.name, interpolation)
        master_flat = None if reuse or calibrated_path.exists() else _select_master_flat(
            light_filter, master_flats, log, night, flat_nights, flat_warnings)
        jobs.append(_LightJob(index, light_path, calibrated_path, aligned_path, source_header, night,
                              light_filter, master_flat, reuse))
    context = _CalibrationContext(config, total, reference_light, registration_reference, interpolation,
                                  darks, cosmetic_mask, reference_header)

    with closing(_light_results(jobs, context, workers)) as results:
        for job, result in results:
            light_path, calibrated_path, aligned_path, night = job.light_path, job.calibrated_path, job.aligned_path, job.night
            frame_number = job.index + 1
            # Sky level and star counts differ strongly between filters, so the
            # running quality baseline compares a frame only with its own filter.
            accepted_metrics = accepted_metrics_by_filter.setdefault(job.filter_name, [])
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
        "master_flat": str(master_flat_path.resolve()),
        "master_bias": str(master_bias_path.resolve()) if biases else None,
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
