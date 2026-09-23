from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import warnings

import numpy as np
from astropy.io import fits

from .archive import sync_tree_to_archive
from .alignment import (
    TranslationReference,
    apply_translation,
    estimate_translation,
    prepare_translation_reference,
)
from .calibration import calibrate_light, create_master_dark, create_master_flat
from .fitsio import frame_sort_key, header_has_wcs, read_fits, write_fits
from .imaging import infer_filter_name, write_lrgb_preview
from .models import COLOR_PRESETS, CalibrationConfig, normalize_science_preset
from .native import native_core
from .wcs_solver import ensure_wcs, propagate_celestial_wcs, update_fits_celestial_wcs
from .variability import (
    attach_wcs_coordinates,
    detect_stack_sources,
    measure_frame_quality,
    measure_source_metrics,
    vet_variable_sources,
    write_rms_preview,
    write_stack_preview,
)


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
}
STACK_METHODS = {"median", "mean", "sigma_clip"}
DEFAULT_STACK_METHOD = "median"
_SCOUT_LOCK = threading.Lock()
_ACTIVE_SCOUTS: set[Path] = set()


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
    return flags


def _merge_flags(*groups: list[str]) -> list[str]:
    return list(dict.fromkeys(flag for group in groups for flag in group))


def _manifest_path(output_dir: Path) -> Path:
    return output_dir / "calibration_manifest.json"


def _scout_status_path(output_dir: Path) -> Path:
    return output_dir / "rms_scout_status.json"


def _write_json_atomic(path: Path, value: object) -> None:
    """Publish polled JSON files without exposing a partially written document."""
    temporary_path = path.with_name(f".{path.name}.{threading.get_native_id()}.tmp")
    temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _write_scout_status(output_dir: Path, **values: object) -> dict[str, object]:
    path = _scout_status_path(output_dir)
    status = {"status": "idle", "progress": 0.0, **values}
    _write_json_atomic(path, status)
    return status


def _load_scout_status(output_dir: Path) -> dict[str, object] | None:
    path = _scout_status_path(output_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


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
    manifest_path = _manifest_path(output_dir)
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest"] = str(manifest_path.resolve())
    return manifest


def _serialize_calibration_config(config: CalibrationConfig) -> dict[str, object]:
    return {
        "darks": [str(path.resolve()) for path in config.darks],
        "flats": [str(path.resolve()) for path in config.flats],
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
) -> tuple[dict[str, np.ndarray], dict[str, Path]]:
    grouped_flats: dict[str, list[Path]] = {}
    for path in config.flats:
        grouped_flats.setdefault(_path_filter_name(path), []).append(path)
    use_filter_flats = (
        config.workflow_mode in COLOR_PRESETS
        or len({filter_name for filter_name in grouped_flats if filter_name != "UNKNOWN"}) > 1
    )
    if not use_filter_flats:
        path = masters_dir / "master_flat.fits"
        if path.exists():
            return {"DEFAULT": read_fits(path)[0]}, {"DEFAULT": path}
        master_flat = create_master_flat(config.flats, master_dark, log)
        write_fits(path, master_flat, header={})
        return {"DEFAULT": master_flat}, {"DEFAULT": path}

    master_flats: dict[str, np.ndarray] = {}
    master_flat_paths: dict[str, Path] = {}
    for filter_name, paths in sorted(grouped_flats.items()):
        flat_path = masters_dir / f"master_flat_{filter_name.lower()}.fits"
        if flat_path.exists():
            log(f"Stage 01/05: reusing {filter_name} master flat")
            master_flat = read_fits(flat_path)[0]
        else:
            log(f"Stage 01/05: building {filter_name} master flat from {len(paths)} frame(s)")
            master_flat = create_master_flat(paths, master_dark, log)
            write_fits(flat_path, master_flat, header={})
        master_flats[filter_name] = master_flat
        master_flat_paths[filter_name] = flat_path
    compatibility_path = masters_dir / "master_flat.fits"
    if master_flat_paths and not compatibility_path.exists():
        first_filter = sorted(master_flat_paths)[0]
        write_fits(compatibility_path, master_flats[first_filter], header={})
    return master_flats, master_flat_paths


def _select_master_flat(
    filter_name: str,
    master_flats: dict[str, np.ndarray],
    log: Log,
) -> np.ndarray:
    if "DEFAULT" in master_flats:
        return master_flats["DEFAULT"]
    if filter_name in master_flats:
        return master_flats[filter_name]
    if len(master_flats) == 1:
        fallback_filter = next(iter(master_flats))
        log(
            f"Filter calibration: using sole {fallback_filter} master flat "
            f"for {filter_name} light"
        )
        return master_flats[fallback_filter]
    raise ValueError(
        f"No {filter_name} master flat is available for the light sequence"
    )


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
        )
        if not header_has_wcs(solved_header):
            continue
        locked_header = propagate_celestial_wcs(reference_header, solved_header)
        for written_path in written_aligned_paths:
            update_fits_celestial_wcs(written_path, locked_header)
        log(
            "Stage 03/05: trusted aligned WCS locked; "
            "propagating one celestial solution across the sequence"
        )
        return locked_header
    return reference_header


def _apply_sequence_frame_quality_flags(
    output_dir: Path,
    products: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Flag every frame after the full sequence baseline is available."""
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
            _frame_quality_flags_against_baseline(metrics, baseline_metrics),
        )
        product["quality_flags"] = flags
        decision = product.get("review_decision")
        if decision == "keep":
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
    existing_flags = list(product.get("quality_flags", []))
    had_metrics = isinstance(product.get("quality_metrics"), dict)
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
    product.update(
        {
            "source": str(source_path.resolve()) if source_path else product.get("source", ""),
            "calibrated": str(calibrated_path.resolve()),
            "aligned": str(aligned_path.resolve()),
            "shift_x": shift_x if shift_x is not None else product.get("shift_x"),
            "shift_y": shift_y if shift_y is not None else product.get("shift_y"),
            "filter_name": filter_name or product.get("filter_name") or _path_filter_name(aligned_path),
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
        if not isinstance(
            existing_by_path.get(str(path.resolve()), {}).get("quality_metrics"),
            dict,
        )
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
            measured[str(path.resolve())] = future.result()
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


@dataclass(frozen=True)
class _FitsImageLayout:
    path: Path
    shape: tuple[int, int]
    dtype: np.dtype
    data_offset: int
    scale: float
    zero: float


def _combine_stack_block(cube: np.ndarray, method: str) -> np.ndarray:
    if method == "median":
        return np.nanmedian(cube, axis=0, overwrite_input=True)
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
    raise ValueError(f"Unsupported stack method: {method}")


def _fits_image_layout(path: Path) -> _FitsImageLayout:
    """Inspect one aligned FITS file for efficient blockwise row streaming."""
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        for hdu in hdul:
            if hdu.data is None or np.asarray(hdu.data).ndim != 2:
                continue
            return _FitsImageLayout(
                path=path,
                shape=tuple(np.asarray(hdu.data).shape),
                dtype=np.asarray(hdu.data).dtype,
                data_offset=int(hdu._data_offset),
                scale=float(hdu.header.get("BSCALE", 1.0)),
                zero=float(hdu.header.get("BZERO", 0.0)),
            )
    raise ValueError(f"No 2D image HDU found in {path}")


def _read_fits_rows(
    stream: object,
    layout: _FitsImageLayout,
    y0: int,
    y1: int,
) -> np.ndarray:
    height, width = layout.shape
    if not (0 <= y0 <= y1 <= height):
        raise ValueError(f"Invalid FITS row range for {layout.path}: {y0}:{y1}")
    count = (y1 - y0) * width
    stream.seek(layout.data_offset + y0 * width * layout.dtype.itemsize)
    rows = np.fromfile(stream, dtype=layout.dtype, count=count)
    if rows.size != count:
        raise ValueError(f"Could not read aligned FITS row block: {layout.path}")
    rows = rows.reshape(y1 - y0, width)
    if layout.scale != 1.0 or layout.zero != 0.0:
        rows = rows * layout.scale + layout.zero
    return np.asarray(rows, dtype=np.float32)


def _blockwise_stack_and_rms(
    aligned_paths: list[Path],
    log: Log,
    target_memory_mb: int | None = None,
    progress: Progress = lambda _: None,
    stack_method: str = DEFAULT_STACK_METHOD,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a combined stack and residual RMS map without retaining the full cube."""
    if stack_method not in STACK_METHODS:
        raise ValueError(f"Unsupported stack method: {stack_method}")
    if not aligned_paths:
        raise ValueError("At least one aligned image is required")
    layouts = [_fits_image_layout(path) for path in aligned_paths]
    shape = layouts[0].shape
    for layout in layouts[1:]:
        if layout.shape != shape:
            raise ValueError(f"Aligned image dimensions do not match: {layout.path}")
    if target_memory_mb is None:
        target_memory_mb = _default_stack_memory_mb()
    height, width = shape
    bytes_per_row = max(len(aligned_paths) * width * np.dtype(np.float32).itemsize, 1)
    chunk_rows = max(1, min(height, target_memory_mb * 1024 * 1024 // bytes_per_row))
    block_count = int(np.ceil(height / chunk_rows))
    log(
        "Combining aligned lights blockwise: "
        f"{len(aligned_paths)} frame(s), {chunk_rows} row(s) per block, "
        f"{target_memory_mb} MB cube budget"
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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stack_block = _combine_stack_block(cube, stack_method)
            aligned_stack[y0:y1] = stack_block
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
    total = len(aligned_paths)

    def measure_frames(
        sources: list[dict[str, float]],
        frame_progress: Progress,
    ) -> tuple[list[list[float]], list[list[float]]]:
        frame_fluxes: list[list[float] | None] = [None] * total
        frame_source_fwhm: list[list[float] | None] = [None] * total

        def measure_path(path: Path) -> tuple[list[float], list[float]]:
            with fits.open(path, memmap=True) as hdul:
                return measure_source_metrics(_image_data(hdul), sources)

        workers = min(RMS_SCOUT_WORKERS, total)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_indexes = {
                executor.submit(measure_path, path): index
                for index, path in enumerate(aligned_paths)
            }
            for completed, future in enumerate(as_completed(future_indexes), start=1):
                index = future_indexes[future]
                fluxes, fwhm = future.result()
                frame_fluxes[index] = fluxes
                frame_source_fwhm[index] = fwhm
                frame_progress(completed / max(total, 1))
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
    with _SCOUT_LOCK:
        if scout_key in _ACTIVE_SCOUTS:
            raise ValueError("Background RMS scout is already running")
        _ACTIVE_SCOUTS.add(scout_key)
    scout_id = f"{threading.get_native_id()}-{id(aligned_stack)}"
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
            attach_wcs_coordinates(candidates, reference_header)
            rms_preview_path = write_rms_preview(
                rms_map, candidates, output_dir / "variability_rms_preview.png"
            )
            manifest = _load_calibration_manifest(output_dir) or {}
            manifest.update(
                {
                    "variability_rms_preview": str(rms_preview_path.resolve()),
                    "rms_candidates": candidates,
                    "vetting_summary": summary,
                    "wcs_candidate_identities": bool(candidates)
                    and all("ra_deg" in candidate for candidate in candidates),
                }
            )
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
                _ACTIVE_SCOUTS.discard(scout_key)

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
    if not stack_path.exists() or not rms_path.exists():
        raise ValueError("Build the aligned stack and RMS map before starting the scout")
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


def _build_imaging_products(
    output_dir: Path,
    products: list[dict[str, object]],
    reference_header: fits.Header,
    log: Log,
    progress: Progress,
    stack_method: str,
) -> dict[str, object]:
    imaging_dir = output_dir / "imaging"
    imaging_dir.mkdir(parents=True, exist_ok=True)
    grouped_paths: dict[str, list[Path]] = {}
    for product in products:
        if product.get("included", True):
            filter_name = str(product.get("filter_name") or "UNKNOWN")
            grouped_paths.setdefault(filter_name, []).append(Path(product["aligned"]))
    if not grouped_paths:
        raise ValueError("At least one reviewed DSO light must remain included")

    channel_stacks: dict[str, np.ndarray] = {}
    channel_paths: dict[str, str] = {}
    channel_previews: dict[str, str] = {}
    groups = sorted(grouped_paths.items())
    for group_index, (filter_name, paths) in enumerate(groups):
        log(
            f"DSO color combine: stacking {len(paths)} {filter_name} light(s) "
            f"with {stack_method} combine"
        )
        stack, _ = _blockwise_stack_and_rms(
            paths,
            log,
            progress=lambda value, index=group_index: progress(
                0.9 + 0.08 * (index + value) / len(groups)
            ),
            stack_method=stack_method,
        )
        stack_path = imaging_dir / f"{filter_name.lower()}_stack.fits"
        preview_path = imaging_dir / f"{filter_name.lower()}_stack_preview.png"
        write_fits(stack_path, stack, reference_header)
        write_stack_preview(stack, preview_path)
        channel_stacks[filter_name] = stack
        channel_paths[filter_name] = str(stack_path.resolve())
        channel_previews[filter_name] = str(preview_path.resolve())

    lrgb_preview_path, lrgb_cube = write_lrgb_preview(
        channel_stacks,
        imaging_dir / "lrgb_preview.png",
    )
    lrgb_stack_path = None
    if lrgb_cube is not None:
        lrgb_stack_path = imaging_dir / "lrgb_stack.fits"
        fits.PrimaryHDU(np.asarray(lrgb_cube, dtype=np.float32), header=reference_header).writeto(
            lrgb_stack_path,
            overwrite=True,
        )
        log("DSO color combine: LRGB preview and RGB FITS cube written")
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
        "lrgb_stack": str(lrgb_stack_path.resolve()) if lrgb_stack_path else None,
        "preview_stack": channel_paths[preferred_filter],
        "preview_image": channel_previews[preferred_filter],
        "filter_frame_counts": {
            filter_name: len(paths) for filter_name, paths in groups
        },
    }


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
    stack_method: str = DEFAULT_STACK_METHOD,
    background_scout: bool = False,
    workflow_mode: str = "science",
    staging_root: Path | None = None,
    archive_dir: Path | None = None,
    archive_on_complete: bool = False,
) -> dict[str, object]:
    workflow_mode = normalize_science_preset(workflow_mode)
    if workflow_mode in COLOR_PRESETS:
        imaging_products = _build_imaging_products(
            output_dir,
            products,
            reference_header,
            log,
            progress,
            stack_method,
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
        f"Stage 05/05: stacking aligned calibrated lights with {stack_method} combine"
    )
    aligned_stack, rms_map = _blockwise_stack_and_rms(
        aligned_paths,
        log,
        progress=lambda value: progress(0.9 + value * 0.06),
        stack_method=stack_method,
    )
    stack_path = output_dir / "aligned_stack.fits"
    write_fits(stack_path, aligned_stack, reference_header)
    rms_path = output_dir / "variability_rms.fits"
    write_fits(rms_path, rms_map, reference_header)
    stack_preview_path = write_stack_preview(
        aligned_stack, output_dir / "aligned_stack_preview.png"
    )
    rms_preview_path = write_rms_preview(
        rms_map, [], output_dir / "variability_rms_preview.png"
    )
    photometry_sources = detect_stack_sources(aligned_stack)
    for index, source in enumerate(photometry_sources, start=1):
        source["label"] = f"SRC-{index:03d}"
    has_wcs_source_identities = attach_wcs_coordinates(
        photometry_sources, reference_header
    )
    manifest = {
        "master_dark": str(master_dark_path.resolve()),
        "master_flat": str(master_flat_path.resolve()),
        "aligned_stack": str(stack_path.resolve()),
        "aligned_stack_preview": str(stack_preview_path.resolve()),
        "variability_rms": str(rms_path.resolve()),
        "variability_rms_preview": str(rms_preview_path.resolve()),
        "preview_frame_width": int(aligned_stack.shape[1]),
        "preview_frame_height": int(aligned_stack.shape[0]),
        "stack_method": stack_method,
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
    existing_manifest = _load_calibration_manifest(output_dir) or {}
    workflow_mode = normalize_science_preset(existing_manifest.get("workflow_mode", "variable_star"))
    existing_by_path = {
        str(Path(item["aligned"]).resolve()): dict(item)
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
        resolved_aligned = str(aligned_path.resolve())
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
    manifest = {
        "master_dark": str((output_dir / "masters" / "master_dark.fits").resolve()),
        "master_flat": str((output_dir / "masters" / "master_flat.fits").resolve()),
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


def apply_frame_review(
    output_dir: Path,
    aligned_path: Path,
    included: bool,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    target = str(Path(aligned_path).resolve())
    for frame in manifest.get("frames", []):
        if str(Path(frame["aligned"]).resolve()) == target:
            frame["included"] = bool(included)
            frame["review_decision"] = "keep" if included else "exclude"
            break
    else:
        raise ValueError(f"Aligned frame is not present in the manifest: {aligned_path}")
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
        "rms_candidates",
        "photometry_sources",
        "vetting_summary",
        "wcs_candidate_identities",
        "wcs_source_identities",
        "stack_method",
        "imaging_products",
        "color_products",
    ]:
        manifest.pop(stale_key, None)
    return _write_calibration_manifest(output_dir, manifest)


def rebuild_reviewed_calibration_products(
    output_dir: Path,
    log: Log = print,
    progress: Progress = lambda _: None,
    stack_method: str = DEFAULT_STACK_METHOD,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    products = list(manifest.get("frames", []))
    aligned_paths = [
        Path(item["aligned"]) for item in products if item.get("included", True)
    ]
    if not aligned_paths:
        raise ValueError("At least one reviewed light must remain included")
    with fits.open(aligned_paths[0], memmap=False) as hdul:
        header = next(
            hdu.header.copy()
            for hdu in hdul
            if hdu.data is not None and np.asarray(hdu.data).ndim == 2
        )
    log(
        "Review rebuild: combining "
        f"{len(aligned_paths)} included light(s) after quality review"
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
        workflow_mode=normalize_science_preset(manifest.get("workflow_mode", "variable_star")),
        staging_root=Path(str(manifest["staging_root"])) if manifest.get("staging_root") else None,
        archive_dir=Path(str(manifest["archive_dir"])) if manifest.get("archive_dir") else None,
        archive_on_complete=bool(manifest.get("archive_on_complete", False)),
    )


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

    master_dark_path = masters_dir / "master_dark.fits"
    master_flat_path = masters_dir / "master_flat.fits"
    lights = sorted(config.lights, key=frame_sort_key)
    expected_aligned = [aligned_dir / path.name for path in lights]
    if (
        master_dark_path.exists()
        and master_flat_path.exists()
        and expected_aligned
        and all(path.exists() for path in expected_aligned)
    ):
        log("Resume checkpoint: all aligned lights already exist; skipping calibration and alignment")
        manifest = resume_calibration_products(config.output_dir, log, progress)
        manifest.update(_serialize_calibration_config(config))
        return _write_calibration_manifest(config.output_dir, manifest)

    if master_dark_path.exists() and master_flat_path.exists():
        log("Stage 01/05: reusing checkpointed master calibration frames")
        master_dark, _ = read_fits(master_dark_path)
    else:
        log("Stage 01/05: building master calibration frames")
        master_dark = create_master_dark(config.darks, log)
        write_fits(master_dark_path, master_dark, header={})
    master_flats, master_flat_paths = _build_master_flats(
        config,
        master_dark,
        masters_dir,
        log,
    )
    log(
        "Calibration engine ready: "
        + ("optional C++ accelerator" if native_core.accelerated else "Python/numpy core")
    )

    reference: np.ndarray | None = None
    registration_reference: TranslationReference | None = None
    reference_header: fits.Header | None = None
    aligned_paths: list[Path] = []
    products: list[dict[str, object]] = []
    accepted_shifts: list[tuple[float, float]] = []
    accepted_metrics: list[dict[str, object]] = []
    written_aligned_paths: list[Path] = []
    wcs_candidates: list[tuple[dict[str, object], Path, fits.Header]] = []
    attempted_wcs_paths: set[Path] = set()
    existing_manifest = _load_calibration_manifest(config.output_dir) or {}
    existing_by_path = {
        str(Path(item["aligned"]).resolve()): dict(item)
        for item in existing_manifest.get("frames", [])
        if item.get("aligned")
    }
    total = len(lights)
    for index, light_path in enumerate(lights):
        frame_number = index + 1
        calibrated_path = calibrated_dir / light_path.name
        aligned_path = aligned_dir / light_path.name
        if calibrated_path.exists() and aligned_path.exists():
            if reference is None:
                reference, reference_header = read_fits(aligned_path)
                registration_reference = prepare_translation_reference(reference)
                log("Resume checkpoint: pinned existing aligned light as alignment reference")
            log(f"Resume checkpoint: reusing aligned light {frame_number:03d}/{total:03d}: {light_path.name}")
            product = _frame_product(
                config.output_dir,
                light_path,
                calibrated_path,
                aligned_path,
                accepted_metrics,
                previous=existing_by_path.get(str(aligned_path.resolve())),
            )
            written_aligned_paths.append(aligned_path)
            products.append(product)
            if product.get("included", True):
                aligned_paths.append(aligned_path)
                accepted_metrics.append(dict(product["quality_metrics"]))
                previous_x = product.get("shift_x")
                previous_y = product.get("shift_y")
                if previous_x is not None and previous_y is not None:
                    accepted_shifts.append((float(previous_x), float(previous_y)))
            progress(frame_number / total * 0.9)
            continue

        if calibrated_path.exists():
            log(f"Stage 02/05: reusing calibrated light {frame_number:03d}/{total:03d}: {light_path.name}")
            calibrated, header = read_fits(calibrated_path)
        else:
            log(f"Stage 02/05: calibrating light {frame_number:03d}/{total:03d}: {light_path.name}")
            _, source_header = read_fits(light_path)
            light_filter = infer_filter_name(light_path, source_header)
            calibrated, header = calibrate_light(
                light_path,
                master_dark,
                _select_master_flat(light_filter, master_flats, log),
            )
            write_fits(calibrated_path, calibrated, header)

        shift_x = 0.0
        shift_y = 0.0
        aligned = calibrated
        if reference is None:
            reference = calibrated
            registration_reference = prepare_translation_reference(reference)
            reference_header = header
            log("Stage 04/05: pinned first calibrated light as alignment reference")
        elif config.align_frames:
            shift_x, shift_y = estimate_translation(registration_reference, calibrated)
            aligned = apply_translation(calibrated, shift_x, shift_y)
            log(f"Stage 04/05: aligned {light_path.name}: dx={shift_x:+.2f}, dy={shift_y:+.2f}")
        alignment_flags = _alignment_quality_flags(shift_x, shift_y, accepted_shifts)

        # All aligned outputs live on the same reference pixel grid. Solve an
        # aligned product once, then copy only its celestial WCS cards.
        aligned_header = propagate_celestial_wcs(header, reference_header)
        write_fits(aligned_path, aligned, aligned_header)
        written_aligned_paths.append(aligned_path)
        product = _frame_product(
            config.output_dir,
            light_path,
            calibrated_path,
            aligned_path,
            accepted_metrics,
            aligned_data=aligned,
            shift_x=shift_x,
            shift_y=shift_y,
            alignment_flags=alignment_flags,
            previous=existing_by_path.get(str(aligned_path.resolve())),
            filter_name=infer_filter_name(light_path, header),
        )
        if config.solve_wcs and not header_has_wcs(reference_header or fits.Header()):
            if _is_trusted_wcs_candidate(product):
                wcs_candidates.append((product, aligned_path, aligned_header))
            if (
                frame_number >= min(total, WCS_REFERENCE_WINDOW)
                and wcs_candidates
                and len(attempted_wcs_paths) < WCS_SOLVE_ATTEMPTS
            ):
                reference_header = _lock_aligned_reference_wcs(
                    wcs_candidates,
                    attempted_wcs_paths,
                    reference_header or header,
                    written_aligned_paths,
                    config,
                    log,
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

    products = _apply_sequence_frame_quality_flags(config.output_dir, products)
    aligned_paths = [
        Path(item["aligned"]) for item in products if item.get("included", True)
    ]
    manifest = {
        "master_dark": str(master_dark_path.resolve()),
        "master_flat": str(master_flat_path.resolve()),
        "master_flats": {
            filter_name: str(path.resolve())
            for filter_name, path in master_flat_paths.items()
        },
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
        "solve_wcs": bool(config.solve_wcs),
        "solve_field_executable": str(config.solve_field_executable),
        "darks": [str(path.resolve()) for path in config.darks],
        "flats": [str(path.resolve()) for path in config.flats],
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
