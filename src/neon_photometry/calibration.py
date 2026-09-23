from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits

from .fitsio import read_fits
from .native import native_core


Log = Callable[[str], None]


def _median_stack(paths: Sequence[Path], label: str, log: Log) -> np.ndarray:
    if not paths:
        raise ValueError(f"At least one {label} frame is required")
    frames = []
    expected_shape: tuple[int, int] | None = None
    for path in paths:
        data, _ = read_fits(path)
        if expected_shape is None:
            expected_shape = data.shape
        if data.shape != expected_shape:
            raise ValueError(f"{label.title()} frame shape mismatch: {path}")
        frames.append(data)
    log(f"Stacking {len(frames)} {label} frame(s) with median combine")
    return np.median(np.stack(frames), axis=0)


def create_master_dark(paths: Sequence[Path], log: Log) -> np.ndarray:
    return _median_stack(paths, "dark", log)


def create_master_flat(
    paths: Sequence[Path], master_dark: np.ndarray, log: Log
) -> np.ndarray:
    raw_flat = _median_stack(paths, "flat", log)
    calibrated_flat = raw_flat - master_dark
    finite = calibrated_flat[np.isfinite(calibrated_flat) & (calibrated_flat > 0)]
    if finite.size == 0:
        raise ValueError("Master flat has no positive finite pixels after dark subtraction")
    normalization = float(np.median(finite))
    log(f"Normalizing master flat at median signal {normalization:.3f}")
    flat = calibrated_flat / normalization
    flat[~np.isfinite(flat) | (np.abs(flat) < 1e-12)] = 1.0
    return flat


def calibrate_light(
    path: Path, master_dark: np.ndarray, master_flat: np.ndarray
) -> tuple[np.ndarray, fits.Header]:
    light, header = read_fits(path)
    return native_core.calibrate(light, master_dark, master_flat), header

