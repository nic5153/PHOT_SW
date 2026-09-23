from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift


@lru_cache(maxsize=8)
def _registration_taper(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    taper_y = np.hanning(height).astype(np.float32)
    taper_x = np.hanning(width).astype(np.float32)
    return taper_y[:, None] * taper_x[None, :]


def _registration_image(data: np.ndarray) -> np.ndarray:
    """Retain compact stellar structure while suppressing broad flat residuals."""
    median = float(np.nanmedian(data))
    image = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=median)
    image = image - gaussian_filter(image, sigma=8.0)
    image = np.clip(image, 0.0, None)
    return image * _registration_taper(image.shape)


@dataclass(frozen=True)
class TranslationReference:
    shape: tuple[int, int]
    spectrum: np.ndarray


def prepare_translation_reference(reference: np.ndarray) -> TranslationReference:
    """Precompute registration work shared by every frame in a sequence."""
    return TranslationReference(
        shape=reference.shape,
        spectrum=rfft2(_registration_image(reference), workers=-1),
    )


def _gaussian_peak_offset(before: float, center: float, after: float) -> float:
    """Estimate a subpixel offset from three samples around a positive peak."""
    before_log, center_log, after_log = np.log(
        np.maximum([before, center, after], 1e-12)
    )
    curvature = before_log - 2.0 * center_log + after_log
    if abs(curvature) < 1e-12:
        return 0.0
    return float(
        np.clip(0.5 * (before_log - after_log) / curvature, -0.5, 0.5)
    )


def estimate_translation(
    reference: np.ndarray | TranslationReference,
    moving: np.ndarray,
) -> tuple[float, float]:
    """Return the x/y shift that maps moving image pixels onto the reference."""
    prepared = (
        reference
        if isinstance(reference, TranslationReference)
        else prepare_translation_reference(reference)
    )
    if prepared.shape != moving.shape:
        raise ValueError("Reference and moving image shapes do not match")
    mov = _registration_image(moving)
    cross_power = prepared.spectrum * np.conj(rfft2(mov, workers=-1))
    denominator = np.abs(cross_power)
    cross_power = np.divide(
        cross_power,
        denominator,
        out=np.zeros_like(cross_power),
        where=denominator > 1e-12,
    )
    correlation = np.abs(irfft2(cross_power, s=prepared.shape, workers=-1))
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), prepared.shape)
    height, width = prepared.shape
    offset_x = _gaussian_peak_offset(
        correlation[peak_y, (peak_x - 1) % width],
        correlation[peak_y, peak_x],
        correlation[peak_y, (peak_x + 1) % width],
    )
    offset_y = _gaussian_peak_offset(
        correlation[(peak_y - 1) % height, peak_x],
        correlation[peak_y, peak_x],
        correlation[(peak_y + 1) % height, peak_x],
    )
    if peak_x > width // 2:
        peak_x -= width
    if peak_y > height // 2:
        peak_y -= height
    return float(peak_x + offset_x), float(peak_y + offset_y)


def apply_translation(data: np.ndarray, shift_x: float, shift_y: float) -> np.ndarray:
    rounded_x = int(round(shift_x))
    rounded_y = int(round(shift_y))
    if abs(shift_x - rounded_x) < 1e-8 and abs(shift_y - rounded_y) < 1e-8:
        output = np.full_like(data, np.nan)
        height, width = data.shape
        source_x0 = max(0, -rounded_x)
        source_x1 = min(width, width - rounded_x)
        source_y0 = max(0, -rounded_y)
        source_y1 = min(height, height - rounded_y)
        target_x0 = max(0, rounded_x)
        target_x1 = min(width, width + rounded_x)
        target_y0 = max(0, rounded_y)
        target_y1 = min(height, height + rounded_y)
        output[target_y0:target_y1, target_x0:target_x1] = data[
            source_y0:source_y1, source_x0:source_x1
        ]
        return output
    return nd_shift(
        data,
        shift=(shift_y, shift_x),
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
