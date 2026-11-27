"""Drizzle integration (variable-pixel linear reconstruction, Fruchter & Hook 2002).

Instead of resampling every frame onto the reference grid and averaging, each
calibrated detector pixel is shrunk to ``pixfrac`` of its size, mapped through
the frame's registration onto an output grid ``scale`` times finer, and its
value is shared among the output pixels it overlaps, in proportion to the
overlap area. Dithered frames fill the finer grid, which recovers resolution
from undersampled stars; the drop is an axis-aligned square ("turbo" kernel),
which is exact for translations and close for the small rotations between
frames.

Values are the stack-normalized frame values (scale x frame + background
plane), so the result is in the same units as the ordinary stack. Pixels far
above the ordinary stack (satellite trails, cosmic rays) are rejected first:
more than 5 sigma plus half the local signal above it, so star cores whose
seeing differs from the stack's are kept.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates, zoom

from .alignment import FrameAlignment
from .fitsio import read_fits
from .imaging import evaluate_background

DRIZZLE_SCALES = (0, 1, 2, 3)
DEFAULT_PIXFRAC = 0.7
REJECT_SIGMA = 5.0
REJECT_SIGNAL_FRACTION = 0.5
_SIP_PREFIXES = ("A_", "B_", "AP_", "BP_")


@dataclass(frozen=True)
class DrizzleFrame:
    calibrated: Path
    alignment: FrameAlignment
    scale: float = 1.0
    plane: tuple[float, ...] = (0.0, 0.0, 0.0)   # background surface coefficients (imaging.evaluate_background)
    weight: float = 1.0


def drizzle_header(header: fits.Header, scale: int) -> fits.Header:
    """Celestial WCS of the drizzled grid: pixels ``scale`` times smaller, same sky.

    SIP distortion terms describe the original pixel grid and are dropped.
    """
    result = header.copy()
    if scale == 1:
        return result
    for axis in (1, 2):
        if f"CRPIX{axis}" in result:
            result[f"CRPIX{axis}"] = (float(result[f"CRPIX{axis}"]) - 0.5) * scale + 0.5
    if any(f"CD{i}_{j}" in result for i in (1, 2) for j in (1, 2)):
        for i in (1, 2):
            for j in (1, 2):
                if f"CD{i}_{j}" in result:
                    result[f"CD{i}_{j}"] = float(result[f"CD{i}_{j}"]) / scale
    else:
        for axis in (1, 2):
            if f"CDELT{axis}" in result:
                result[f"CDELT{axis}"] = float(result[f"CDELT{axis}"]) / scale
    if any(str(key).startswith(_SIP_PREFIXES) for key in result.keys()):
        for key in [key for key in result.keys() if str(key).startswith(_SIP_PREFIXES)]:
            result.remove(key, ignore_missing=True, remove_all=True)
        for axis in (1, 2):
            if f"CTYPE{axis}" in result:
                result[f"CTYPE{axis}"] = str(result[f"CTYPE{axis}"]).replace("-SIP", "")
    result["DRIZZLE"] = (int(scale), "drizzle output scale (finer pixels)")
    return result


def _robust_sigma(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if not values.size:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def drizzle_frames(
    frames: Sequence[DrizzleFrame],
    reference: np.ndarray,
    scale: int = 2,
    pixfrac: float = DEFAULT_PIXFRAC,
    log: Callable[[str], None] = lambda _: None,
    progress: Callable[[float], None] = lambda _: None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Drizzle calibrated frames onto a grid ``scale`` x the reference stack's.

    ``reference`` is the ordinary stack of the same frames (on the reference
    grid); it supplies the outlier rejection and fills output pixels no drop
    reached.
    """
    if scale not in DRIZZLE_SCALES[1:]:
        raise ValueError(f"Drizzle scale must be one of {DRIZZLE_SCALES[1:]}")
    if not 0.1 <= pixfrac <= 1.0:
        raise ValueError("Drizzle drop size (pixfrac) must be from 0.1 to 1")
    height, width = reference.shape
    out_h, out_w = height * scale, width * scale
    flux = np.zeros(out_h * out_w, dtype=np.float64)
    weight = np.zeros(out_h * out_w, dtype=np.float64)
    finite_ref = np.isfinite(reference)
    model = np.where(finite_ref, reference, np.float32(np.median(reference[finite_ref])))
    sky = float(np.median(model[::4, ::4]))
    center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
    rejected_total = 0
    for index, frame in enumerate(frames):
        data, _ = read_fits(frame.calibrated)
        if data.shape != reference.shape:
            raise ValueError(f"{frame.calibrated.name} is {data.shape[1]}x{data.shape[0]}, "
                             f"the stack {width}x{height}: drizzle needs one detector size")
        if frame.alignment.meridian_flipped:
            data = data[::-1, ::-1]
        yy, xx = np.indices(data.shape, dtype=np.float32)
        matrix = frame.alignment.linear_map()
        dx, dy = xx - center_x, yy - center_y
        ref_x = (matrix[0, 0] * dx + matrix[0, 1] * dy + center_x + frame.alignment.shift_x).astype(np.float32)
        ref_y = (matrix[1, 0] * dx + matrix[1, 1] * dy + center_y + frame.alignment.shift_y).astype(np.float32)
        del xx, yy, dx, dy
        surface = evaluate_background(frame.plane, (ref_x - center_x) / width, (ref_y - center_y) / height)
        values = (np.float32(frame.scale) * data + np.asarray(surface, dtype=np.float32))
        expected = map_coordinates(model, [ref_y, ref_x], order=1, mode="constant", cval=np.nan).astype(np.float32)
        residual = values - expected
        sigma = _robust_sigma(residual[::3, ::3])
        bad = ~np.isfinite(values) | ~np.isfinite(expected)
        if np.isfinite(sigma) and sigma > 0:
            bad |= residual > REJECT_SIGMA * sigma + REJECT_SIGNAL_FRACTION * np.abs(expected - sky)
        rejected_total += int(np.count_nonzero(bad & np.isfinite(expected)))
        del residual, expected
        # Drop: a square of side pixfrac (input pixels) x scale, x the frame's linear scale.
        half = 0.5 * pixfrac * scale * float(np.sqrt(abs(np.linalg.det(matrix))))
        u = (ref_x + 0.5) * scale - 0.5
        v = (ref_y + 0.5) * scale - 0.5
        del ref_x, ref_y
        left, right, bottom, top = u - half, u + half, v - half, v + half
        first_x = np.floor(left + 0.5).astype(np.int32)
        first_y = np.floor(bottom + 0.5).astype(np.int32)
        span = int(np.ceil(2 * half)) + 1
        good = ~bad
        weighted = np.where(good, values, 0.0).astype(np.float64) * frame.weight
        for kx in range(span):
            column = first_x + kx
            overlap_x = np.clip(np.minimum(right, column + 0.5) - np.maximum(left, column - 0.5), 0.0, None)
            for ky in range(span):
                row = first_y + ky
                overlap_y = np.clip(np.minimum(top, row + 0.5) - np.maximum(bottom, row - 0.5), 0.0, None)
                area = overlap_x * overlap_y
                use = good & (area > 0) & (column >= 0) & (column < out_w) & (row >= 0) & (row < out_h)
                if not use.any():
                    continue
                target = row[use].astype(np.int64) * out_w + column[use]
                share = area[use].astype(np.float64)
                flux += np.bincount(target, weights=share * weighted[use], minlength=flux.size)
                weight += np.bincount(target, weights=share * frame.weight, minlength=weight.size)
        progress((index + 1) / len(frames))
    weight_map = weight.reshape(out_h, out_w)
    covered = weight_map > 1e-3 * max(float(np.median(weight_map[weight_map > 0])) if (weight_map > 0).any() else 1.0, 1e-12)
    result = np.full((out_h, out_w), np.nan, dtype=np.float32)
    result[covered] = (flux.reshape(out_h, out_w)[covered] / weight_map[covered]).astype(np.float32)
    # Output pixels no drop reached (too few dithers for a small drop): the
    # ordinary stack, upsampled, so the image has no holes.
    holes = ~covered & np.isfinite(zoom(np.where(finite_ref, 1.0, np.nan), scale, order=0))
    if holes.any():
        result[holes] = zoom(model, scale, order=1)[holes]
    outside = ~np.isfinite(zoom(np.where(finite_ref, 1.0, np.nan), scale, order=0))
    result[outside] = np.nan
    info = {
        "scale": int(scale),
        "pixfrac": float(pixfrac),
        "frames": len(frames),
        "rejected_pixels": rejected_total,
        "filled_from_stack": int(holes.sum()),
        "coverage_median": float(np.median(weight_map[covered])) if covered.any() else 0.0,
    }
    if holes.sum() > 0.01 * holes.size:
        log(f"WARNING: drizzle left {100 * holes.sum() / holes.size:.1f}% of output pixels without data "
            "(too few dithered frames for this drop size); they were filled from the ordinary stack. "
            "Use a larger drop size or more dithered frames.")
    return result, info
