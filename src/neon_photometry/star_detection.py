"""Sky background and point-source detection (numpy/scipy only).

The photometry pipeline's blend check uses these on the source-lock image:
``background`` gives a smooth sky and per-pixel noise, ``find_stars`` the
stars above it. Images are float32 (y, x); NaN marks pixels without data.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def robust_sigma(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


# ----------------------------------------------------------------- background

def _interpolation_matrix(size: int, cells: int, cell: int) -> np.ndarray:
    """(size, cells) linear interpolation weights from cell centres to pixels."""
    position = (np.arange(size) + 0.5) / cell - 0.5
    position = np.clip(position, 0, cells - 1)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, cells - 1)
    fraction = position - low
    matrix = np.zeros((size, cells), dtype=np.float32)
    matrix[np.arange(size), low] += 1 - fraction
    matrix[np.arange(size), high] += fraction
    return matrix


def background(data: np.ndarray, mask: np.ndarray | None = None, tile: int = 128,
               clip: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Smooth sky (and the per-tile robust noise) from sigma-clipped tile medians.

    Bright tiles (stars, a galaxy core) are clipped per tile, then the tile
    grid is median-filtered and bilinearly expanded with two small matrix
    products, which costs almost nothing on a full frame.
    """
    height, width = data.shape
    rows, columns = -(-height // tile), -(-width // tile)
    padded = np.full((rows * tile, columns * tile), np.nan, dtype=np.float32)
    padded[:height, :width] = data
    if mask is not None:
        padded[:height, :width][mask] = np.nan
    def tiles(array):
        return array.reshape(rows, tile, columns, tile).transpose(0, 2, 1, 3).reshape(rows, columns, tile * tile)

    cells = tiles(padded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmedian(cells, axis=-1)
        spread = 1.4826 * np.nanmedian(np.abs(cells - level[..., None]), axis=-1)
        for _ in range(2):
            keep = np.abs(cells - level[..., None]) <= clip * np.maximum(spread, 1e-12)[..., None]
            clipped = np.where(keep, cells, np.nan)
            level = np.nanmedian(clipped, axis=-1)
            spread = 1.4826 * np.nanmedian(np.abs(clipped - level[..., None]), axis=-1)
    bad = ~np.isfinite(level)
    if bad.all():
        level[:] = 0.0
    elif bad.any():
        level[bad] = np.nanmedian(level)
    if min(rows, columns) >= 3:
        level = ndimage.median_filter(level, size=3, mode="nearest")
    wy = _interpolation_matrix(height, rows, tile)
    wx = _interpolation_matrix(width, columns, tile)
    sky = ((wy @ level.astype(np.float32)) @ wx.T).astype(np.float32)
    # Noise from the sky-subtracted residual, so a gradient inside a tile
    # (a galaxy bulge, vignetting) is not mistaken for pixel noise. The
    # differences of neighbouring pixels remove what the bilinear sky misses.
    residual = np.full_like(padded, np.nan)
    residual[:height, :width] = padded[:height, :width] - sky
    shifted = np.full_like(residual, np.nan)
    shifted[:, :-1] = residual[:, 1:] - residual[:, :-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        differences = tiles(shifted)
        spread = 1.4826 * np.nanmedian(np.abs(differences - np.nanmedian(differences, axis=-1)[..., None]), axis=-1) / math.sqrt(2)
    bad = ~np.isfinite(spread)
    if bad.all():
        spread[:] = 0.0
    elif bad.any():
        spread[bad] = np.nanmedian(spread)
    noise = (wy @ spread.astype(np.float32)) @ wx.T
    return sky, noise.astype(np.float32)


# ---------------------------------------------------------------------- stars

@dataclass
class StarList:
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    peak: np.ndarray
    fwhm: np.ndarray
    saturated: np.ndarray

    def __len__(self) -> int:
        return int(self.x.size)

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def subset(self, keep) -> "StarList":
        return StarList(*(np.asarray(getattr(self, name))[keep] for name in
                          ("x", "y", "flux", "peak", "fwhm", "saturated")))


def find_stars(image: np.ndarray, *, noise: float | np.ndarray | None = None, fwhm: float = 3.0,
               threshold: float = 8.0, max_stars: int = 3000, border: int = 12,
               saturated: np.ndarray | None = None, bad: np.ndarray | None = None) -> StarList:
    """Point sources in a background-subtracted image, brightest first.

    Detection runs on the PSF-smoothed image; centroids and second moments
    come from a 9x9 window of the unsmoothed image. Hot pixels and cosmic
    rays (most light in one pixel) and very elongated or extended peaks are
    dropped. ``saturated`` marks detector pixels that were clipped.
    """
    finite = np.isfinite(image)
    if bad is not None:
        finite &= ~bad
    filled = np.where(finite, image, 0.0).astype(np.float32)
    sigma = max(fwhm * FWHM_TO_SIGMA, 0.6)
    smooth = ndimage.gaussian_filter(filled, sigma)
    if noise is None:
        noise = robust_sigma(smooth[::3, ::3][finite[::3, ::3]])
    else:
        # A per-pixel image noise becomes the smoothed-image noise.
        noise = np.asarray(noise) / (2.0 * math.sqrt(math.pi) * sigma)
    size = max(5, int(round(2 * fwhm)) | 1)
    peaks = (smooth == ndimage.maximum_filter(smooth, size=size)) & (smooth > threshold * noise) & finite
    peaks[:border] = peaks[-border:] = False
    peaks[:, :border] = peaks[:, -border:] = False
    ys, xs = np.nonzero(peaks)
    if not ys.size:
        empty = np.zeros(0)
        return StarList(empty, empty, empty, empty, empty, np.zeros(0, bool))
    order = np.argsort(smooth[ys, xs])[::-1][:3 * max_stars]
    ys, xs = ys[order], xs[order]
    offsets = np.arange(-4, 5)
    rows = ys[:, None, None] + offsets[None, :, None]
    cols = xs[:, None, None] + offsets[None, None, :]
    stamps = filled[rows, cols].astype(np.float64)
    local = np.percentile(stamps.reshape(len(ys), -1), 20, axis=1)
    weights = np.clip(stamps - local[:, None, None], 0, None)
    total = weights.sum(axis=(1, 2))
    ok = total > 0
    total = np.where(ok, total, 1.0)
    dy = (weights * offsets[None, :, None]).sum(axis=(1, 2)) / total
    dx = (weights * offsets[None, None, :]).sum(axis=(1, 2)) / total
    vy = (weights * (offsets[None, :, None] - dy[:, None, None]) ** 2).sum(axis=(1, 2)) / total
    vx = (weights * (offsets[None, None, :] - dx[:, None, None]) ** 2).sum(axis=(1, 2)) / total
    cxy = (weights * (offsets[None, :, None] - dy[:, None, None]) * (offsets[None, None, :] - dx[:, None, None])).sum(axis=(1, 2)) / total
    peak = stamps[:, 4, 4] - local
    sharp = weights.max(axis=(1, 2)) / total
    trace = vx + vy
    ellipticity = np.sqrt((vx - vy) ** 2 + 4 * cxy ** 2) / np.maximum(trace, 1e-6)
    width = 2.3548 * np.sqrt(np.maximum(trace / 2, 0))
    ok &= (sharp < 0.6) & (ellipticity < 0.5) & (width > 0.8) & (width < 4 * max(fwhm, 2.0))
    if saturated is not None:
        is_saturated = saturated[rows, cols].any(axis=(1, 2))
    else:
        is_saturated = np.zeros(len(ys), bool)
    keep = np.nonzero(ok)[0][:max_stars]
    return StarList(xs[keep] + dx[keep], ys[keep] + dy[keep], total[keep], peak[keep], width[keep], is_saturated[keep])
