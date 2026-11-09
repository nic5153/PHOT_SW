"""Difference-image analysis primitives for the epoch survey (numpy/scipy only).

Conventions: images are float32 (y, x); NaN marks pixels without data. A
``PolyMap`` maps output (grid) pixel coordinates to input pixel coordinates,
which is the direction resampling needs. Kernels are applied by convolution.

The subtraction follows Alard & Lupton (1998): a kernel built from Gaussians
times polynomials is fitted on star stamps so that convolving the sharper
image matches the PSF and photometric scale of the other; the kernel is
fitted per tile and blended, so it may vary across the field. Detection uses
the PSF matched filter (Zackay et al. 2016 call it the score image), with the
noise normalized empirically in tiles so crowded regions such as the M31
bulge, where subtraction residuals exceed the formal noise, do not flood the
candidate list.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree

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


def measure_fwhm(image: np.ndarray, stars: StarList, *, count: int = 40, isolation: float = 15.0) -> float:
    """FWHM from the azimuthal profile of a median stack of isolated stars."""
    if len(stars) < 3:
        return float("nan")
    good = ~stars.saturated
    xy = stars.xy
    tree = cKDTree(xy)
    neighbours = tree.query(xy, k=2)[0][:, 1] if len(stars) > 1 else np.full(len(stars), np.inf)
    candidates = np.nonzero(good & (neighbours > isolation))[0][:count]
    if candidates.size < 3:
        candidates = np.nonzero(good)[0][:count]
    half = 10
    height, width = image.shape
    stamps = []
    for index in candidates:
        x, y = xy[index]
        ix, iy = int(round(x)), int(round(y))
        if not (half <= ix < width - half and half <= iy < height - half):
            continue
        cut = image[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
        if not np.isfinite(cut).all():
            continue
        cut = ndimage.shift(cut, (iy - y, ix - x), order=3, mode="nearest")
        cut -= np.median(np.concatenate([cut[0], cut[-1], cut[:, 0], cut[:, -1]]))
        if cut[half, half] <= 0:
            continue
        stamps.append(cut / cut[half - 1:half + 2, half - 1:half + 2].max())
    if len(stamps) < 3:
        return float("nan")
    stack = np.median(stamps, axis=0)
    yy, xx = np.indices(stack.shape)
    radius2 = ((xx - half) ** 2 + (yy - half) ** 2).ravel()
    values = stack.ravel()
    # Gaussian fit to the core (ln value linear in r^2), which is where the
    # FWHM is defined and where faint wings and neighbours matter least.
    core = (values > 0.15) & (values <= 1.2) & (radius2 <= (half - 1) ** 2)
    if core.sum() < 6:
        return float("nan")
    slope, _ = np.polyfit(radius2[core], np.log(values[core]), 1, w=values[core])
    if slope >= 0:
        return float("nan")
    return float(2.3548 * math.sqrt(-1.0 / (2.0 * slope)))


# -------------------------------------------------------------- geometry maps

@dataclass
class PolyMap:
    """Polynomial (x, y) -> (x', y') in normalized coordinates."""
    order: int
    centre: tuple[float, float]
    scale: float
    coef_x: np.ndarray
    coef_y: np.ndarray
    rms: float = float("nan")
    matches: int = 0

    @staticmethod
    def _terms(u, v, order):
        return [u ** i * v ** j for total in range(order + 1) for i in range(total, -1, -1) for j in [total - i]]

    def __call__(self, x, y):
        u = (np.asarray(x, dtype=np.float64) - self.centre[0]) / self.scale
        v = (np.asarray(y, dtype=np.float64) - self.centre[1]) / self.scale
        terms = self._terms(u, v, self.order)
        return (sum(c * t for c, t in zip(self.coef_x, terms)),
                sum(c * t for c, t in zip(self.coef_y, terms)))

    @classmethod
    def fit(cls, source: np.ndarray, target: np.ndarray, order: int = 2, *, clip: float = 3.0,
            iterations: int = 4, centre=None, scale=None) -> "PolyMap":
        source, target = np.asarray(source, float), np.asarray(target, float)
        n_terms = (order + 1) * (order + 2) // 2
        if len(source) < max(n_terms + 3, 6):
            raise ValueError(f"{len(source)} point pairs are too few for an order-{order} map")
        centre = tuple(source.mean(axis=0)) if centre is None else centre
        scale = float(np.max(np.abs(source - centre))) or 1.0 if scale is None else scale
        u, v = (source[:, 0] - centre[0]) / scale, (source[:, 1] - centre[1]) / scale
        design = np.column_stack(cls._terms(u, v, order))
        keep = np.ones(len(source), bool)
        for _ in range(iterations):
            coef_x, *_ = np.linalg.lstsq(design[keep], target[keep, 0], rcond=None)
            coef_y, *_ = np.linalg.lstsq(design[keep], target[keep, 1], rcond=None)
            residual = np.hypot(design @ coef_x - target[:, 0], design @ coef_y - target[:, 1])
            limit = max(clip * 1.4826 * np.median(residual[keep]), 0.05)
            new_keep = residual < limit
            if new_keep.sum() < n_terms + 3 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        rms = float(np.sqrt(np.mean(residual[keep] ** 2)))
        return cls(order, (float(centre[0]), float(centre[1])), float(scale), coef_x, coef_y, rms, int(keep.sum()))

    def to_dict(self) -> dict:
        return dict(order=self.order, centre=list(self.centre), scale=self.scale, coef_x=self.coef_x.tolist(),
                    coef_y=self.coef_y.tolist(), rms=self.rms, matches=self.matches)

    @classmethod
    def from_dict(cls, value: dict) -> "PolyMap":
        return cls(int(value["order"]), tuple(value["centre"]), float(value["scale"]), np.asarray(value["coef_x"]),
                   np.asarray(value["coef_y"]), float(value.get("rms", float("nan"))), int(value.get("matches", 0)))


def match_points(source: np.ndarray, target: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one nearest neighbours within tolerance: indices into source, target."""
    if not len(source) or not len(target):
        return np.zeros(0, int), np.zeros(0, int)
    distance, index = cKDTree(target).query(source, distance_upper_bound=tolerance)
    hit = np.isfinite(distance)
    source_index, target_index, distance = np.nonzero(hit)[0], index[hit], distance[hit]
    order = np.argsort(distance)
    _, first = np.unique(target_index[order], return_index=True)
    chosen = order[first]
    return source_index[chosen], target_index[chosen]


def refine_map(initial, source_xy: np.ndarray, target_xy: np.ndarray, *, order: int = 2,
               tolerances=(6.0, 3.0, 1.5, 1.0)) -> PolyMap:
    """Fit target -> source pixel map by iterative star matching.

    ``initial`` maps target (grid) coordinates to source (frame) coordinates
    and only needs to be good to within the first tolerance.
    """
    mapping = initial
    for tolerance in tolerances:
        predicted = np.column_stack(mapping(target_xy[:, 0], target_xy[:, 1]))
        target_index, source_index = match_points(predicted, source_xy, tolerance)
        fit_order = order if len(target_index) >= 40 else 1
        mapping = PolyMap.fit(target_xy[target_index], source_xy[source_index], fit_order)
    return mapping


def resample(images: dict[str, tuple[np.ndarray, int]], mapping, out_shape: tuple[int, int],
             chunk: int = 256) -> dict[str, np.ndarray]:
    """Resample several same-shape images through one grid -> input map.

    Each entry is (array, spline order). Order 3 uses an interpolating cubic
    spline (prefiltered once); NaNs must be filled beforehand and supplied as
    a separate float mask resampled with order 1. Pixels that map outside the
    input become NaN.
    """
    shape = next(iter(images.values()))[0].shape
    coefficients = {}
    for name, (array, order) in images.items():
        array = np.asarray(array, dtype=np.float32)
        coefficients[name] = (ndimage.spline_filter(array, order=order, output=np.float32) if order > 1 else array, order)
    outputs = {name: np.full(out_shape, np.nan, dtype=np.float32) for name in images}
    xs = np.arange(out_shape[1], dtype=np.float64)
    for start in range(0, out_shape[0], chunk):
        stop = min(out_shape[0], start + chunk)
        yy, xx = np.meshgrid(np.arange(start, stop, dtype=np.float64), xs, indexing="ij")
        fx, fy = mapping(xx, yy)
        inside = (fx >= 0) & (fx <= shape[1] - 1) & (fy >= 0) & (fy <= shape[0] - 1)
        if not inside.any():
            continue
        coordinates = np.array([fy[inside], fx[inside]])
        for name, (coefficient, order) in coefficients.items():
            values = ndimage.map_coordinates(coefficient, coordinates, order=order, prefilter=False, mode="nearest")
            block = outputs[name][start:stop]
            block[inside] = values
    return outputs


def footprint_bbox(valid: np.ndarray, pad: int = 0) -> tuple[slice, slice] | None:
    rows, columns = np.nonzero(valid.any(axis=1))[0], np.nonzero(valid.any(axis=0))[0]
    if not rows.size:
        return None
    return (slice(max(0, rows[0] - pad), min(valid.shape[0], rows[-1] + 1 + pad)),
            slice(max(0, columns[0] - pad), min(valid.shape[1], columns[-1] + 1 + pad)))


# ------------------------------------------------------- PSF-matching kernels

def kernel_basis(match_sigma: float, half: int, degrees=(6, 4, 2)) -> list[tuple[np.ndarray, np.ndarray]]:
    """Separable Alard-Lupton basis: Gaussians times polynomials."""
    sigmas = [max(0.5, match_sigma * factor) for factor in (0.5, 1.0, 2.0)]
    x = np.arange(-half, half + 1, dtype=np.float64)
    basis = []
    for sigma, degree in zip(sigmas, degrees):
        gauss = np.exp(-x ** 2 / (2 * sigma ** 2))
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                kx, ky = x ** i * gauss, x ** j * gauss
                norm = np.abs(np.outer(ky, kx)).sum()
                basis.append((kx / math.sqrt(norm), ky / math.sqrt(norm)))
    return basis


@dataclass
class KernelSolution:
    kernel: np.ndarray
    background: float
    stamps: int
    chi2: float
    scale: float


def _stamps(image, centres, half):
    height, width = image.shape
    cuts, kept = [], []
    for index, (x, y) in enumerate(centres):
        ix, iy = int(round(x)), int(round(y))
        if half <= ix < width - half and half <= iy < height - half:
            cut = image[iy - half:iy + half + 1, ix - half:ix + half + 1]
            if np.isfinite(cut).all():
                cuts.append(cut)
                kept.append(index)
    return (np.array(cuts, dtype=np.float64) if cuts else np.zeros((0, 2 * half + 1, 2 * half + 1))), np.array(kept, int)


def fit_kernel(convolved: np.ndarray, target: np.ndarray, variance: np.ndarray, centres: np.ndarray,
               basis, half: int, stamp_half: int) -> KernelSolution | None:
    """Least-squares kernel with target ~ kernel * convolved + background."""
    source, kept_source = _stamps(convolved, centres, stamp_half + half)
    goal, kept_goal = _stamps(target, centres, stamp_half)
    noise, kept_noise = _stamps(variance, centres, stamp_half)
    common = np.intersect1d(np.intersect1d(kept_source, kept_goal), kept_noise)
    if common.size < 6:
        return None
    source = source[np.searchsorted(kept_source, common)]
    goal = goal[np.searchsorted(kept_goal, common)]
    noise = np.maximum(noise[np.searchsorted(kept_noise, common)], 1e-12)
    columns = []
    for kx, ky in basis:
        image = ndimage.convolve1d(ndimage.convolve1d(source, kx, axis=2, mode="constant"), ky, axis=1, mode="constant")
        columns.append(image[:, half:-half, half:-half] if half else image)
    columns.append(np.ones_like(goal))
    design = np.stack([c.reshape(len(common), -1) for c in columns], axis=-1)  # (stamps, pixels, terms)
    weight = 1.0 / noise.reshape(len(common), -1)
    values = goal.reshape(len(common), -1)
    keep = np.ones(len(common), bool)
    for _ in range(3):
        a = design[keep].reshape(-1, design.shape[-1])
        w = weight[keep].reshape(-1)
        b = values[keep].reshape(-1)
        normal = a.T @ (a * w[:, None])
        normal[np.diag_indices_from(normal)] *= 1 + 1e-9
        try:
            coefficients = np.linalg.solve(normal, a.T @ (b * w))
        except np.linalg.LinAlgError:
            return None
        residual = (values - design @ coefficients) ** 2 * weight
        chi2 = residual.mean(axis=1)
        limit = max(3.0 * np.median(chi2[keep]), 2.0)
        new_keep = chi2 < limit
        if new_keep.sum() < 6 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    kernel = sum(c * np.outer(ky, kx) for c, (kx, ky) in zip(coefficients[:-1], basis))
    return KernelSolution(kernel.astype(np.float32), float(coefficients[-1]), int(keep.sum()),
                          float(np.median(chi2[keep])), float(kernel.sum()))


def _hat_weights(size: int, centres: np.ndarray) -> np.ndarray:
    """(len(centres), size) piecewise-linear partition of unity."""
    position = np.arange(size, dtype=np.float64)
    if len(centres) == 1:
        return np.ones((1, size))
    weights = np.zeros((len(centres), size))
    for i, centre in enumerate(centres):
        left = centres[i - 1] if i else -np.inf
        right = centres[i + 1] if i + 1 < len(centres) else np.inf
        rising = np.clip((position - left) / (centre - left), 0, 1) if np.isfinite(left) else (position <= centre).astype(float)
        falling = np.clip((right - position) / (right - centre), 0, 1) if np.isfinite(right) else (position >= centre).astype(float)
        weights[i] = np.where(position <= centre, rising, falling)
    return weights / weights.sum(axis=0, keepdims=True)


@dataclass
class Subtraction:
    difference: np.ndarray
    variance: np.ndarray
    model: np.ndarray            # the convolved image (reference, or science)
    model_variance: np.ndarray
    background: float            # fitted differential background
    convolver: "TileConvolver"
    kernels: list
    tiles: tuple[int, int]
    direction: str               # "reference" (reference convolved) or "science"
    psf_fwhm: float              # PSF FWHM of the difference image
    stamps: int
    chi2: float
    scale: float                 # median kernel sum
    half: int = 0

    def frame_difference(self, image: np.ndarray, variance: np.ndarray, reference: np.ndarray,
                         reference_variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Subtract one exposure of the stack with the stack's kernel."""
        if self.direction == "reference":
            difference = image - self.model - self.background
            var = variance + self.model_variance
        else:
            difference = self.convolver(image) - reference + self.background
            var = self.convolver(variance, square=True) + reference_variance
        invalid = ~np.isfinite(self.difference) | ~np.isfinite(difference) | ~np.isfinite(var)
        difference = np.where(invalid, np.nan, difference).astype(np.float32)
        sky, _ = background(difference, tile=96)
        return (difference - sky).astype(np.float32), np.where(invalid, np.nan, var).astype(np.float32)


class TileConvolver:
    """Apply per-tile kernels blended by bilinear weights between tile centres."""

    def __init__(self, shape, kernels: list[list[np.ndarray]], y_centres, x_centres):
        self.shape, self.kernels = shape, kernels
        self.wy = _hat_weights(shape[0], np.asarray(y_centres, float))
        self.wx = _hat_weights(shape[1], np.asarray(x_centres, float))

    def __call__(self, image: np.ndarray, square: bool = False) -> np.ndarray:
        result = np.zeros(self.shape, dtype=np.float32)
        filled = np.nan_to_num(image, nan=0.0).astype(np.float32)
        for i, row in enumerate(self.kernels):
            rows = np.nonzero(self.wy[i] > 0)[0]
            for j, kernel in enumerate(row):
                columns = np.nonzero(self.wx[j] > 0)[0]
                half = kernel.shape[0] // 2
                y0, y1 = max(0, rows[0] - half), min(self.shape[0], rows[-1] + 1 + half)
                x0, x1 = max(0, columns[0] - half), min(self.shape[1], columns[-1] + 1 + half)
                k = kernel ** 2 if square else kernel
                block = oaconvolve(filled[y0:y1, x0:x1], k, mode="same")
                ys, xs = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
                block = block[rows[0] - y0:rows[-1] + 1 - y0, columns[0] - x0:columns[-1] + 1 - x0]
                result[ys, xs] += (self.wy[i, ys][:, None] * self.wx[j, xs][None, :] * block).astype(np.float32)
        return result


def subtract(science: np.ndarray, science_var: np.ndarray, reference: np.ndarray, reference_var: np.ndarray,
             stars_xy: np.ndarray, science_fwhm: float, reference_fwhm: float, *, tile: int = 1400,
             log=lambda _: None) -> Subtraction | None:
    """PSF-matched difference science - reference in the reference flux scale.

    The image with the narrower PSF is convolved; the difference is always
    science minus reference, so brightening is positive.
    """
    convolve_reference = reference_fwhm <= science_fwhm * 1.02
    if convolve_reference:
        source, source_var, target, target_var = reference, reference_var, science, science_var
        broad, narrow = science_fwhm, reference_fwhm
    else:
        source, source_var, target, target_var = science, science_var, reference, reference_var
        broad, narrow = reference_fwhm, science_fwhm
    match_sigma = math.sqrt(max(broad ** 2 - narrow ** 2, (0.6 * broad) ** 2 * 0.25)) * FWHM_TO_SIGMA
    half = int(min(15, max(6, math.ceil(3.5 * max(match_sigma * 2, 1.0)))))
    stamp_half = int(min(20, max(8, math.ceil(2.0 * broad))))
    basis = kernel_basis(match_sigma, half)
    height, width = science.shape
    valid = np.isfinite(science) & np.isfinite(reference)
    rows = max(1, int(round(height / tile)))
    columns = max(1, int(round(width / tile)))
    y_centres = (np.arange(rows) + 0.5) * height / rows
    x_centres = (np.arange(columns) + 0.5) * width / columns
    global_fit = fit_kernel(source, target, target_var, stars_xy, basis, half, stamp_half)
    if global_fit is None:
        log("subtraction: too few clean star stamps to fit a PSF-matching kernel")
        return None
    kernels, stamps, chi2 = [], 0, []
    for i in range(rows):
        row = []
        for j in range(columns):
            inside = ((np.abs(stars_xy[:, 1] - y_centres[i]) < 0.75 * height / rows) &
                      (np.abs(stars_xy[:, 0] - x_centres[j]) < 0.75 * width / columns))
            local = fit_kernel(source, target, target_var, stars_xy[inside], basis, half, stamp_half) if inside.sum() >= 25 else None
            if local is None or local.stamps < 15 or not 0.5 < local.scale / global_fit.scale < 2.0:
                local = global_fit
            row.append(local.kernel)
            stamps += local.stamps
            chi2.append(local.chi2)
        kernels.append(row)
    convolver = TileConvolver(science.shape, kernels, y_centres, x_centres)
    model = convolver(source)
    model_var = convolver(source_var, square=True)
    invalid = ndimage.maximum_filter((~valid).astype(np.uint8), size=2 * half + 1) > 0
    if convolve_reference:
        difference = science - model - global_fit.background
        variance = science_var + model_var
    else:
        difference = model - reference + global_fit.background
        variance = model_var + reference_var
    difference = np.where(invalid, np.nan, difference).astype(np.float32)
    variance = np.where(invalid, np.nan, variance).astype(np.float32)
    # Residual sky from imperfect background matching.
    sky, _ = background(difference, tile=96)
    difference -= sky
    scales = [float(k.sum()) for row in kernels for k in row]
    log(f"subtraction: convolved {'reference' if convolve_reference else 'science'}; {rows}x{columns} kernel tile(s), "
        f"half-width {half} px; {global_fit.stamps} global stamps, chi2/pixel {global_fit.chi2:.2f}; "
        f"kernel sum {np.median(scales):.4f}")
    return Subtraction(difference, variance, model.astype(np.float32), model_var.astype(np.float32),
                       global_fit.background, convolver, kernels, (rows, columns),
                       "reference" if convolve_reference else "science", float(broad),
                       global_fit.stamps, float(np.median(chi2)), float(np.median(scales)), half)


# ---------------------------------------------------- detection and photometry

def score_image(difference: np.ndarray, variance: np.ndarray, fwhm: float, *, tile: int = 128,
                normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """PSF matched-filter significance and the empirical noise correction map."""
    sigma = max(fwhm * FWHM_TO_SIGMA, 0.6)
    valid = np.isfinite(difference) & np.isfinite(variance) & (variance > 0)
    d = np.where(valid, difference, 0.0).astype(np.float32)
    v = np.where(valid, variance, 0.0).astype(np.float32)
    numerator = ndimage.gaussian_filter(d, sigma)
    denominator = ndimage.gaussian_filter(v, sigma / math.sqrt(2)) / (4 * math.pi * sigma ** 2)
    coverage = ndimage.gaussian_filter(valid.astype(np.float32), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = numerator / np.sqrt(denominator)
    score[(coverage < 0.98) | ~np.isfinite(score)] = np.nan
    correction = np.ones_like(score)
    if normalize:
        # A correct noise model gives a unit-variance score; the measured
        # spread corrects residual-dominated regions upward and a mildly
        # conservative variance model downward (never below 0.8).
        quiet = np.where(np.abs(score) < 6, score, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            height, width = quiet.shape
            rows, columns = -(-height // tile), -(-width // tile)
            padded = np.full((rows * tile, columns * tile), np.nan, np.float32)
            padded[:height, :width] = quiet
            cells = padded.reshape(rows, tile, columns, tile).transpose(0, 2, 1, 3).reshape(rows, columns, -1)
            spread = 1.4826 * np.nanmedian(np.abs(cells - np.nanmedian(cells, axis=-1)[..., None]), axis=-1)
            counts = np.isfinite(cells).sum(axis=-1)
        spread[(counts < 0.2 * tile * tile) | ~np.isfinite(spread)] = np.nan
        fill = np.nanmedian(spread) if np.isfinite(spread).any() else 1.0
        spread = np.where(np.isfinite(spread), spread, fill)
        if min(rows, columns) >= 3:
            spread = ndimage.median_filter(spread, size=3, mode="nearest")
        wy = _interpolation_matrix(height, rows, tile)
        wx = _interpolation_matrix(width, columns, tile)
        correction = np.clip((wy @ spread.astype(np.float32)) @ wx.T, 0.8, None).astype(np.float32)
        score = score / correction
    return score.astype(np.float32), correction.astype(np.float32)


def find_peaks(score: np.ndarray, threshold: float, *, fwhm: float, border: int = 10,
               exclude: np.ndarray | None = None, limit: int = 2000) -> np.ndarray:
    """Sub-pixel (x, y, peak) of local score maxima above threshold."""
    filled = np.nan_to_num(score, nan=-np.inf)
    size = max(5, int(round(2 * fwhm)) | 1)
    peaks = (filled == ndimage.maximum_filter(filled, size=size)) & (filled >= threshold)
    peaks[:border] = peaks[-border:] = False
    peaks[:, :border] = peaks[:, -border:] = False
    if exclude is not None:
        peaks &= ~exclude
    ys, xs = np.nonzero(peaks)
    order = np.argsort(filled[ys, xs])[::-1][:limit]
    ys, xs = ys[order], xs[order]
    result = []
    for y, x in zip(ys, xs):
        cut = filled[y - 1:y + 2, x - 1:x + 2]
        if not np.isfinite(cut).all():
            result.append((float(x), float(y), float(filled[y, x])))
            continue
        dx = 0.5 * (cut[1, 0] - cut[1, 2]) / (cut[1, 0] - 2 * cut[1, 1] + cut[1, 2]) if (cut[1, 0] - 2 * cut[1, 1] + cut[1, 2]) else 0
        dy = 0.5 * (cut[0, 1] - cut[2, 1]) / (cut[0, 1] - 2 * cut[1, 1] + cut[2, 1]) if (cut[0, 1] - 2 * cut[1, 1] + cut[2, 1]) else 0
        result.append((float(x + np.clip(dx, -0.5, 0.5)), float(y + np.clip(dy, -0.5, 0.5)), float(filled[y, x])))
    return np.array(result).reshape(-1, 3)


@dataclass
class PsfFlux:
    flux: float
    error: float
    background: float
    chi2: float
    pixels: int

    @property
    def snr(self) -> float:
        return self.flux / self.error if self.error and np.isfinite(self.error) and self.error > 0 else float("nan")


def psf_flux(image: np.ndarray, variance: np.ndarray, x: float, y: float, fwhm: float,
             radius: float | None = None, correction: float = 1.0) -> PsfFlux | None:
    """Forced Gaussian-PSF flux with a local constant background."""
    sigma = max(fwhm * FWHM_TO_SIGMA, 0.5)
    radius = radius or max(3.0, 1.6 * fwhm)
    half = int(math.ceil(radius)) + 1
    ix, iy = int(round(x)), int(round(y))
    height, width = image.shape
    if not (half <= ix < width - half and half <= iy < height - half):
        return None
    cut = image[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
    var = variance[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
    yy, xx = np.mgrid[iy - half:iy + half + 1, ix - half:ix + half + 1]
    distance2 = (xx - x) ** 2 + (yy - y) ** 2
    use = (distance2 <= radius ** 2) & np.isfinite(cut) & np.isfinite(var) & (var > 0)
    if use.sum() < 0.8 * math.pi * radius ** 2:
        return None
    psf = np.exp(-distance2 / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
    weight = 1.0 / var[use]
    design = np.column_stack([psf[use], np.ones(use.sum())])
    normal = design.T @ (design * weight[:, None])
    try:
        covariance = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return None
    coefficients = covariance @ (design.T @ (cut[use] * weight))
    residual = cut[use] - design @ coefficients
    chi2 = float(np.sum(residual ** 2 * weight) / max(1, use.sum() - 2))
    return PsfFlux(float(coefficients[0]), float(math.sqrt(covariance[0, 0])) * correction,
                   float(coefficients[1]), chi2, int(use.sum()))


def local_shape(difference: np.ndarray, x: float, y: float, fwhm: float) -> dict:
    """Dipole fraction and second-moment FWHM of a difference-image source."""
    half = int(math.ceil(2.0 * fwhm)) + 1
    ix, iy = int(round(x)), int(round(y))
    height, width = difference.shape
    if not (half <= ix < width - half and half <= iy < height - half):
        return dict(negative_fraction=float("nan"), fwhm=float("nan"))
    cut = np.nan_to_num(difference[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    inside = np.hypot(xx - (x - ix), yy - (y - iy)) <= 1.5 * fwhm
    positive = cut[inside & (cut > 0)].sum()
    negative = -cut[inside & (cut < 0)].sum()
    weights = np.clip(cut, 0, None) * inside
    total = weights.sum()
    if total <= 0:
        return dict(negative_fraction=float("nan"), fwhm=float("nan"))
    cx, cy = (weights * xx).sum() / total, (weights * yy).sum() / total
    second = (weights * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / total
    return dict(negative_fraction=float(negative / max(positive, 1e-12)), fwhm=float(2.3548 * math.sqrt(second / 2)))


def gaussian_stamp(shape: tuple[int, int], x: float, y: float, flux: float, fwhm: float) -> tuple[slice, slice, np.ndarray]:
    """A Gaussian source for injection tests: (rows, columns, values)."""
    sigma = fwhm * FWHM_TO_SIGMA
    half = int(math.ceil(4 * sigma)) + 1
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(0, iy - half), min(shape[0], iy + half + 1)
    x0, x1 = max(0, ix - half), min(shape[1], ix + half + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    values = flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
    return slice(y0, y1), slice(x0, x1), values.astype(np.float32)
