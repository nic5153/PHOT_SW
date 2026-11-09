from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares


MOFFAT_BETA = 3.5


def moffat_2d(
    coordinates: tuple[np.ndarray, np.ndarray],
    amplitude: float,
    x0: float,
    y0: float,
    alpha_x: float,
    alpha_y: float,
    theta: float,
    background: float,
    beta: float = MOFFAT_BETA,
) -> np.ndarray:
    x, y = coordinates
    cosine = np.cos(theta)
    sine = np.sin(theta)
    dx = x - x0
    dy = y - y0
    rotated_x = cosine * dx + sine * dy
    rotated_y = -sine * dx + cosine * dy
    core = 1.0 + (rotated_x / alpha_x) ** 2 + (rotated_y / alpha_y) ** 2
    return background + amplitude * core ** (-beta)


@dataclass(frozen=True)
class PsfFit:
    amplitude: float
    x0: float
    y0: float
    alpha_x: float
    alpha_y: float
    theta: float
    background: float
    beta: float
    residual_rms: float

    @property
    def flux(self) -> float:
        return float(
            self.amplitude
            * np.pi
            * self.alpha_x
            * self.alpha_y
            / (self.beta - 1.0)
        )

    @property
    def fwhm(self) -> float:
        scale = 2.0 * np.sqrt(2.0 ** (1.0 / self.beta) - 1.0)
        return float(scale * np.sqrt(self.alpha_x * self.alpha_y))

    def model(self, shape: tuple[int, int]) -> np.ndarray:
        yy, xx = np.indices(shape)
        return moffat_2d(
            (xx, yy),
            self.amplitude,
            self.x0,
            self.y0,
            self.alpha_x,
            self.alpha_y,
            self.theta,
            self.background,
            self.beta,
        )


@dataclass(frozen=True)
class PsfShape:
    """A frame's PSF, shared by every star in the frame.

    An elliptical Moffat, optionally plus an empirical correction table
    (DAOPHOT-style) holding what the Moffat misses: coma, tracking or
    collimation asymmetry. The table is per unit Moffat amplitude, centred
    on the star, on a pixel grid of odd size.
    """
    alpha_x: float
    alpha_y: float
    theta: float
    beta: float = MOFFAT_BETA
    stars: int = 0
    residual: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def fwhm(self) -> float:
        return float(2.0 * np.sqrt(2.0 ** (1.0 / self.beta) - 1.0) * np.sqrt(self.alpha_x * self.alpha_y))

    @property
    def flux_per_amplitude(self) -> float:
        moffat = np.pi * self.alpha_x * self.alpha_y / (self.beta - 1.0)
        return float(moffat + (np.sum(self.residual) if self.residual is not None else 0.0))

    def unit(self, x: np.ndarray, y: np.ndarray, x0: float, y0: float) -> np.ndarray:
        """The PSF with unit Moffat amplitude centred at (x0, y0), at pixels (x, y)."""
        values = moffat_2d((x, y), 1.0, x0, y0, self.alpha_x, self.alpha_y, self.theta, 0.0, self.beta)
        if self.residual is not None:
            half = self.residual.shape[0] // 2
            values = values + ndimage.map_coordinates(
                self.residual, [np.asarray(y, float) - y0 + half, np.asarray(x, float) - x0 + half],
                order=3, mode="constant", cval=0.0)
        return values


def frame_psf_shape(fits: list[PsfFit]) -> PsfShape | None:
    """Median Moffat shape of well-fitted, isolated stars (theta averaged as an axis)."""
    usable = [f for f in fits if f is not None and np.isfinite([f.alpha_x, f.alpha_y, f.theta]).all()]
    if not usable:
        return None
    alpha_x = float(np.median([max(f.alpha_x, f.alpha_y) for f in usable]))
    alpha_y = float(np.median([min(f.alpha_x, f.alpha_y) for f in usable]))
    # Orientation of the major axis; 2*theta makes it a headless direction.
    angles = [f.theta if f.alpha_x >= f.alpha_y else f.theta + np.pi / 2 for f in usable]
    weights = [max(f.alpha_x, f.alpha_y) / max(min(f.alpha_x, f.alpha_y), 1e-6) - 1.0 for f in usable]
    weights = np.asarray(weights) + 1e-3
    theta = float(0.5 * np.arctan2(np.sum(weights * np.sin(2 * np.asarray(angles))), np.sum(weights * np.cos(2 * np.asarray(angles)))))
    return PsfShape(alpha_x, alpha_y, theta, MOFFAT_BETA, len(usable))


@dataclass(frozen=True)
class GroupFit:
    """Simultaneous PSF fit of a star and its neighbours (the first is the star)."""
    positions: np.ndarray  # (n, 2) fitted x, y
    fluxes: np.ndarray
    errors: np.ndarray
    sky: float
    reduced_chi2: float
    residual: np.ndarray  # data - model over the fit box (NaN where data is not finite)
    origin: tuple[int, int]  # (x0, y0) of the residual box

    @property
    def snr(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.errors > 0, self.fluxes / self.errors, np.nan)


def _unit_psf(x, y, positions, shape: PsfShape) -> np.ndarray:
    return np.column_stack([shape.unit(x, y, px, py) for px, py in positions])


def empirical_psf(
    data: np.ndarray,
    positions,
    shape: PsfShape,
    *,
    half: int | None = None,
    iterations: int = 2,
    min_stars: int = 5,
) -> PsfShape:
    """Add the correction table that makes ``shape`` match isolated stars.

    Each star is fitted (position, amplitude, sky) with the current model;
    its data, resampled so the star sits exactly on the grid centre and
    divided by its amplitude, minus the unit Moffat gives one estimate of
    the table. The median over stars resists a faint neighbour in any one
    stamp. A second pass refits with the corrected model, since an
    asymmetric PSF also moves the fitted centre. Fewer than ``min_stars``
    usable stars leave the shape unchanged.
    """
    half = half or int(np.ceil(2.0 * shape.fwhm))
    grid = np.arange(-half, half + 1, dtype=np.float64)
    gy, gx = np.meshgrid(grid, grid, indexing="ij")
    moffat = moffat_2d((gx, gy), 1.0, 0.0, 0.0, shape.alpha_x, shape.alpha_y, shape.theta, 0.0, shape.beta)
    current = replace(shape, residual=None)
    for _ in range(iterations):
        estimates = []
        for x, y in positions:
            fit = fit_group(data, [(x, y)], current, radius=half, move=1.5)
            if fit is None or not np.isfinite(fit.snr[0]) or fit.snr[0] < 30:
                continue
            fx, fy = fit.positions[0]
            amplitude = fit.fluxes[0] / current.flux_per_amplitude
            ix, iy, pad = int(round(fx)), int(round(fy)), half + 3
            if not (pad <= ix < data.shape[1] - pad and pad <= iy < data.shape[0] - pad) or amplitude <= 0:
                continue
            stamp = np.asarray(data[iy - pad:iy + pad + 1, ix - pad:ix + pad + 1], np.float64)
            if not np.isfinite(stamp).all():
                continue
            sampled = ndimage.map_coordinates(stamp, [gy + fy - iy + pad, gx + fx - ix + pad], order=3)
            estimates.append((sampled - fit.sky) / amplitude - moffat)
        if len(estimates) < min_stars:
            return shape
        table = np.median(estimates, axis=0)
        # Taper to zero at the edge so the table does not end in a step.
        radius = np.hypot(gx, gy)
        table *= np.clip((half + 0.5 - radius) / 2.0, 0.0, 1.0)
        current = replace(shape, residual=table, stars=len(estimates))
    return current


def fit_group(
    data: np.ndarray,
    positions,
    shape: PsfShape,
    *,
    radius: float,
    variance=None,
    move: float = 0.0,
    free: list[bool] | None = None,
    common_shift: bool = False,
) -> GroupFit | None:
    """PSF photometry of overlapping stars that share one PSF shape.

    Amplitudes and a constant sky are linear and solved exactly over the
    pixels within ``radius`` of any star; when ``move`` > 0 the positions
    are refined as well (each ``free`` star independently by up to ``move``
    pixels, or all together when ``common_shift``). ``variance`` (a per-pixel
    array, or a function of the data in the fit box) weights the fit and
    sets the errors, which are inflated by the reduced chi-square when the
    model does not describe the data; without it the residual scatter sets
    them.
    """
    start = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    count = len(start)
    free = [True] * count if free is None else list(free)
    margin = int(np.ceil(radius + move)) + 1
    x0 = max(0, int(np.floor(start[:, 0].min())) - margin)
    x1 = min(data.shape[1], int(np.ceil(start[:, 0].max())) + margin + 1)
    y0 = max(0, int(np.floor(start[:, 1].min())) - margin)
    y1 = min(data.shape[0], int(np.ceil(start[:, 1].max())) + margin + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    stamp = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    use = np.isfinite(stamp)
    if variance is not None:
        box = variance(stamp) if callable(variance) else variance[y0:y1, x0:x1]
        box_variance = np.asarray(box, dtype=np.float64)
        use &= np.isfinite(box_variance) & (box_variance > 0)
    use &= np.any([np.hypot(xx - x, yy - y) <= radius for x, y in start], axis=0)
    if use.sum() < count + 10:
        return None
    px, py, values = xx[use].astype(np.float64), yy[use].astype(np.float64), stamp[use]
    weights = 1.0 / np.sqrt(box_variance[use]) if variance is not None else np.ones(values.size)
    moving = [index for index in range(count) if free[index]]

    def placed(parameters):
        if not parameters.size:
            return start
        if common_shift:
            return start + parameters
        result = start.copy()
        result[moving] += parameters.reshape(-1, 2)
        return result

    def solve(where):
        design = np.column_stack([_unit_psf(px, py, where, shape), np.ones(values.size)])
        coefficients, *_ = np.linalg.lstsq(design * weights[:, None], values * weights, rcond=None)
        return design, coefficients

    parameters = np.zeros(0)
    size = 2 if common_shift else 2 * len(moving)
    if move > 0 and size:
        def residuals(trial):
            design, coefficients = solve(placed(trial))
            return (values - design @ coefficients) * weights
        try:
            parameters = least_squares(residuals, np.zeros(size), bounds=(-move, move), max_nfev=200).x
        except (ValueError, np.linalg.LinAlgError):
            parameters = np.zeros(0)
    where = placed(parameters)
    try:
        design, coefficients = solve(where)
        weighted = design * weights[:, None]
        covariance = np.linalg.inv(weighted.T @ weighted)
    except np.linalg.LinAlgError:
        return None
    residual = values - design @ coefficients
    dof = max(1, values.size - design.shape[1] - size)
    reduced_chi2 = float(np.sum((residual * weights) ** 2) / dof)
    covariance *= max(reduced_chi2, 1.0) if variance is not None else reduced_chi2
    scale = shape.flux_per_amplitude
    model = _unit_psf(xx.ravel().astype(np.float64), yy.ravel().astype(np.float64), where, shape) @ coefficients[:count]
    box_residual = stamp - model.reshape(stamp.shape) - coefficients[count]
    return GroupFit(
        positions=where,
        fluxes=coefficients[:count] * scale,
        errors=np.sqrt(np.clip(np.diag(covariance)[:count], 0, None)) * scale,
        sky=float(coefficients[count]),
        reduced_chi2=reduced_chi2,
        residual=box_residual,
        origin=(x0, y0),
    )


def find_blend(
    data: np.ndarray,
    x: float,
    y: float,
    shape: PsfShape,
    *,
    noise: float,
    hints=(),
    radius: float | None = None,
    threshold: float = 5.0,
    min_ratio: float = 0.01,
    max_neighbours: int = 6,
) -> tuple[tuple[float, float], list[tuple[float, float]], list[float]]:
    """A star's refined position plus the neighbours that share its light.

    Starts from detected ``hints`` near the star, then repeatedly fits the
    group and adds the most significant point source left in the PSF-matched
    residual (DAOPHOT-style), so a companion merged with the star in the
    detection pass is still found. A peak must reach ``threshold`` sigma and
    5% of the nearby stars' own significance (so PSF-shape mismatch around a
    bright star is not taken for a companion). Neighbours fainter than
    ``min_ratio`` of the star are dropped. A star too faint to centre keeps
    its given position. Returns ((x, y), neighbour positions, flux ratios).
    """
    fwhm = shape.fwhm
    radius = radius or max(2.0 * fwhm, 6.0)
    reach = radius + 1.5 * fwhm
    positions = [(float(x), float(y))]
    # Hints are (x, y) or (x, y, flux). Detected stars further out than
    # ``reach`` still shine into the fit region; give them their detected
    # positions, or the residual search would model their wing as a star at
    # the region's edge. Those are ranked by the light they put into it.
    def spill(hint):
        distance = np.hypot(hint[0] - x, hint[1] - y)
        flux = hint[2] if len(hint) > 2 else 1.0
        edge = max(distance - radius, 0.0)
        return flux * float(moffat_2d((edge, 0.0), 1.0, 0.0, 0.0, fwhm, fwhm, 0.0, 0.0, shape.beta))

    hints = [tuple(map(float, hint)) for hint in hints]
    inner = sorted((h for h in hints if np.hypot(h[0] - x, h[1] - y) <= reach),
                   key=lambda h: np.hypot(h[0] - x, h[1] - y))
    outer = sorted((h for h in hints if reach < np.hypot(h[0] - x, h[1] - y) <= radius + 3.0 * fwhm),
                   key=spill, reverse=True)
    for hint in inner + outer:
        if all(np.hypot(hint[0] - qx, hint[1] - qy) > 0.75 * fwhm for qx, qy in positions):
            positions.append(hint[:2])
    positions = positions[:max_neighbours + 1]
    first = fit_group(data, positions[:1], shape, radius=radius)
    star_free = first is not None and np.isfinite(first.snr[0]) and first.snr[0] >= 10
    half = int(np.ceil(1.5 * fwhm))
    ky, kx = np.mgrid[-half:half + 1, -half:half + 1]
    kernel = shape.unit(kx.astype(np.float64), ky.astype(np.float64), 0.0, 0.0)
    kernel_norm = float(np.sqrt(np.sum(kernel ** 2)))
    fit = None
    while True:
        free = [star_free] + [True] * (len(positions) - 1)
        fit = fit_group(data, positions, shape, radius=radius, move=1.5, free=free)
        if fit is None or len(positions) > max_neighbours:
            break
        filled = np.where(np.isfinite(fit.residual), fit.residual, 0.0)
        score = ndimage.correlate(filled, kernel, mode="constant") / (max(noise, 1e-12) * kernel_norm)
        gy, gx = np.mgrid[0:score.shape[0], 0:score.shape[1]]
        gx, gy = gx + fit.origin[0], gy + fit.origin[1]
        allowed = np.hypot(gx - fit.positions[0, 0], gy - fit.positions[0, 1]) <= reach
        snr = np.nan_to_num(fit.snr, nan=0.0)
        for (qx, qy), significance in zip(fit.positions, snr):
            distance = np.hypot(gx - qx, gy - qy)
            allowed &= distance > 0.75 * fwhm
            score = np.where(distance <= 2.0 * fwhm, np.where(score >= 0.05 * significance, score, 0.0), score)
        score = np.where(allowed, score, 0.0)
        peak = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[peak] < threshold:
            break
        positions = [tuple(p) for p in fit.positions] + [(float(gx[peak]), float(gy[peak]))]
    if fit is None:
        return (float(x), float(y)), [], []
    star_flux = fit.fluxes[0]
    neighbours, ratios = [], []
    for (nx, ny), flux in zip(fit.positions[1:], fit.fluxes[1:]):
        ratio = flux / star_flux if star_flux > 0 else np.inf
        if np.isfinite(flux) and flux > 0 and ratio >= min_ratio:
            neighbours.append((float(nx), float(ny)))
            ratios.append(float(ratio))
    return (float(fit.positions[0, 0]), float(fit.positions[0, 1])), neighbours, ratios


def fit_moffat_stamp(
    stamp: np.ndarray,
    expected_x: float,
    expected_y: float,
    *,
    center_tolerance: float = 2.5,
    background_hint: float | None = None,
) -> PsfFit | None:
    image = np.asarray(stamp, dtype=np.float64)
    if image.ndim != 2 or image.size < 25:
        return None
    yy, xx = np.indices(image.shape)
    finite = np.isfinite(image)
    if np.count_nonzero(finite) < 25:
        return None
    radius = np.hypot(xx - expected_x, yy - expected_y)
    outer = image[finite & (radius >= 0.72 * float(np.max(radius)))]
    stamp_background = (
        float(np.median(outer)) if outer.size else float(np.median(image[finite]))
    )
    background = (
        float(background_hint)
        if background_hint is not None and np.isfinite(background_hint)
        else stamp_background
    )
    centered_outer = outer - np.median(outer) if outer.size else image[finite] - background
    noise = max(float(1.4826 * np.median(np.abs(centered_outer))), 1.0)
    amplitude = max(float(np.max(image[finite]) - background), noise)
    expected_x = float(np.clip(expected_x, 0.0, image.shape[1] - 1.0))
    expected_y = float(np.clip(expected_y, 0.0, image.shape[0] - 1.0))
    lower_x = max(0.0, expected_x - center_tolerance)
    upper_x = min(image.shape[1] - 1.0, expected_x + center_tolerance)
    lower_y = max(0.0, expected_y - center_tolerance)
    upper_y = min(image.shape[0] - 1.0, expected_y + center_tolerance)
    max_alpha = max(float(min(image.shape)) * 0.8, 1.0)
    weights = np.clip(np.where(finite, image - background, 0.0), 0.0, None)
    total_weight = float(np.sum(weights))
    if total_weight > 0.0:
        moment_x = float(np.sum(xx * weights) / total_weight)
        moment_y = float(np.sum(yy * weights) / total_weight)
        dx = xx - moment_x
        dy = yy - moment_y
        covariance = np.asarray(
            [
                [np.sum(dx * dx * weights), np.sum(dx * dy * weights)],
                [np.sum(dx * dy * weights), np.sum(dy * dy * weights)],
            ],
            dtype=np.float64,
        ) / total_weight
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        major, minor = np.maximum(eigenvalues[order], 0.25)
        major_vector = eigenvectors[:, order[0]]
        theta = float(np.arctan2(major_vector[1], major_vector[0]))
        alpha_x = float(np.sqrt(2.0 * (MOFFAT_BETA - 2.0) * major))
        alpha_y = float(np.sqrt(2.0 * (MOFFAT_BETA - 2.0) * minor))
    else:
        theta = 0.0
        alpha_x = alpha_y = 0.55 * max_alpha
    initial_alpha_x = float(np.clip(alpha_x, 1.5, max_alpha))
    initial_alpha_y = float(np.clip(alpha_y, 1.5, max_alpha))
    initial = np.asarray(
        [amplitude, expected_x, expected_y, initial_alpha_x, initial_alpha_y, background]
    )
    if background_hint is None or not np.isfinite(background_hint):
        lower_background, upper_background = -np.inf, np.inf
    else:
        background_margin = max(abs(float(background_hint)) * 0.05, 5.0)
        lower_background = float(background_hint) - background_margin
        upper_background = float(background_hint) + background_margin
    lower = np.asarray([0.0, lower_x, lower_y, 0.5, 0.5, lower_background])
    upper = np.asarray([np.inf, upper_x, upper_y, max_alpha, max_alpha, upper_background])
    coordinates = (xx[finite], yy[finite])
    observed = image[finite]

    def residuals(parameters: np.ndarray) -> np.ndarray:
        amplitude, x0, y0, alpha_x, alpha_y, background = parameters
        return (
            moffat_2d(
                coordinates,
                amplitude,
                x0,
                y0,
                alpha_x,
                alpha_y,
                theta,
                background,
            )
            - observed
        )

    try:
        result = least_squares(
            residuals,
            initial,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=noise,
            max_nfev=600,
        )
        if result.status == 0 and np.all(np.isfinite(result.x)):
            # Flux/background and pixel widths have very different scales.
            # Retry a stalled fit with Jacobian scaling, retaining the same
            # model, bounds, loss and final quality checks.
            result = least_squares(
                residuals,
                result.x,
                bounds=(lower, upper),
                loss="soft_l1",
                f_scale=noise,
                x_scale="jac",
                max_nfev=600,
            )
    except (RuntimeError, ValueError, FloatingPointError):
        return None
    if not result.success or not np.all(np.isfinite(result.x)):
        return None
    fit_amplitude, x0, y0, alpha_x, alpha_y, fit_background = result.x
    aspect_ratio = max(alpha_x, alpha_y) / max(min(alpha_x, alpha_y), 1e-12)
    if fit_amplitude <= 0.0 or aspect_ratio > 4.0:
        return None
    residual_rms = float(np.sqrt(np.mean(residuals(result.x) ** 2)))
    return PsfFit(
        amplitude=float(fit_amplitude),
        x0=float(x0),
        y0=float(y0),
        alpha_x=float(alpha_x),
        alpha_y=float(alpha_y),
        theta=float(theta),
        background=float(fit_background),
        beta=MOFFAT_BETA,
        residual_rms=residual_rms,
    )
