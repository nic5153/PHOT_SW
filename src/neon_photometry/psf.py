from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
