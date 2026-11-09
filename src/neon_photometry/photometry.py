from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import StarPosition
from .native import native_core
from .psf import PsfFit, PsfShape, empirical_psf, fit_moffat_stamp, frame_psf_shape


@dataclass(frozen=True)
class StarMeasurement:
    aperture_flux: float
    psf_flux: float
    fwhm: float
    background: float
    # Pixel counts behind the aperture sum and the median sky level; the
    # flux uncertainty depends on both.
    aperture_pixels: int = 0
    sky_pixels: int = 0
    sky_sigma: float = float("nan")
    peak: float = float("nan")


@dataclass(frozen=True)
class NoiseModel:
    """Detector terms of the CCD equation, all per pixel."""

    gain: float  # electrons per ADU
    read_noise: float = 0.0  # electrons RMS
    dark_electrons: float = 0.0  # dark current accumulated during the exposure

    def pixel_variance(self, sky_adu: float) -> float:
        """Variance [ADU^2] of one background pixel: sky + dark shot noise and read noise."""
        sky_electrons = max(float(sky_adu), 0.0) * self.gain
        return (sky_electrons + self.dark_electrons + self.read_noise**2) / self.gain**2


def aperture_flux_variance(
    flux: float,
    aperture_pixels: int,
    sky_pixels: int,
    gain: float,
    pixel_variance: float,
) -> float:
    """Variance [ADU^2] of a sky-subtracted aperture sum.

    ``flux / gain`` is the source shot noise. Every aperture pixel carries
    ``pixel_variance``, and the sky level subtracted from all of them is a
    median of ``sky_pixels`` values, whose variance is pi/2 that of a mean.
    """
    n = float(aperture_pixels)
    return max(float(flux), 0.0) / gain + n * (1.0 + np.pi / 2.0 * n / sky_pixels) * pixel_variance


def aperture_flux_error(measurement: StarMeasurement, noise: NoiseModel) -> float:
    if (
        not np.isfinite(measurement.aperture_flux)
        or not np.isfinite(measurement.background)
        or measurement.aperture_pixels <= 0
        or measurement.sky_pixels <= 0
    ):
        return float("nan")
    variance = aperture_flux_variance(
        measurement.aperture_flux,
        measurement.aperture_pixels,
        measurement.sky_pixels,
        noise.gain,
        noise.pixel_variance(measurement.background),
    )
    return float(np.sqrt(max(variance, 0.0)))


def ratio_error(
    numerator: float,
    numerator_error: float,
    denominator: float,
    denominator_error: float,
) -> float:
    """1-sigma error of numerator / denominator for independent errors."""
    if not np.isfinite([numerator, numerator_error, denominator, denominator_error]).all() or denominator == 0:
        return float("nan")
    return float(np.hypot(numerator_error / denominator, numerator * denominator_error / denominator**2))


def aperture_peak(data: np.ndarray, star: StarPosition, radius: float) -> float:
    """Largest finite pixel whose centre lies inside the aperture."""
    if not np.isfinite([star.x, star.y, radius]).all():
        return float("nan")
    height, width = data.shape
    x0, x1 = max(0, int(np.floor(star.x - radius))), min(width, int(np.ceil(star.x + radius)) + 1)
    y0, y1 = max(0, int(np.floor(star.y - radius))), min(height, int(np.ceil(star.y + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return float("nan")
    cutout = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    yy, xx = np.indices(cutout.shape)
    inside = ((xx + x0 - star.x) ** 2 + (yy + y0 - star.y) ** 2 <= radius**2) & np.isfinite(cutout)
    return float(np.max(cutout[inside])) if inside.any() else float("nan")


def _aperture_statistics(
    data: np.ndarray,
    star: StarPosition,
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
) -> tuple[int, int, float, float]:
    """Aperture/annulus pixel counts, robust annulus scatter and aperture peak.

    The masks match the native aperture sum: finite pixels whose centres lie
    within the aperture radius, or between the annulus radii.
    """
    height, width = data.shape
    radius = int(np.ceil(annulus_outer))
    x_center, y_center = int(round(star.x)), int(round(star.y))
    y0, y1 = max(0, y_center - radius), min(height, y_center + radius + 1)
    x0, x1 = max(0, x_center - radius), min(width, x_center + radius + 1)
    cutout = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    yy, xx = np.indices(cutout.shape)
    distance_squared = (xx + x0 - star.x) ** 2 + (yy + y0 - star.y) ** 2
    finite = np.isfinite(cutout)
    aperture = finite & (distance_squared <= aperture_radius**2)
    sky = cutout[finite & (distance_squared >= annulus_inner**2) & (distance_squared <= annulus_outer**2)]
    sky_sigma = (
        float(1.4826 * np.median(np.abs(sky - np.median(sky)))) if sky.size else float("nan")
    )
    peak = float(np.max(cutout[aperture])) if aperture.any() else float("nan")
    return int(np.count_nonzero(aperture)), int(sky.size), sky_sigma, peak


def aperture_photometry(
    data: np.ndarray,
    star: StarPosition,
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
) -> tuple[float, float]:
    return native_core.aperture_photometry(
        data,
        star.x,
        star.y,
        aperture_radius,
        annulus_inner,
        annulus_outer,
    )


def psf_fit(
    data: np.ndarray,
    star: StarPosition,
    fit_radius: int = 9,
    background_hint: float | None = None,
) -> PsfFit | None:
    """Moffat fit of one star in a (2 * fit_radius + 1) stamp, in stamp coordinates."""
    x_center, y_center = int(round(star.x)), int(round(star.y))
    y0, y1 = max(0, y_center - fit_radius), min(data.shape[0], y_center + fit_radius + 1)
    x0, x1 = max(0, x_center - fit_radius), min(data.shape[1], x_center + fit_radius + 1)
    stamp = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    if stamp.size < 25:
        return None
    return fit_moffat_stamp(
        stamp,
        star.x - x0,
        star.y - y0,
        background_hint=background_hint,
    )


def frame_psf(
    data: np.ndarray,
    candidates: list[tuple[StarPosition, float | None]],
    saturation: float | None = None,
) -> PsfShape | None:
    """A frame's PSF from isolated stars: median Moffat shape plus the empirical correction.

    ``candidates`` are (star, sky hint or None); stars whose core reaches
    90% of ``saturation`` or whose fit fails are skipped.
    """
    fits, used = [], []
    for star, hint in candidates:
        if saturation is not None and aperture_peak(data, star, 3.0) >= 0.9 * saturation:
            continue
        fitted = psf_fit(data, star, background_hint=hint)
        if fitted is not None and 1.0 < fitted.fwhm < 20.0:
            fits.append(fitted)
            used.append((star.x, star.y))
    shape = frame_psf_shape(fits)
    return empirical_psf(data, used, shape) if shape is not None else None


def psf_photometry(
    data: np.ndarray,
    star: StarPosition,
    fit_radius: int = 9,
    background_hint: float | None = None,
) -> tuple[float, float]:
    fitted = psf_fit(data, star, fit_radius, background_hint)
    if fitted is None:
        return np.nan, np.nan
    return fitted.flux, fitted.fwhm


def measure_star(
    data: np.ndarray,
    star: StarPosition,
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    psf: tuple[float, float] | None = None,
) -> StarMeasurement:
    """Aperture and Moffat photometry; ``psf`` reuses an earlier (flux, FWHM) fit."""
    aperture_flux, background = aperture_photometry(
        data, star, aperture_radius, annulus_inner, annulus_outer
    )
    if not np.isfinite(aperture_flux) or not np.isfinite(background):
        return StarMeasurement(np.nan, np.nan, np.nan, np.nan)
    aperture_pixels, sky_pixels, sky_sigma, peak = _aperture_statistics(
        data, star, aperture_radius, annulus_inner, annulus_outer
    )
    psf_flux, fwhm = psf if psf is not None else psf_photometry(data, star, background_hint=background)
    return StarMeasurement(
        aperture_flux=aperture_flux,
        psf_flux=psf_flux,
        fwhm=fwhm,
        background=background,
        aperture_pixels=aperture_pixels,
        sky_pixels=sky_pixels,
        sky_sigma=sky_sigma,
        peak=peak,
    )
