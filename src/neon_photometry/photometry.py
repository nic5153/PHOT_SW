from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import StarPosition
from .native import native_core
from .psf import fit_moffat_stamp


@dataclass(frozen=True)
class StarMeasurement:
    aperture_flux: float
    psf_flux: float
    fwhm: float
    background: float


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


def psf_photometry(
    data: np.ndarray,
    star: StarPosition,
    fit_radius: int = 9,
    background_hint: float | None = None,
) -> tuple[float, float]:
    x_center, y_center = int(round(star.x)), int(round(star.y))
    y0, y1 = max(0, y_center - fit_radius), min(data.shape[0], y_center + fit_radius + 1)
    x0, x1 = max(0, x_center - fit_radius), min(data.shape[1], x_center + fit_radius + 1)
    stamp = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    if stamp.size < 25:
        return 0.0, 0.0
    fitted = fit_moffat_stamp(
        stamp,
        star.x - x0,
        star.y - y0,
        background_hint=background_hint,
    )
    if fitted is None:
        return np.nan, np.nan
    return fitted.flux, fitted.fwhm


def measure_star(
    data: np.ndarray,
    star: StarPosition,
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
) -> StarMeasurement:
    aperture_flux, background = aperture_photometry(
        data, star, aperture_radius, annulus_inner, annulus_outer
    )
    psf_flux, fwhm = psf_photometry(data, star, background_hint=background)
    return StarMeasurement(
        aperture_flux=aperture_flux,
        psf_flux=psf_flux,
        fwhm=fwhm,
        background=background,
    )
