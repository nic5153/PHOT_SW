from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


class NativeCore:
    """Loads the optional C++ acceleration library and provides Python fallbacks."""

    def __init__(self) -> None:
        self.library_path: Path | None = None
        self._lib: ctypes.CDLL | None = None
        self.load_error: str | None = None
        for candidate in self._candidate_paths():
            if candidate.exists():
                try:
                    self._load(candidate)
                    break
                except (OSError, AttributeError) as exc:
                    # A library built for another platform (e.g. the WSL .so
                    # seen from Windows) must not stop the Python fallback.
                    self._lib = None
                    self.load_error = f"{candidate.name}: {exc}"

    @property
    def accelerated(self) -> bool:
        return self._lib is not None

    def _candidate_paths(self) -> list[Path]:
        env_path = os.environ.get("NEON_ASTRO_NATIVE")
        root = Path(__file__).resolve().parents[2]
        # Windows and WSL share this folder, so only try this platform's library.
        name = {"win32": "neon_photometry_core.dll", "darwin": "libneon_photometry_core.dylib"}.get(
            sys.platform, "libneon_photometry_core.so")
        return ([Path(env_path)] if env_path else []) + [root / "native" / name]

    def _load(self, path: Path) -> None:
        library = ctypes.CDLL(str(path))
        double_ptr = ctypes.POINTER(ctypes.c_double)
        float_ptr = ctypes.POINTER(ctypes.c_float)
        library.neon_calibrate.argtypes = [
            double_ptr,
            double_ptr,
            double_ptr,
            double_ptr,
            ctypes.c_size_t,
        ]
        library.neon_calibrate.restype = None
        if hasattr(library, "neon_calibrate_f32"):
            library.neon_calibrate_f32.argtypes = [
                float_ptr,
                float_ptr,
                float_ptr,
                float_ptr,
                ctypes.c_size_t,
            ]
            library.neon_calibrate_f32.restype = None
        library.neon_aperture_sum.argtypes = [
            double_ptr,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        library.neon_aperture_sum.restype = ctypes.c_double
        if hasattr(library, "neon_aperture_photometry_f32"):
            library.neon_aperture_photometry_f32.argtypes = [
                float_ptr,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                double_ptr,
                double_ptr,
            ]
            library.neon_aperture_photometry_f32.restype = None
        if hasattr(library, "neon_source_fwhm_f32"):
            library.neon_source_fwhm_f32.argtypes = [
                float_ptr,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_size_t,
            ]
            library.neon_source_fwhm_f32.restype = ctypes.c_double
        self.library_path = path
        self._lib = library

    @staticmethod
    def _contiguous(data: FloatArray) -> FloatArray:
        return np.ascontiguousarray(data, dtype=np.float64)

    def calibrate(self, light: FloatArray, dark: FloatArray, flat: FloatArray) -> FloatArray:
        if self._lib is not None and hasattr(self._lib, "neon_calibrate_f32"):
            light_f32 = np.ascontiguousarray(light, dtype=np.float32)
            dark_f32 = np.ascontiguousarray(dark, dtype=np.float32)
            flat_f32 = np.ascontiguousarray(flat, dtype=np.float32)
            if light_f32.shape != dark_f32.shape or light_f32.shape != flat_f32.shape:
                raise ValueError("Light, dark, and flat frames must have identical shapes")
            output_f32 = np.empty_like(light_f32)
            pointer_f32 = ctypes.POINTER(ctypes.c_float)
            self._lib.neon_calibrate_f32(
                light_f32.ctypes.data_as(pointer_f32),
                dark_f32.ctypes.data_as(pointer_f32),
                flat_f32.ctypes.data_as(pointer_f32),
                output_f32.ctypes.data_as(pointer_f32),
                light_f32.size,
            )
            return output_f32
        if self._lib is None:
            light_f32 = np.asarray(light, dtype=np.float32)
            dark_f32 = np.asarray(dark, dtype=np.float32)
            flat_f32 = np.asarray(flat, dtype=np.float32)
            if light_f32.shape != dark_f32.shape or light_f32.shape != flat_f32.shape:
                raise ValueError("Light, dark, and flat frames must have identical shapes")
            return np.divide(
                light_f32 - dark_f32,
                flat_f32,
                out=np.zeros_like(light_f32),
                where=np.abs(flat_f32) > 1e-12,
            )
        light = self._contiguous(light)
        dark = self._contiguous(dark)
        flat = self._contiguous(flat)
        if light.shape != dark.shape or light.shape != flat.shape:
            raise ValueError("Light, dark, and flat frames must have identical shapes")
        output = np.empty_like(light)
        pointer = ctypes.POINTER(ctypes.c_double)
        self._lib.neon_calibrate(
            light.ctypes.data_as(pointer),
            dark.ctypes.data_as(pointer),
            flat.ctypes.data_as(pointer),
            output.ctypes.data_as(pointer),
            light.size,
        )
        return output

    def aperture_sum(self, data: FloatArray, x: float, y: float, radius: float) -> float:
        data = self._contiguous(data)
        if self._lib is None:
            yy, xx = np.indices(data.shape)
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
            return float(np.sum(data[mask]))
        pointer = ctypes.POINTER(ctypes.c_double)
        return float(
            self._lib.neon_aperture_sum(
                data.ctypes.data_as(pointer),
                data.shape[1],
                data.shape[0],
                x,
                y,
                radius,
            )
        )

    def aperture_photometry(
        self,
        data: FloatArray,
        x: float,
        y: float,
        aperture_radius: float,
        annulus_inner: float,
        annulus_outer: float,
    ) -> tuple[float, float]:
        if not np.isfinite([x, y, aperture_radius, annulus_inner, annulus_outer]).all():
            return np.nan, np.nan
        data_f32 = np.ascontiguousarray(data, dtype=np.float32)
        # Missing detector coverage is not zero flux. Guard both implementations
        # before a clipped aperture or an empty sky annulus can bias a light curve.
        radius = int(np.ceil(annulus_outer))
        x_center, y_center = int(round(x)), int(round(y))
        y0, y1 = max(0, y_center-radius), min(data_f32.shape[0], y_center+radius+1)
        x0, x1 = max(0, x_center-radius), min(data_f32.shape[1], x_center+radius+1)
        if y1 <= y0 or x1 <= x0 or x-aperture_radius < 0 or y-aperture_radius < 0 or x+aperture_radius >= data_f32.shape[1] or y+aperture_radius >= data_f32.shape[0]:
            return np.nan, np.nan
        cutout = data_f32[y0:y1, x0:x1]
        yy, xx = np.indices(cutout.shape)
        distance_squared = (xx+x0-x)**2+(yy+y0-y)**2
        aperture_pixels = distance_squared <= aperture_radius**2
        sky_pixels = (distance_squared >= annulus_inner**2) & (distance_squared <= annulus_outer**2)
        finite = np.isfinite(cutout)
        if not aperture_pixels.any() or not np.all(finite[aperture_pixels]) or np.count_nonzero(finite & sky_pixels) < max(8, int(.7*np.pi*(annulus_outer**2-annulus_inner**2))):
            return np.nan, np.nan
        if self._lib is not None and hasattr(
            self._lib, "neon_aperture_photometry_f32"
        ):
            flux = ctypes.c_double()
            background = ctypes.c_double()
            pointer_f32 = ctypes.POINTER(ctypes.c_float)
            self._lib.neon_aperture_photometry_f32(
                data_f32.ctypes.data_as(pointer_f32),
                data_f32.shape[1],
                data_f32.shape[0],
                x,
                y,
                aperture_radius,
                annulus_inner,
                annulus_outer,
                ctypes.byref(flux),
                ctypes.byref(background),
            )
            return float(flux.value), float(background.value)
        radius = int(np.ceil(annulus_outer))
        x_center, y_center = int(round(x)), int(round(y))
        y0, y1 = max(0, y_center - radius), min(data_f32.shape[0], y_center + radius + 1)
        x0, x1 = max(0, x_center - radius), min(data_f32.shape[1], x_center + radius + 1)
        cutout = data_f32[y0:y1, x0:x1]
        yy, xx = np.indices(cutout.shape)
        distance_squared = (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2
        source_mask = (distance_squared <= aperture_radius**2) & np.isfinite(cutout)
        sky_mask = (
            (distance_squared >= annulus_inner**2)
            & (distance_squared <= annulus_outer**2)
            & np.isfinite(cutout)
        )
        sky_values = cutout[sky_mask]
        background = float(np.median(sky_values)) if sky_values.size else 0.0
        flux = float(np.sum(cutout[source_mask]) - background * np.count_nonzero(source_mask))
        return flux, background

    def source_fwhm(
        self,
        data: FloatArray,
        x: float,
        y: float,
        radius: int = 6,
    ) -> float:
        if not np.isfinite([x, y]).all():
            return np.nan
        data_f32 = np.ascontiguousarray(data, dtype=np.float32)
        x_center, y_center = int(round(x)), int(round(y))
        y0, y1 = max(0, y_center-radius), min(data_f32.shape[0], y_center+radius+1)
        x0, x1 = max(0, x_center-radius), min(data_f32.shape[1], x_center+radius+1)
        if y1 <= y0 or x1 <= x0:
            return np.nan
        cutout = data_f32[y0:y1, x0:x1]
        if np.count_nonzero(np.isfinite(cutout)) < max(25, int(.8*(2*radius+1)**2)):
            return np.nan
        if self._lib is not None and hasattr(self._lib, "neon_source_fwhm_f32"):
            pointer_f32 = ctypes.POINTER(ctypes.c_float)
            return float(
                self._lib.neon_source_fwhm_f32(
                    data_f32.ctypes.data_as(pointer_f32),
                    data_f32.shape[1],
                    data_f32.shape[0],
                    x,
                    y,
                    radius,
                )
            )
        x_center, y_center = int(round(x)), int(round(y))
        y0, y1 = max(0, y_center - radius), min(data_f32.shape[0], y_center + radius + 1)
        x0, x1 = max(0, x_center - radius), min(data_f32.shape[1], x_center + radius + 1)
        cutout = np.asarray(data_f32[y0:y1, x0:x1], dtype=np.float64)
        if cutout.size < 25:
            return np.nan
        yy, xx = np.indices(cutout.shape)
        background = float(np.nanmedian(cutout))
        finite_cutout = np.where(np.isfinite(cutout), cutout, background)
        weights = np.clip(finite_cutout - background, 0.0, None)
        total = float(np.sum(weights))
        if total <= 0:
            return np.nan
        centroid_x = float(np.sum(xx * weights) / total)
        centroid_y = float(np.sum(yy * weights) / total)
        variance_x = float(np.sum((xx - centroid_x) ** 2 * weights) / total)
        variance_y = float(np.sum((yy - centroid_y) ** 2 * weights) / total)
        return float(2.35482 * np.sqrt(max((variance_x + variance_y) / 2.0, 0.0)))


native_core = NativeCore()
