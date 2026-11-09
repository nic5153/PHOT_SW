import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.alignment import FrameAlignment
from neon_photometry.models import PipelineConfig, StarPosition
from neon_photometry.pipeline import (
    DEFAULT_SATURATION_ADU,
    _FrameOptions,
    _RawPixels,
    _measure_targets_frame,
    _saturation_level,
    run_aligned_photometry,
)


SHAPE = (90, 120)
STARS = {"TARGET": (35.0, 40.0, 60000.0), "COMP-A": (80.0, 25.0, 80000.0), "COMP-B": (75.0, 65.0, 120000.0)}


def star_image(sigma, clip=None, fluxes=None):
    yy, xx = np.indices(SHAPE)
    image = np.full(SHAPE, 500.0)
    for label, (x, y, flux) in STARS.items():
        flux = (fluxes or {}).get(label, flux)
        image += flux / (2 * np.pi * sigma**2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return np.minimum(image, clip) if clip is not None else image


def write_series(directory, images):
    paths = []
    for index, image in enumerate(images):
        path = directory / f"aligned_{index:02d}.fits"
        header = fits.Header({"FILTER": "V", "EXPTIME": 30, "DATE-OBS": f"2026-09-21T07:{index:02d}:00"})
        fits.PrimaryHDU(image.astype(np.float32), header=header).writeto(path)
        paths.append(path)
    return paths


def config_for(paths, output, **extra):
    return PipelineConfig.from_dict({
        "lights": paths, "output_dir": output,
        "target": {"label": "TARGET", "x": 35.0, "y": 40.0},
        "comparisons": [{"label": "COMP-A", "x": 80.0, "y": 25.0}, {"label": "COMP-B", "x": 75.0, "y": 65.0}],
        "aperture_radius": 6, "annulus_inner": 9, "annulus_outer": 14,
        "generate_diagnostics": False, "saturation_level": 20000, **extra,
    })


class SaturationGuardTest(unittest.TestCase):
    def test_saturated_comparison_is_excluded_without_a_flux_jump(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            aligned = output / "aligned"
            aligned.mkdir(parents=True)
            # Good seeing in frames 5-6 drives COMP-B's peak past the 20000 ADU limit,
            # where the detector clips it; the other stars stay linear.
            images = [star_image(0.9, clip=20000) if index in (5, 6) else star_image(2.0) for index in range(8)]
            messages = []
            result = run_aligned_photometry(config_for(write_series(aligned, images), output), log=messages.append)
            rows = result["measurements"]
            self.assertEqual([row["saturated_comparisons"] for row in rows],
                             ["", "", "", "", "", "COMP-B", "COMP-B", ""])
            self.assertEqual([row["comparisons_used"] for row in rows], [2, 2, 2, 2, 2, 1, 1, 2])
            self.assertFalse(any(row["target_saturated"] for row in rows))
            # A plain sum over the surviving comparison would give 60000/80000 = 0.75.
            np.testing.assert_allclose([row["relative_aperture_flux"] for row in rows], 0.3, rtol=0.003)
            self.assertTrue(all(row["relative_aperture_flux_err"] > 0 for row in rows))
            self.assertEqual(result["saturation"]["comparison_excluded_frames"], {"COMP-B": 2})
            text = "\n".join(messages)
            self.assertIn("comparison COMP-B aperture peak", text)
            self.assertIn("excluded from this frame's comparison ensemble", text)
            self.assertIn("Saturation summary: comparison COMP-B excluded in 2/8 frame(s)", text)

    def test_saturated_target_is_flagged_and_still_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            aligned = output / "aligned"
            aligned.mkdir(parents=True)
            fluxes = {"TARGET": 600000.0}  # peak ~24000 ADU, clipped at 20000
            images = [star_image(2.0, clip=20000, fluxes=fluxes if index == 3 else None) for index in range(7)]
            messages = []
            result = run_aligned_photometry(config_for(write_series(aligned, images), output), log=messages.append)
            rows = result["measurements"]
            self.assertEqual([row["target_saturated"] for row in rows], [index == 3 for index in range(7)])
            self.assertGreaterEqual(rows[3]["target_peak_adu"], 20000)
            self.assertIsNotNone(rows[3]["relative_aperture_flux"])
            self.assertEqual(result["saturation"]["target_flagged_frames"], 1)
            text = "\n".join(messages)
            self.assertIn("target TARGET aperture peak", text)
            self.assertIn("Saturation summary: target TARGET flagged in 1/7 frame(s)", text)

    def test_saturated_target_points_are_left_out_of_the_detrend_fit(self):
        from dataclasses import fields, MISSING
        from neon_photometry.models import PhotometryMeasurement
        from neon_photometry.pipeline import _apply_exoplanet_detrending
        required = {item.name: 0.0 for item in fields(PhotometryMeasurement) if item.default is MISSING}
        rows = []
        for index in range(8):
            row = PhotometryMeasurement(**{**required, "jd": 2461304.5 + index / 100})
            row.relative_aperture_flux = 1.0 + 0.001 * index + (0.01 if index == 3 else 0.0)
            row.target_saturated = index == 3
            rows.append(row)
        details = _apply_exoplanet_detrending(rows, "polynomial", 1)
        self.assertEqual(details["groups"]["DEFAULT"]["aperture"]["fit_points"], 7)
        for row in rows:
            if not row.target_saturated:
                self.assertAlmostEqual(row.relative_aperture_detrended_flux, 1.0, places=9)

    def test_raw_pixels_decide_saturation_through_the_inverse_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = np.full(SHAPE, 2000.0)
            raw[38:43, 23:28] = 65520.0  # a clipped star on detector pixels around (25, 40)
            raw_path = Path(directory) / "raw.fits"
            fits.PrimaryHDU(raw.astype(np.uint16)).writeto(raw_path)  # stored with BZERO=32768
            # After dark subtraction the clipped core sits below the saturation level.
            calibrated = raw - 3000.0
            header = fits.Header({"EXPTIME": 30})
            star = [StarPosition("T", 25, 40)]
            measured = _measure_targets_frame(calibrated, header, "f", 1, star, [], 3, 6, 10)[0]
            self.assertFalse(measured.target_saturated)
            from_raw = _measure_targets_frame(calibrated, header, "f", 1, star, [], 3, 6, 10,
                                              raw_pixels=_RawPixels(raw_path))[0]
            self.assertTrue(from_raw.target_saturated)
            self.assertEqual(from_raw.target_peak_adu, 65520.0)
            # Measuring the meridian-flipped aligned frame: positions map back to the detector.
            flipped = calibrated[::-1, ::-1]
            aligned_star = [StarPosition("T", SHAPE[1] - 1 - 25, SHAPE[0] - 1 - 40)]
            transform = FrameAlignment(meridian_flipped=True)
            from_aligned = _measure_targets_frame(flipped, header, "f", 1, aligned_star, [], 3, 6, 10,
                                                  raw_pixels=_RawPixels(raw_path, transform))[0]
            self.assertTrue(from_aligned.target_saturated)

    def test_saturation_level_defaults(self):
        self.assertEqual(_saturation_level(_FrameOptions(), fits.Header()), DEFAULT_SATURATION_ADU)
        self.assertEqual(_saturation_level(_FrameOptions(), fits.Header({"SATURATE": 4095})), 4095)
        # 12-bit data scaled by 16 tops out at 65520, below a nominal 65535.
        self.assertEqual(_saturation_level(_FrameOptions(), fits.Header({"SATURATE": 65535})), DEFAULT_SATURATION_ADU)
        self.assertEqual(_saturation_level(_FrameOptions(saturation_level=50000), fits.Header({"SATURATE": 4095})), 50000)


if __name__ == "__main__":
    unittest.main()
