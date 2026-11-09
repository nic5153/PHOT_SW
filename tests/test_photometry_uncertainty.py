import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.models import PhotometryMeasurement, PipelineConfig, StarPosition
from neon_photometry.photometry import NoiseModel, aperture_flux_error, measure_star
from neon_photometry.pipeline import (
    _FrameOptions,
    _apply_exoplanet_detrending,
    _measure_targets_frame,
    run_aligned_photometry,
)


SHAPE = (64, 64)
NO_PSF = (np.nan, np.nan)


def gaussian(shape, x, y, flux, sigma):
    yy, xx = np.indices(shape)
    return flux / (2 * np.pi * sigma**2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def lattice_count(radius_low, radius_high):
    """Pixel centres at distance in [low, high] from an integer centre."""
    span = np.arange(-int(radius_high) - 1, int(radius_high) + 2)
    distance_squared = span[:, None] ** 2 + span[None, :] ** 2
    return int(np.count_nonzero((distance_squared >= radius_low**2) & (distance_squared <= radius_high**2)))


class CcdEquationTest(unittest.TestCase):
    def test_flux_error_matches_the_ccd_equation(self):
        sky, flux, gain, read_noise, dark_electrons = 400.0, 25000.0, 2.0, 6.0, 30.0
        image = np.full(SHAPE, sky)
        image[29:32, 29:32] += flux / 9  # compact source wholly inside the aperture
        measured = measure_star(image, StarPosition("S", 30, 30), 5, 8, 12, psf=NO_PSF)
        n_ap, n_sky = lattice_count(0, 5), lattice_count(8, 12)
        self.assertEqual((measured.aperture_pixels, measured.sky_pixels), (n_ap, n_sky))
        self.assertEqual(n_ap, 81)
        # The optional native accelerator sums in float32: allow 1e-7 relative.
        self.assertAlmostEqual(measured.aperture_flux, flux, delta=flux * 1e-7)
        self.assertAlmostEqual(measured.background, sky)
        # sigma_F^2 [ADU^2] = F/g + n_ap (1 + pi/2 n_ap/n_sky) (S g + D + R^2) / g^2
        expected = np.sqrt(flux / gain + n_ap * (1 + np.pi / 2 * n_ap / n_sky)
                           * (sky * gain + dark_electrons + read_noise**2) / gain**2)
        error = aperture_flux_error(measured, NoiseModel(gain, read_noise, dark_electrons))
        self.assertAlmostEqual(error, expected, delta=expected * 1e-7)  # float32 native sums

    def test_predicted_errors_match_monte_carlo_scatter(self):
        rng = np.random.default_rng(5150)
        gain, read_noise, sky = 1.6, 4.0, 350.0
        model = sky + gaussian(SHAPE, 24, 30, 30000, 1.8) + gaussian(SHAPE, 42, 33, 18000, 1.8)
        noise = NoiseModel(gain, read_noise)
        fluxes, ratios, predicted_flux, predicted_ratio = [], [], [], []
        for _ in range(400):
            electrons = rng.poisson(model * gain) + rng.normal(0, read_noise, SHAPE)
            image = electrons / gain
            target = measure_star(image, StarPosition("T", 24, 30), 6, 9, 14, psf=NO_PSF)
            comparison = measure_star(image, StarPosition("C", 42, 33), 6, 9, 14, psf=NO_PSF)
            target_error = aperture_flux_error(target, noise)
            comparison_error = aperture_flux_error(comparison, noise)
            ratio = target.aperture_flux / comparison.aperture_flux
            fluxes.append(target.aperture_flux)
            ratios.append(ratio)
            predicted_flux.append(target_error)
            predicted_ratio.append(ratio * np.hypot(target_error / target.aperture_flux,
                                                    comparison_error / comparison.aperture_flux))
        # 400 draws estimate a standard deviation to about 4 percent.
        self.assertAlmostEqual(np.std(fluxes, ddof=1) / np.median(predicted_flux), 1, delta=0.12)
        self.assertAlmostEqual(np.std(ratios, ddof=1) / np.median(predicted_ratio), 1, delta=0.12)

    def test_relative_and_detrended_errors_propagate_through_the_ensemble(self):
        sky, gain, read_noise, dark_current, exposure = 300.0, 1.5, 3.0, 0.5, 60.0
        image = np.full(SHAPE, sky)
        sources = {"T": (16, 16, 20000.0), "A": (46, 16, 30000.0), "B": (31, 46, 10000.0)}
        for x, y, flux in sources.values():
            image[y - 1:y + 2, x - 1:x + 2] += flux / 9
        header = fits.Header({"EXPTIME": exposure, "DATE-OBS": "2026-09-21T07:43:42"})
        options = _FrameOptions(gain=gain, read_noise=read_noise, dark_current=dark_current)
        records = []
        row = _measure_targets_frame(
            image, header, "frame.fits", 1,
            [StarPosition("T", 16, 16)], [StarPosition("A", 46, 16), StarPosition("B", 31, 46)],
            5, 8, 12, options=options, comparison_records=records,
        )[0]
        n_ap, n_sky = lattice_count(0, 5), lattice_count(8, 12)
        pixel_variance = (sky * gain + dark_current * exposure + read_noise**2) / gain**2

        def sigma(flux):
            return np.sqrt(flux / gain + n_ap * (1 + np.pi / 2 * n_ap / n_sky) * pixel_variance)

        target, ensemble = 20000.0, 40000.0
        ensemble_error = np.hypot(sigma(30000.0), sigma(10000.0))
        relative_error = target / ensemble * np.hypot(sigma(target) / target, ensemble_error / ensemble)
        # Pixels are float32, so sums carry ~1e-7 relative rounding.
        self.assertAlmostEqual(row.target_aperture_flux_err, sigma(target), delta=sigma(target) * 1e-6)
        self.assertAlmostEqual(row.comparison_aperture_flux, ensemble, delta=ensemble * 1e-6)
        self.assertAlmostEqual(row.comparison_aperture_flux_err, ensemble_error, delta=ensemble_error * 1e-6)
        self.assertAlmostEqual(row.relative_aperture_flux, 0.5, delta=1e-6)
        self.assertAlmostEqual(row.relative_aperture_flux_err, relative_error, delta=relative_error * 1e-6)
        self.assertEqual(row.gain_e_per_adu, gain)
        self.assertEqual(row.comparisons_used, 2)
        # Dividing by a baseline scales the error by the same factor.
        rows = [PhotometryMeasurement(**{**row.to_dict(), "jd": 2461304.5 + k / 100,
                                         "relative_aperture_flux": 0.5 * (1 + 0.01 * k)})
                for k in range(6)]
        _apply_exoplanet_detrending(rows, "polynomial", 1)
        for item in rows:
            self.assertAlmostEqual(item.relative_aperture_detrended_flux_err,
                                   row.relative_aperture_flux_err / item.detrend_baseline, delta=1e-12)

    def test_header_gain_fallback_is_logged(self):
        image = np.full(SHAPE, 300.0)
        image[29:32, 29:32] += 1000
        messages = []
        from neon_photometry.pipeline import _RunNotes
        notes = _RunNotes(messages.append)
        for header, expected in (
            (fits.Header({"EGAIN": 1, "GAIN": 100}), 1.0),     # APT: EGAIN wins, GAIN is a setting
            (fits.Header({"GAIN": 100}), 1.0),                 # setting, not e-/ADU: assume 1
            (fits.Header({"GAIN": 0.8}), 0.8),                 # plausible e-/ADU
        ):
            row = _measure_targets_frame(image, header, "f", 1, [StarPosition("T", 30, 30)], [], 5, 8, 12, notes=notes)[0]
            self.assertEqual(row.gain_e_per_adu, expected)
        text = "\n".join(messages)
        self.assertIn("EGAIN=1", text)
        self.assertIn("GAIN=100 is a camera setting", text)
        self.assertIn("GAIN=0.8 as e-/ADU", text)
        configured = _measure_targets_frame(image, fits.Header({"EGAIN": 1}), "f", 1, [StarPosition("T", 30, 30)], [],
                                            5, 8, 12, options=_FrameOptions(gain=0.25))[0]
        self.assertEqual(configured.gain_e_per_adu, 0.25)


class PhotometryColumnsTest(unittest.TestCase):
    def test_csv_and_json_carry_the_new_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            aligned = output / "aligned"
            aligned.mkdir(parents=True)
            rng = np.random.default_rng(3)
            paths = []
            for index in range(6):
                image = 500 + gaussian((80, 100), 42.3, 52.7, 90000, 1.7) + gaussian((80, 100), 72.4, 31.6, 82000, 1.8)
                image += rng.normal(0, 3, image.shape)
                header = fits.Header({
                    "FILTER": "R", "EXPTIME": 60, "DATE-OBS": f"2026-09-21T07:{40 + index:02d}:00",
                    "EGAIN": 1, "AIRMASS": 1.2 + 0.01 * index,
                    "SITELAT": "+32 13 33.6", "SITELONG": "-110 58 28.9", "ELEVATIO": 759,
                    "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 50.0, "CRPIX2": 40.0,
                    "CRVAL1": 328.26, "CRVAL2": 47.27, "CDELT1": -0.0003, "CDELT2": 0.0003,
                })
                path = aligned / f"aligned_{index:02d}.fits"
                fits.PrimaryHDU(image.astype(np.float32), header=header).writeto(path)
                paths.append(path)
            config = PipelineConfig.from_dict({
                "lights": paths, "output_dir": output,
                "target": {"label": "TARGET", "x": 42.3, "y": 52.7},
                "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                "workflow_mode": "exoplanet_transit", "generate_diagnostics": False,
                "gain": 1.3, "read_noise": "2.5", "dark_current": "",
            })
            self.assertIsNone(config.dark_current)
            result = run_aligned_photometry(config, log=lambda _: None)
            with Path(result["csv"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            new_columns = {
                "bjd_tdb", "airmass", "airmass_source", "target_aperture_flux_err",
                "comparison_aperture_flux_err", "relative_aperture_flux_err",
                "relative_aperture_detrended_flux_err", "gain_e_per_adu", "target_peak_adu",
                "target_saturated", "saturated_comparisons", "comparisons_used",
                "aperture_radius_px", "annulus_inner_px", "annulus_outer_px", "frame_fwhm",
            }
            self.assertTrue(new_columns <= set(rows[0]))
            self.assertEqual(list(rows[0])[:3], ["frame", "index", "filter_name"])
            stored = json.loads(Path(result["json"]).read_text(encoding="utf-8"))
            for row, saved in zip(rows, stored):
                self.assertTrue(new_columns <= set(saved))
                self.assertGreater(saved["bjd_tdb"], saved["jd"])  # barycentric, not the UTC column
                self.assertAlmostEqual(float(row["bjd_tdb"]), saved["bjd_tdb"], places=8)
                self.assertEqual(saved["airmass_source"], "header")
                self.assertGreater(saved["relative_aperture_flux_err"], 0)
                self.assertGreater(saved["relative_aperture_detrended_flux_err"], 0)
                self.assertEqual(saved["gain_e_per_adu"], 1.3)
                self.assertFalse(saved["target_saturated"])
                self.assertEqual(saved["comparisons_used"], 1)
                self.assertEqual(saved["aperture_radius_px"], 5.0)
            self.assertEqual([item["airmass"] for item in stored], [1.2 + 0.01 * i for i in range(6)])
            self.assertEqual(result["timing"]["position_source"], "wcs")
            self.assertEqual(result["saturation"]["target_flagged_frames"], 0)


if __name__ == "__main__":
    unittest.main()
