import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.fitsio import read_fits
from neon_photometry.models import PipelineConfig, StarPosition
from neon_photometry.pipeline import _dark_rate_adu, run_pipeline


SHAPE = (70, 90)
PEDESTAL, DARK_RATE, EXPOSURE = 1000.0, 0.5, 60.0


class BiasWiringTest(unittest.TestCase):
    def test_run_pipeline_uses_biases_for_flats_and_the_dark_term(self):
        rng = np.random.default_rng(11)
        yy, xx = np.indices(SHAPE)
        response = 1 + 0.2 * xx / (SHAPE[1] - 1)
        settings = {"GAIN": 100, "OFFSET": 50, "FILTER": "V"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name, data, exposure, **extra):
                path = root / name
                header = fits.Header({**settings, "EXPTIME": exposure, **extra})
                fits.PrimaryHDU((data + rng.normal(0, 2, SHAPE)).astype(np.float32), header=header).writeto(path)
                return path

            biases = [write(f"bias_{i}.fits", np.full(SHAPE, PEDESTAL), 0.0) for i in range(5)]
            darks = [write(f"dark_{i}.fits", np.full(SHAPE, PEDESTAL + DARK_RATE * EXPOSURE), EXPOSURE) for i in range(5)]
            # 1 s flats match no dark, so only the bias can remove their pedestal.
            flats = [write(f"flat_{i}.fits", PEDESTAL + 20000 * response, 1.0) for i in range(5)]
            lights = []
            for i in range(4):
                sky = np.full(SHAPE, 400.0)
                for x, y, flux in ((25, 30, 50000.0), (65, 40, 70000.0)):
                    sky += flux / (2 * np.pi * 3.24) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 6.48)
                lights.append(write(f"light_{i}.fits", PEDESTAL + DARK_RATE * EXPOSURE + sky * response, EXPOSURE,
                                    **{"DATE-OBS": f"2026-09-21T07:{i:02d}:00"}))
            config = PipelineConfig(darks, flats, lights, root / "out", StarPosition("T", 25, 30),
                                    comparisons=[StarPosition("C", 65, 40)], biases=biases, gain=2.0,
                                    align_frames=False, solve_wcs=False, generate_diagnostics=False,
                                    save_intermediates=False)
            messages = []
            result = run_pipeline(config, log=messages.append)
            text = "\n".join(messages)
            self.assertTrue((root / "out" / "master_bias.fits").exists())
            master_flat, _ = read_fits(root / "out" / "master_flat.fits")
            np.testing.assert_allclose(master_flat, response / np.median(response), rtol=2e-3)
            measured = re.search(r"measured dark signal ([0-9.]+) ADU/pixel/s", text)
            self.assertIsNotNone(measured)
            self.assertAlmostEqual(float(measured.group(1)), DARK_RATE, delta=0.01)
            used = re.search(r"dark current ([0-9.]+) e-/pixel/s", text)
            self.assertAlmostEqual(float(used.group(1)), DARK_RATE * 2.0, delta=0.02)  # at 2 e-/ADU
            rows = result["measurements"]
            np.testing.assert_allclose([row["relative_aperture_flux"] for row in rows], 50000 / 70000, rtol=0.01)
            self.assertTrue(all(row["relative_aperture_flux_err"] > 0 for row in rows))

    def test_dark_rate_needs_a_bias_and_an_exposure(self):
        dark, bias = np.full((8, 8), 1030.0), np.full((8, 8), 1000.0)
        self.assertAlmostEqual(_dark_rate_adu(dark, 60, bias), 0.5)
        self.assertIsNone(_dark_rate_adu(dark, 60, None))
        self.assertIsNone(_dark_rate_adu(dark, None, bias))


if __name__ == "__main__":
    unittest.main()
