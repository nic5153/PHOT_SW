import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.models import PipelineConfig
from neon_photometry.pipeline import run_aligned_photometry


SHAPE = (100, 130)
STARS = ((40.0, 45.0, 70000.0), (90.0, 30.0, 90000.0), (85.0, 72.0, 80000.0))


def field(sigma):
    yy, xx = np.indices(SHAPE)
    image = np.full(SHAPE, 600.0)
    for x, y, flux in STARS:
        image += flux / (2 * np.pi * sigma**2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return image


class AdaptiveApertureTest(unittest.TestCase):
    def run_series(self, sigmas, **extra):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        output = Path(directory.name) / "output"
        (output / "aligned").mkdir(parents=True)
        paths = []
        for index, sigma in enumerate(sigmas):
            path = output / "aligned" / f"aligned_{index:02d}.fits"
            fits.PrimaryHDU(field(sigma).astype(np.float32), header=fits.Header({"EXPTIME": 30})).writeto(path)
            paths.append(path)
        config = PipelineConfig.from_dict({
            "lights": paths, "output_dir": output,
            "target": {"label": "T", "x": 40.0, "y": 45.0},
            "comparisons": [{"label": "A", "x": 90.0, "y": 30.0}, {"label": "B", "x": 85.0, "y": 72.0}],
            "aperture_radius": 4, "annulus_inner": 6, "annulus_outer": 10,
            "generate_diagnostics": False, **extra,
        })
        return run_aligned_photometry(config, log=lambda _: None)["measurements"]

    def test_radius_follows_the_frame_fwhm_with_matching_annulus(self):
        sigmas = (1.2, 1.8, 2.4)
        rows = self.run_series(sigmas, adaptive_apertures=True, aperture_fwhm_factor=1.7)
        for row, sigma in zip(rows, sigmas):
            self.assertAlmostEqual(row["frame_fwhm"], 2.3548 * sigma, delta=0.12 * 2.3548 * sigma)
            self.assertAlmostEqual(row["aperture_radius_px"], 1.7 * row["frame_fwhm"], places=9)
            # The configured 4/6/10 px geometry keeps its proportions.
            self.assertAlmostEqual(row["annulus_inner_px"], 1.5 * row["aperture_radius_px"], places=9)
            self.assertAlmostEqual(row["annulus_outer_px"], 2.5 * row["aperture_radius_px"], places=9)
        np.testing.assert_allclose([row["relative_aperture_flux"] for row in rows], 70000 / 170000, rtol=0.003)

    def test_fixed_apertures_by_default(self):
        rows = self.run_series((1.2, 2.4))
        self.assertEqual([row["aperture_radius_px"] for row in rows], [4.0, 4.0])
        self.assertEqual([row["annulus_outer_px"] for row in rows], [10.0, 10.0])
        self.assertTrue(all(row["frame_fwhm"] is None for row in rows))


if __name__ == "__main__":
    unittest.main()
