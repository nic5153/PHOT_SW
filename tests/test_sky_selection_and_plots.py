import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from neon_photometry.catalogs import parse_sky_coordinates, sky_position
from neon_photometry.chart import draw_time_panel, x_axis
from neon_photometry.plot_axes import axis_offset, nice_ticks, tick_label, time_segments
from neon_photometry.plot_style import plot_draw
from neon_photometry.stretch import zoom_crop


def solved_stack(directory: Path, star_xy=(60.3, 40.7)) -> Path:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [323.58218, 51.64917]
    wcs.wcs.crpix = [61.0, 41.0]
    wcs.wcs.cd = [[-1.05 / 3600, 0], [0, 1.05 / 3600]]
    yy, xx = np.mgrid[0:80, 0:120]
    rng = np.random.default_rng(3)
    data = 100 + rng.normal(0, 2, (80, 120)) + 5000 * np.exp(-((xx - star_xy[0]) ** 2 + (yy - star_xy[1]) ** 2) / (2 * 1.3 ** 2))
    stack = directory / "aligned_stack.fits"
    fits.PrimaryHDU(data.astype(np.float32), wcs.to_header()).writeto(stack)
    Image.new("L", (120, 80)).save(directory / "aligned_stack_preview.png")
    return directory / "aligned_stack_preview.png"


class SkySelectionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.preview = str(solved_stack(Path(self.directory.name)))

    def tearDown(self):
        self.directory.cleanup()

    def test_coordinate_formats(self):
        expected = (323.58218, 51.64917)
        for ra, dec in (("21:34:19.72", "+51:38:57.0"), ("21 34 19.72", "51 38 57.0"), ("323.58218", "51.64917"),
                        ("21h34m19.72s", "+51d38m57.0s")):
            coordinate = parse_sky_coordinates(ra, dec)
            self.assertAlmostEqual(coordinate.ra.deg, expected[0], delta=2e-5)
            self.assertAlmostEqual(coordinate.dec.deg, expected[1], delta=2e-5)
        with self.assertRaises(ValueError):
            parse_sky_coordinates("", "+51")
        with self.assertRaises(ValueError):
            parse_sky_coordinates("bogus", "+51:38")

    def test_locate_and_snap(self):
        exact = sky_position({"path": self.preview, "ra": "21:34:19.72", "dec": "+51:38:57.0"})
        self.assertAlmostEqual(exact["x"], 60.0, delta=0.05)    # CRPIX 61 (1-based) is pixel 60
        self.assertAlmostEqual(exact["y"], 40.0, delta=0.05)
        self.assertFalse(exact["snapped"])
        snapped = sky_position({"path": self.preview, "ra": "21:34:19.72", "dec": "+51:38:57.0", "snap": True})
        self.assertTrue(snapped["snapped"])
        self.assertAlmostEqual(snapped["x"], 60.3, delta=0.15)
        self.assertAlmostEqual(snapped["y"], 40.7, delta=0.15)
        # A blank position keeps the exact coordinate for forced photometry.
        blank = sky_position({"path": self.preview, "ra": "323.5795", "dec": "51.6440", "snap": True})
        self.assertFalse(blank["snapped"])
        self.assertIn("forced", blank["snap"]["reason"])
        with self.assertRaises(ValueError):
            sky_position({"path": self.preview, "ra": "00:42:44", "dec": "+41:16:09"})

    def test_zoom_crop_and_local_sky_mapping(self):
        crop = zoom_crop(self.preview, 60.3, 40.7, 48)
        self.assertEqual(crop["size"], 48)
        self.assertTrue(crop["image"].startswith("data:image/png;base64,"))
        jacobian = np.array(crop["sky_per_pixel_arcsec"])
        np.testing.assert_allclose(jacobian, [[-1.05, 0], [0, 1.05]], atol=0.01)   # east is -x, north +y
        near_edge = zoom_crop(self.preview, 2, 2, 24)               # padded, not an error
        self.assertEqual(near_edge["x0"], -10)


class PlotHelpersTest(unittest.TestCase):
    def test_nights_become_separate_panels(self):
        nights = np.concatenate([2461304.70 + np.arange(200) * 3e-4, 2461309.75 + np.arange(150) * 3e-4])
        segments = time_segments(nights, min_gap=0.2)
        self.assertEqual(len(segments), 2)
        self.assertEqual(len(time_segments(2461304.7 + np.arange(300) * 3e-4, min_gap=0.2)), 1)
        offset, label = axis_offset(nights, "Julian Date [UTC days]")
        self.assertEqual(offset, 2461304.0)
        self.assertIn("− 2461304", label)

    def test_nice_ticks(self):
        ticks, step = nice_ticks(0.1035, 0.2210, 5)
        self.assertEqual(step, 0.025)
        self.assertEqual([tick_label(t, step) for t in ticks], ["0.125", "0.150", "0.175", "0.200"])

    def test_chart_draws_broken_axis(self):
        canvas = Image.new("RGB", (900, 420), "#071019")
        draw = plot_draw(canvas)
        x = np.concatenate([np.arange(200) * 3e-4, 5 + np.arange(150) * 3e-4])
        y = 1 + 0.1 * np.sin(x * 200) + np.random.default_rng(1).normal(0, 0.01, x.size)
        y[10] = 50.0                                                  # an outlier must not flatten the curve
        axis = draw_time_panel(draw, (0, 0, 899, 419), "TEST", [("FLUX", y, "#64f5d2", np.full(x.size, 0.01))],
                               x, "Time since start [days]", "Flux [dimensionless]")
        self.assertEqual(len(axis.segments), 2)
        self.assertIsNotNone(axis(x[0]))
        self.assertGreater(axis(x[-1]), axis(x[199]))


if __name__ == "__main__":
    unittest.main()
