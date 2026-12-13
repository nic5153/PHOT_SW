"""DSO image processing after stacking: crop, gradient, colour calibration, Hα, LRGB, SCNR, noise, stars."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from neon_photometry.dso_processing import (
    color_scales_from_gaia, color_scales_from_stars, crop_box, lrgb_combine, process_image, process_options,
    reduce_stars, scnr_green, star_mask_and_component, wavelet_denoise,
)
from neon_photometry.stretch import preview_payload

SHAPE = (220, 300)


def stars(seed=7, count=48, flux=(5000, 40000)):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    image, positions = np.zeros(SHAPE), []
    grid = [(x, y) for x in range(30, 280, 36) for y in range(30, 200, 36)][:count]
    for x, y in grid:
        x, y, value = x + rng.uniform(-3, 3), y + rng.uniform(-3, 3), rng.uniform(*flux)
        image += value / (2 * np.pi * 1.5 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
        positions.append((x, y, value))
    return image, positions


def nebula():
    yy, xx = np.indices(SHAPE)
    return 60.0 * np.exp(-(((xx - 150) / 45.0) ** 2 + ((yy - 110) / 35.0) ** 2))


def wcs_header():
    w = WCS(naxis=2)
    w.wcs.crpix = [SHAPE[1] / 2, SHAPE[0] / 2]
    w.wcs.crval = [83.8, -5.4]
    w.wcs.cdelt = [-0.0003, 0.0003]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class StepTest(unittest.TestCase):
    def test_crop_box_excludes_uncovered_edges(self):
        a, b = np.ones(SHAPE), np.ones(SHAPE)
        a[:, :12] = np.nan
        b[-7:, :] = np.nan
        y0, y1, x0, x1 = crop_box([a, b])
        self.assertEqual((y0, y1, x0, x1), (0, SHAPE[0] - 7, 12, SHAPE[1]))

    def test_star_colour_balance(self):
        field, _ = stars()
        rng = np.random.default_rng(1)
        noisy = lambda scale: (scale * field + rng.normal(0, 2, SHAPE)).astype(np.float32)
        red_scale, blue_scale, info = color_scales_from_stars(noisy(0.5), noisy(1.0), noisy(2.0))
        self.assertAlmostEqual(red_scale, 2.0, delta=0.05)
        self.assertAlmostEqual(blue_scale, 0.5, delta=0.02)
        self.assertGreaterEqual(info["stars"], 10)

    def test_gaia_calibration_makes_solar_colour_white(self):
        rng = np.random.default_rng(2)
        yy, xx = np.indices(SHAPE)
        red, green, blue = (np.zeros(SHAPE) for _ in range(3))
        positions, colours = [], []
        for x in range(30, 280, 30):
            for y in range(30, 200, 30):
                colour = rng.uniform(0.3, 1.8)
                flux = rng.uniform(8000, 30000)
                psf = flux / (2 * np.pi * 1.5 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
                # Camera response: R/G grows and B/G falls with redder colour, plus channel gains.
                red += 0.7 * np.exp(0.9 * (colour - 0.82)) * psf
                green += psf
                blue += 1.6 * np.exp(-1.1 * (colour - 0.82)) * psf
                positions.append((x, y))
                colours.append(colour)
        noisy = lambda image: (image + rng.normal(0, 2, SHAPE)).astype(np.float32)
        catalog = lambda header, shape: (np.asarray(positions, float), np.asarray(colours))
        red_scale, blue_scale, info = color_scales_from_gaia(noisy(red), noisy(green), noisy(blue), wcs_header(),
                                                             catalog=catalog)
        self.assertEqual(info["method"], "gaia")
        self.assertAlmostEqual(red_scale, 1 / 0.7, delta=0.03)
        self.assertAlmostEqual(blue_scale, 1 / 1.6, delta=0.02)

    def test_scnr_lrgb_noise_and_star_reduction(self):
        green_cast = np.stack([np.full(SHAPE, 10.0), np.full(SHAPE, 20.0), np.full(SHAPE, 10.0)]).astype(np.float32)
        self.assertAlmostEqual(float(scnr_green(green_cast, 1.0)[1].mean()), 10.0)
        self.assertAlmostEqual(float(scnr_green(green_cast, 0.5)[1].mean()), 15.0)

        field, positions = stars()
        extended = nebula()
        rng = np.random.default_rng(3)
        clean = (field + extended).astype(np.float32)
        noisy = (clean + rng.normal(0, 5, SHAPE)).astype(np.float32)
        denoised = wavelet_denoise(noisy, 1.0)
        sky = (slice(5, 25), slice(5, 60))
        self.assertLess(float(np.std(denoised[sky])), 0.6 * float(np.std(noisy[sky])))
        x, y, flux = positions[3]
        box = (slice(int(y) - 6, int(y) + 7), slice(int(x) - 6, int(x) + 7))
        self.assertAlmostEqual(float(denoised[box].sum() - extended[box].sum()) / flux, 1.0, delta=0.05)

        mask, size, fwhm = star_mask_and_component(clean)
        self.assertAlmostEqual(fwhm, 2.355 * 1.5, delta=0.6)
        reduced = reduce_stars(clean[None], 1.0, mask, size)[0]
        self.assertLess(float(reduced[int(round(y)), int(round(x))]), 0.5 * float(clean[int(round(y)), int(round(x))]))
        self.assertAlmostEqual(float(reduced[110, 150]), float(clean[110, 150]), delta=3.0)  # nebula kept

        rgb = np.stack([0.5 * clean, clean, 0.8 * clean]) + rng.normal(0, 5, (3, *SHAPE))
        luminance = 2.3 * clean + rng.normal(0, 2, SHAPE)
        combined, info = lrgb_combine(rgb.astype(np.float32), luminance.astype(np.float32), 1.0)
        self.assertTrue(info["applied"])
        bright = clean > 200
        ratio = combined[0][bright] / combined[1][bright]
        self.assertAlmostEqual(float(np.median(ratio)), 0.5, delta=0.03)

    def test_options_are_validated(self):
        self.assertEqual(process_options({})["background"], "order2")
        for bad in ({"background": "magic"}, {"color": "rainbow"}, {"noise_reduction": 3}, {"sharpen": "x"}):
            with self.assertRaises(ValueError):
                process_options(bad)


class ProcessImageTest(unittest.TestCase):
    def test_colour_build_is_processed_into_a_viewable_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            imaging = Path(tmp) / "imaging"
            imaging.mkdir()
            field, _ = stars()
            rng = np.random.default_rng(4)
            yy, xx = np.indices(SHAPE)
            gradient = 40.0 * xx / SHAPE[1]
            channels = []
            for gain, sky in ((0.6, 900), (1.0, 1100), (1.4, 700)):
                channels.append(gain * (field + nebula()) + sky + gradient + rng.normal(0, 4, SHAPE))
            cube = np.stack(channels).astype(np.float32)
            cube[:, :, :9] = np.nan   # dither edge
            fits.writeto(imaging / "rgb_linear.fits", cube, wcs_header())
            fits.writeto(imaging / "l_stack.fits", (3.0 * (field + nebula()) + 2500 + gradient
                                                    + rng.normal(0, 3, SHAPE)).astype(np.float32), wcs_header())
            line = np.zeros(SHAPE, np.float32)
            line[100:120, 40:120] = 30.0
            header = wcs_header()
            header["HASTREN"], header["HALSCAL"], header["HABSCAL"] = 1.0, 1.0, 0.26
            fits.writeto(imaging / "ha_line.fits", line, header)
            logs = []
            summary = process_image(imaging, {"color": "stars", "noise_reduction": 0.5, "star_reduction": 0.3,
                                              "sharpen": 0.2, "scnr": 0.5}, log=logs.append)
            processed = fits.getdata(summary["processed"], memmap=False)   # a mapped file cannot be deleted on Windows
            self.assertEqual(processed.shape, (3, SHAPE[0], SHAPE[1] - 9))
            self.assertTrue(np.isfinite(processed).all())
            self.assertEqual([step["step"] for step in summary["steps"]],
                             ["crop", "background", "color", "halpha", "lrgb", "scnr", "colour_noise", "wavelets",
                              "star_reduction"])
            colour = next(step for step in summary["steps"] if step["step"] == "color")
            self.assertAlmostEqual(colour["red_scale"], 1 / 0.6, delta=0.06)
            self.assertAlmostEqual(colour["blue_scale"], 1 / 1.4, delta=0.03)
            for plane in processed:   # gradient gone, sky at zero in every channel
                self.assertLess(abs(float(np.median(plane[5:30, 20:60])) - float(np.median(plane[5:30, -60:-20]))), 3.0)
            self.assertGreater(float(processed[0][105:115, 50:100].mean()), float(processed[0][140:160, 50:100].mean()))
            record = json.loads((imaging / "processed" / "processing.json").read_text())
            self.assertEqual(record["options"]["star_reduction"], 0.3)
            payload = preview_payload(summary["preview"])
            self.assertEqual(payload["channels"], 3)
            self.assertNotIn("ha", payload)   # Hα is already in the processed image
            self.assertTrue(any("colour calibrated" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
