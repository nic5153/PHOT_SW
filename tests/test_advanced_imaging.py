"""Drizzle, deconvolution, starless processing, star-layer tools, star-mode viewing and 16-bit TIFF export."""
import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import gaussian_filter

from neon_photometry.alignment import FrameAlignment, apply_alignment
from neon_photometry.dso_processing import (
    edit_star_layer, measure_psf, process_image, richardson_lucy, separate_stars,
)
from neon_photometry.drizzle import DrizzleFrame, drizzle_frames, drizzle_header
from neon_photometry.preprocessing import resolve_stack_options
from neon_photometry.stretch import preview_payload, render_artistic, write_tiff16

SHAPE = (120, 160)
STARS = [(x + 0.37 * (i % 3), y + 0.21 * (i % 4), 3000.0 + 400 * i)
         for i, (x, y) in enumerate((x, y) for x in range(20, 150, 26) for y in range(20, 110, 24))]


def star_image(shape, stars, sigma, offset=(0.0, 0.0), sky=50.0):
    yy, xx = np.indices(shape)
    image = np.full(shape, sky)
    for x, y, flux in stars:
        x, y = x - offset[0], y - offset[1]
        image += flux / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return image


def second_moment_fwhm(image, x, y, radius=6):
    yy, xx = np.indices(image.shape)
    near = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    weights = np.clip(image - np.median(image), 0, None) * near
    return 2.355 * float(np.sqrt(np.sum(weights * ((xx - x) ** 2 + (yy - y) ** 2)) / (2 * weights.sum())))


def wcs_header(shape):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [10.68, 41.27]
    w.wcs.cdelt = [-0.0003, 0.0003]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class DrizzleTest(unittest.TestCase):
    def test_dithered_undersampled_frames_drizzle_onto_a_finer_grid_and_reject_a_trail(self):
        rng = np.random.default_rng(5)
        sigma = 0.55   # undersampled: FWHM about 1.3 px
        with tempfile.TemporaryDirectory() as tmp:
            frames, aligned = [], []
            for index in range(16):
                shift = (rng.uniform(-2, 2), rng.uniform(-2, 2))
                # Frame pixels integrate the sky: average a 5x5 sub-sampled model.
                fine = star_image((SHAPE[0] * 5, SHAPE[1] * 5), [((x + 0.5) * 5 - 0.5, (y + 0.5) * 5 - 0.5, f * 25)
                                                                  for x, y, f in STARS], sigma * 5,
                                  ((shift[0]) * 5, (shift[1]) * 5), sky=50.0)
                data = fine.reshape(SHAPE[0], 5, SHAPE[1], 5).mean(axis=(1, 3)) + rng.normal(0, 2, SHAPE)
                if index == 3:
                    data[60, :] += 4000.0   # satellite trail
                path = Path(tmp) / f"frame_{index:02d}.fits"
                fits.writeto(path, data.astype(np.float32))
                alignment = FrameAlignment(shift_x=shift[0], shift_y=shift[1])
                frames.append(DrizzleFrame(path, alignment))
                aligned.append(apply_alignment(data.astype(np.float32), alignment, "cubic"))
            reference = np.nanmedian(aligned, axis=0).astype(np.float32)
            result, info = drizzle_frames(frames, reference, scale=2, pixfrac=0.6)
        self.assertEqual(result.shape, (SHAPE[0] * 2, SHAPE[1] * 2))
        self.assertGreater(info["rejected_pixels"], 100)
        inner = (slice(20, 220), slice(20, 300))
        self.assertLess(abs(float(np.nanmedian(result[inner])) - 50.0), 1.0)   # surface brightness kept
        trail_row = (60 + 0.5) * 2 - 0.5
        self.assertLess(float(np.nanmedian(result[int(trail_row), 40:280])) - 50.0, 5.0)
        drizzled, stacked, offsets = [], [], []
        yy, xx = np.indices(result.shape)
        for x, y, _ in STARS[4:10]:
            u, v = (x + 0.5) * 2 - 0.5, (y + 0.5) * 2 - 0.5
            near = (xx - u) ** 2 + (yy - v) ** 2 <= 36
            weights = np.clip(result - 50.0, 0, None) * near
            offsets.append(np.hypot(np.sum(weights * xx) / weights.sum() - u, np.sum(weights * yy) / weights.sum() - v) / 2)
            drizzled.append(second_moment_fwhm(result, u, v, 8) / 2)
            stacked.append(second_moment_fwhm(reference, x, y, 4))
        self.assertLess(max(offsets), 0.1)                                 # positions within 0.1 input pixel
        self.assertLess(np.median(drizzled), 1.25 * np.median(stacked))    # drop and finer pixels add little width

    def test_header_keeps_the_sky_on_the_finer_grid(self):
        header = wcs_header(SHAPE)
        finer = drizzle_header(header, 2)
        coarse, fine = WCS(header), WCS(finer)
        for x, y in ((0, 0), (37.25, 80.5), (159, 119)):
            np.testing.assert_allclose(coarse.all_pix2world([[x, y]], 0),
                                       fine.all_pix2world([[(x + 0.5) * 2 - 0.5, (y + 0.5) * 2 - 0.5]], 0), atol=1e-9)
        self.assertEqual(finer["DRIZZLE"], 2)

    def test_options(self):
        self.assertEqual(resolve_stack_options({}, "dso")["drizzle"], 0)
        self.assertEqual(resolve_stack_options({"drizzle": 2, "drizzle_pixfrac": 0.5}, "dso")["drizzle_pixfrac"], 0.5)
        for bad in ({"drizzle": 4}, {"drizzle": 2, "drizzle_pixfrac": 1.5}):
            with self.assertRaises(ValueError):
                resolve_stack_options(bad, "dso")


class DeconvolutionTest(unittest.TestCase):
    def test_psf_is_measured_and_stars_get_sharper(self):
        rng = np.random.default_rng(6)
        stars = [(x, y, rng.uniform(4000, 12000)) for x in range(20, 150, 22) for y in range(18, 110, 22)]
        image = (star_image(SHAPE, stars, 1.8) + rng.normal(0, 3, SHAPE)).astype(np.float32)
        psf, info = measure_psf(image)
        self.assertAlmostEqual(info["fwhm"], 2.355 * 1.8, delta=0.5)
        self.assertAlmostEqual(float(psf.sum()), 1.0, places=5)
        sharp, _ = richardson_lucy(image, psf, 20)
        before = [second_moment_fwhm(image, x, y) for x, y, _ in stars[5:12]]
        after = [second_moment_fwhm(sharp, x, y) for x, y, _ in stars[5:12]]
        self.assertLess(np.median(after), 0.85 * np.median(before))
        sky = (slice(5, 12), slice(60, 100))
        self.assertLess(float(np.std(sharp[sky])), 1.3 * float(np.std(image[sky])))   # sky left alone


class StarlessTest(unittest.TestCase):
    def test_stars_separate_from_the_nebula_exactly(self):
        rng = np.random.default_rng(7)
        yy, xx = np.indices(SHAPE)
        nebula = 200.0 * np.exp(-(((xx - 80) / 40.0) ** 2 + ((yy - 60) / 30.0) ** 2))
        stars_only = star_image(SHAPE, STARS, 1.4, sky=0.0)
        planes = np.stack([nebula * gain + stars_only * star + rng.normal(0, 2, SHAPE)
                           for gain, star in ((1.0, 0.8), (0.6, 1.0), (0.4, 1.2))]).astype(np.float32)
        starless, stars, mask, info = separate_stars(planes)
        np.testing.assert_allclose(starless + stars, planes, atol=1e-3)
        self.assertGreaterEqual(info["stars"], int(0.8 * len(STARS)))
        for x, y, flux in STARS[3:12]:
            cx, cy = int(round(x)), int(round(y))
            self.assertLess(abs(float(starless[1, cy, cx]) - 0.6 * nebula[cy, cx]), 12.0)
            captured = float(stars[1, cy - 6:cy + 7, cx - 6:cx + 7].sum())
            self.assertAlmostEqual(captured / flux, 1.0, delta=0.12)
        self.assertAlmostEqual(float(starless[0, 60, 80]), float(planes[0, 60, 80]), delta=1e-3)  # nebula core untouched

        edited = edit_star_layer(stars, info["fwhm"], 1.0, 0.0, 0.0)
        x, y, _ = STARS[7]
        self.assertLess(second_moment_fwhm(edited[1], x, y, 5), second_moment_fwhm(stars[1], x, y, 5))
        haloless = edit_star_layer(stars, info["fwhm"], 0.0, 1.0, 0.0)
        ring = (np.hypot(xx - x, yy - y) > 2.5) & (np.hypot(xx - x, yy - y) < 4)
        self.assertLess(float(haloless[1][ring].sum()), 0.8 * float(stars[1][ring].sum()))
        colourful = edit_star_layer(stars, info["fwhm"], 0.0, 0.0, 1.0)
        spread = lambda layer: float(np.mean(np.abs(layer[2] - layer[0])[stars[1] > 50]))
        self.assertGreater(spread(colourful), 1.5 * spread(stars))


class StarViewTest(unittest.TestCase):
    def test_starless_processing_writes_layers_the_viewer_and_export_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            imaging = Path(tmp) / "imaging"
            imaging.mkdir()
            rng = np.random.default_rng(8)
            yy, xx = np.indices(SHAPE)
            nebula = 150.0 * np.exp(-(((xx - 80) / 40.0) ** 2 + ((yy - 60) / 30.0) ** 2))
            cube = np.stack([nebula * g + star_image(SHAPE, STARS, 1.4, sky=300.0) * s + rng.normal(0, 3, SHAPE)
                             for g, s in ((1.0, 1.0), (0.7, 1.0), (0.5, 1.0))]).astype(np.float32)
            fits.writeto(imaging / "rgb_linear.fits", cube, wcs_header(SHAPE))
            summary = process_image(imaging, {"color": "off", "starless": True, "halo_reduction": 0.3,
                                              "deconvolution": 0.5, "deconv_iterations": 10}, log=lambda _: None)
            self.assertTrue({"processed_starless", "processed_stars", "star_mask"} <= set(summary["layers"]))
            steps = [step["step"] for step in summary["steps"]]
            self.assertIn("deconvolution", steps)
            self.assertIn("star_separation", steps)
            payload = preview_payload(summary["preview"])
            self.assertIn("stars", payload)
            self.assertIn("auto_starless", payload)
            levels = payload["auto_starless"]["asinh"]
            settings = {"path": summary["preview"], "function": "asinh", "param": levels["param"],
                        "black": levels["black"], "white": levels["white"]}
            images = {}
            for mode in ("together", "separate", "starless", "stars"):
                result = render_artistic({**settings, "star_mode": mode, "star_stretch": 2.0, "star_brightness": 1.0})
                with Image.open(result["file"]) as image:
                    images[mode] = np.asarray(image, dtype=float)
            x, y = int(round(STARS[7][0])), int(round(STARS[7][1]))
            row = images["stars"].shape[0] - 1 - y
            self.assertGreater(images["stars"][row, x].mean(), 150)          # star shown on black
            self.assertLess(images["stars"][5, 5].mean(), 10)
            self.assertLess(images["starless"][row, x].mean(), images["separate"][row, x].mean())
            with self.assertRaises(ValueError):
                render_artistic({**settings, "star_mode": "galaxy"})
            tiff = render_artistic({**settings, "format": "tiff16"})
            self.assertTrue(tiff["file"].endswith(".tif"))
            raw = Path(tiff["file"]).read_bytes()
            self.assertEqual(raw[:4], b"II*\x00")
            ifd = struct.unpack("<I", raw[4:8])[0]
            entries = {struct.unpack("<H", raw[ifd + 2 + 12 * i:ifd + 4 + 12 * i])[0] for i in range(raw[ifd])}
            self.assertTrue({256, 257, 258, 262, 273, 277, 279} <= entries)
            self.assertEqual(len(raw), ifd + 2 + 12 * raw[ifd] + 4)

    def test_grey_tiff16_reads_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            ramp = np.linspace(0, 1, 50 * 40).reshape(40, 50)
            path = write_tiff16(Path(tmp) / "grey.tif", ramp)
            # Read from bytes: Pillow memory-maps an uncompressed file, and a mapped file cannot be deleted on Windows.
            with Image.open(io.BytesIO(path.read_bytes())) as image:
                data = np.asarray(image, dtype=float)
            self.assertEqual(data.shape, (40, 50))
            self.assertAlmostEqual(float(data.max()), 65535.0)
            self.assertAlmostEqual(float(data[20, 25]), round(ramp[20, 25] * 65535), delta=1)


if __name__ == "__main__":
    unittest.main()
