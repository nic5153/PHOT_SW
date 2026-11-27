"""Short star-core exposures beside long ones (per-exposure darks, HDR merge) and display stretch functions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from neon_photometry.calibration import validate_calibration_metadata
from neon_photometry.imaging import exposure_clusters, hdr_combine, hdr_merge
from neon_photometry.integration import integration_summary
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import rebuild_reviewed_calibration_products, run_calibration_pipeline
from neon_photometry.stretch import (
    STRETCH_FUNCTIONS, TARGET_BACKGROUND, auto_stretch, histogram_cdf, preview_payload, render_artistic, transfer,
)

SHAPE = (200, 260)
SATURATION = 60000.0
CARDS = {"GAIN": 100, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "CCD-TEMP": -10.0}


def scene(seed=5):
    """Star-flux rate image (ADU/s): a grid of faint and bright stars, the bright ones saturating long exposures."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    rate = np.zeros(SHAPE)
    stars = []
    for index, (x, y) in enumerate((x, y) for x in range(30, 240, 42) for y in range(30, 180, 42)):
        x, y = x + rng.uniform(-2, 2), y + rng.uniform(-2, 2)
        flux = 4000.0 if index % 5 else 100000.0     # every fifth star saturates 30 s and longer, not 5 s
        rate += flux / (2 * np.pi * 1.6 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2))
        stars.append((x, y, flux))
    return rate, stars


def exposure(rate, seconds, rng, sky=8.0):
    image = (rate + sky) * seconds + rng.normal(0, 6.0, rate.shape)
    return np.minimum(image, SATURATION).astype(np.float32)


def aperture(image, x, y, radius=7, sky=None):
    yy, xx = np.indices(image.shape)
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    return float(np.sum(image[inside] - (np.median(image) if sky is None else sky)))


class HdrMergeTest(unittest.TestCase):
    def test_exposure_clusters(self):
        self.assertEqual(exposure_clusters([10, 10, 12, 120, 100, None]), [11.0, 11.0, 11.0, 110.0, 110.0, 110.0])
        self.assertEqual(exposure_clusters([60, 64, 60]), [62.0, 62.0, 62.0])

    def test_saturated_cores_come_from_the_short_stack(self):
        rate, stars = scene()
        rng = np.random.default_rng(1)
        long = np.mean([exposure(rate, 120.0, rng) for _ in range(4)], axis=0)
        short = np.mean([exposure(rate, 5.0, rng) for _ in range(8)], axis=0)
        merged, info = hdr_merge(long, short, 120.0, 5.0)
        self.assertEqual(info["scale_method"], "stars")
        self.assertAlmostEqual(info["scale"], 24.0, delta=0.6)
        self.assertGreater(info["replaced_pixels"], 0)
        sky = float(np.median(long))
        for x, y, flux in stars:
            expected = flux * 120.0
            measured = aperture(merged, x, y, sky=sky)
            if flux > 50000:    # saturated in the long stack: restored from the short one
                self.assertLess(aperture(long, x, y, sky=sky), 0.5 * expected)
                self.assertAlmostEqual(measured / expected, 1.0, delta=0.05)
            else:               # faint stars keep the long stack's pixels
                self.assertAlmostEqual(measured / expected, 1.0, delta=0.05)
        far = (slice(0, 15), slice(0, 15))
        np.testing.assert_allclose(merged[far], long[far])

    def test_three_exposures_chain_to_the_longest_units(self):
        rate, stars = scene()
        rng = np.random.default_rng(2)
        stacks = [(seconds, np.mean([exposure(rate, seconds, rng) for _ in range(4)], axis=0)) for seconds in (300.0, 30.0, 3.0)]
        merged, steps = hdr_combine(stacks)
        self.assertEqual([(s["short_exposure"], s["long_exposure"]) for s in steps], [(3.0, 30.0), (30.0, 300.0)])
        x, y, flux = next(star for star in stars if star[2] > 50000)
        self.assertAlmostEqual(aperture(merged, x, y, sky=float(np.median(stacks[0][1]))) / (flux * 300.0), 1.0, delta=0.06)


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**CARDS, **cards})).writeto(path)
    return path


class MultiExposureCalibrationTest(unittest.TestCase):
    def test_each_exposure_gets_its_own_master_dark_and_stacks_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(3)
            rate, _ = scene()
            hot = [(40, 60), (150, 200)]
            current = np.full(SHAPE, 1.0)
            for y, x in hot:
                current[y, x] = 50.0
            bias = 500.0
            darks = [write(root / "darks" / f"d{seconds:g}_{i}.fits", bias + current * seconds + rng.normal(0, 4, SHAPE),
                           EXPTIME=seconds) for seconds in (120.0, 10.0) for i in range(5)]
            flats = [write(root / "flats" / f"f{i}.fits", bias + 20000 + rng.normal(0, 30, SHAPE), EXPTIME=0.5, FILTER="L")
                     for i in range(5)]
            lights = []
            for i, seconds in enumerate((120.0, 120.0, 120.0, 10.0, 10.0, 10.0)):
                shifted = np.roll(rate, (i % 2, i % 3), axis=(0, 1))
                image = bias + current * seconds + np.minimum((shifted + 8.0) * seconds, SATURATION - bias)
                lights.append(write(root / "lights" / f"light_{i:02d}.fits", image + rng.normal(0, 6, SHAPE),
                                    EXPTIME=seconds, FILTER="L", **{"DATE-OBS": f"2026-11-08T0{i}:00:00"}))
            with self.assertRaisesRegex(ValueError, "darks have 10, 120 s"):
                validate_calibration_metadata(darks, flats, [write(root / "odd.fits", np.zeros(SHAPE), EXPTIME=30.0)],
                                              lambda _: None)
            out = root / "out"
            logs = []
            manifest = run_calibration_pipeline(CalibrationConfig(darks, flats, lights, out, solve_wcs=False,
                                                                  workflow_mode="dso"), log=logs.append)
            self.assertEqual(set(manifest["master_darks"]), {"120", "10"})
            self.assertTrue(any("Master darks per exposure" in line for line in logs))
            for frame in manifest["frames"]:
                calibrated = fits.getdata(frame["calibrated"], memmap=False)
                for y, x in hot:
                    self.assertLess(abs(calibrated[y, x] - np.median(calibrated[y - 3:y + 4, x - 3:x + 4])), 40)
            logs.clear()
            result = rebuild_reviewed_calibration_products(out, log=logs.append)
            hdr = result["imaging_products"]["hdr"]["L"]
            self.assertEqual([group["exposure"] for group in hdr["groups"]], [10.0, 120.0])
            self.assertTrue(all(Path(group["stack"]).exists() for group in hdr["groups"]))
            header = fits.getheader(result["imaging_products"]["channel_stacks"]["L"])
            self.assertTrue(header["HDRMERGE"])
            self.assertEqual(header["EXPTIME"], 120.0)
            self.assertTrue(any(line.startswith("DSO HDR L: 10 s stack scaled") for line in logs))
            summary = integration_summary(result["frames"], reviewed=True)
            self.assertEqual([item["exposure"] for item in summary["filters"][0]["exposures"]], [10.0, 120.0])


def wcs_header(shape):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [330, 12]
    w.wcs.cdelt = [-0.0005, 0.0005]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class StretchFunctionTest(unittest.TestCase):
    def test_functions_map_zero_to_zero_and_one_to_one_monotonically(self):
        x = np.linspace(0, 1, 501)
        cdf = histogram_cdf(np.random.default_rng(0).random(5000) ** 3)
        params = {"power": 2.5, "log": 2.0, "asinh": 2.0, "mtf": 0.1}
        for function in STRETCH_FUNCTIONS:
            y = transfer(x, function, params.get(function), cdf)
            self.assertAlmostEqual(float(y[0]), 0.0, places=6, msg=function)
            self.assertAlmostEqual(float(y[-1]), 1.0, places=6, msg=function)
            self.assertTrue(np.all(np.diff(y) >= -1e-12), function)

    def test_auto_stretch_puts_the_sky_at_the_target(self):
        rng = np.random.default_rng(4)
        values = np.concatenate([rng.normal(1000, 10, 200000), 1000 + rng.exponential(3000, 2000)])
        for function in ("power", "log", "asinh", "mtf"):
            levels = auto_stretch(values, function)
            sky = (np.median(values) - levels["black"]) / (levels["white"] - levels["black"])
            self.assertAlmostEqual(float(transfer(np.asarray(sky), function, levels["param"])), TARGET_BACKGROUND,
                                   delta=0.01, msg=function)
        self.assertGreater(auto_stretch(values, "asinh")["white"], auto_stretch(values, "linear")["white"])

    def test_export_uses_the_chosen_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rate, _ = scene()
            data = (rate + 8.0).astype(np.float32)
            fits.writeto(root / "l_stack.fits", data, wcs_header(SHAPE))
            preview = str(root / "l_stack_preview.png")
            payload = preview_payload(preview)
            self.assertEqual(set(payload["auto"]), set(STRETCH_FUNCTIONS))
            means = {}
            for function in STRETCH_FUNCTIONS:
                levels = payload["auto"][function]
                result = render_artistic({"path": preview, "function": function, "param": levels["param"],
                                          "black": levels["black"], "white": levels["white"]})
                with Image.open(result["png"]) as image:
                    means[function] = float(np.mean(np.asarray(image, dtype=float)))
            self.assertGreater(means["mtf"], means["linear"])
            result = render_artistic({"path": preview, "black": 0, "white": 100, "gamma": 1.0})  # legacy request
            self.assertTrue(Path(result["png"]).exists())
            with self.assertRaises(ValueError):
                render_artistic({"path": preview, "function": "mtf", "param": 1.5, "black": 0, "white": 100})
            with self.assertRaises(ValueError):
                render_artistic({"path": preview, "function": "sine", "black": 0, "white": 100})


if __name__ == "__main__":
    unittest.main()
