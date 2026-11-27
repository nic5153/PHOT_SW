"""Darks that saw light, lights recalibrated after a dark is cleaned, and frames taken with the previous
filter or exposure (found on a real Double Cluster run)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.calibration import find_light_leaked_darks, remove_dark_light
from neon_photometry.imaging import settings_mismatches
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import run_calibration_pipeline

SHAPE = (512, 640)
BIAS = 500.0
CARDS = {"GAIN": 100, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "CCD-TEMP": -15.0}


def leak_pattern(shape=SHAPE):
    """Smooth, lumpy light (ADU/s) like a gap at the filter wheel lets in."""
    yy, xx = np.indices(shape)
    width = 0.27 * shape[1]
    return (8.0 * np.exp(-((xx - 0.2 * shape[1]) ** 2 + (yy - 0.78 * shape[0]) ** 2) / (2 * width ** 2))
            + 3.0 * xx / shape[1])


def hot_pixels(shape=SHAPE, seed=3):
    rng = np.random.default_rng(seed)
    rate = np.zeros(shape)
    rate[rng.integers(0, shape[0], 40), rng.integers(0, shape[1], 40)] = rng.uniform(20, 200, 40)
    return rate


def master(seconds, leak=0.0, glow=0.0, pedestal=0.0, shape=SHAPE):
    yy, xx = np.indices(shape)
    corner = glow * np.exp(-np.hypot(xx, yy) / 25.0)              # amp glow: grows with time too
    return (BIAS + pedestal + (0.05 + hot_pixels(shape) + corner + leak * leak_pattern(shape)) * seconds
            ).astype(np.float32)


class LeakDetectionTest(unittest.TestCase):
    def test_leaked_group_is_found_and_honest_darks_are_not(self):
        bias = np.full(SHAPE, BIAS, np.float32)
        header = fits.Header({"CCD-TEMP": -15.0})
        groups = [(10.0, master(10.0, leak=1.0), header), (2.0, master(2.0, leak=1.0), header), (1.0, master(1.0), header)]
        leaked = find_light_leaked_darks(groups, bias)
        self.assertEqual(set(leaked), {0, 1})
        self.assertEqual(leaked[0]["clean_exposure"], 1.0)
        honest = [(300.0, master(300.0, glow=2.0), header), (60.0, master(60.0, glow=2.0), header)]
        self.assertEqual(find_light_leaked_darks(honest, bias), {})       # amp glow grows at one rate
        offset = [(1.0, master(1.0, pedestal=3.0), header), (120.0, master(120.0), header)]
        self.assertEqual(find_light_leaked_darks(offset, bias), {})       # a pedestal is uniform
        warm = [(10.0, master(10.0, leak=1.0), fits.Header({"CCD-TEMP": 5.0})), (1.0, master(1.0), header)]
        self.assertEqual(find_light_leaked_darks(warm, bias), {})         # different temperatures: no verdict

    def test_cleaning_removes_the_light_and_keeps_hot_pixels(self):
        shape = (1080, 1920)                                          # a leak broad against 64-px blocks, as on a sensor
        bias = np.full(shape, BIAS, np.float32)
        leaked = master(10.0, leak=1.0, shape=shape)
        cleaned = remove_dark_light(leaked, bias, thermal_level=0.5)
        honest = master(10.0, shape=shape)
        hot = hot_pixels(shape) > 0
        self.assertGreater(float(np.percentile(np.abs(leaked - honest)[~hot], 99)), 70)   # the lump was there
        self.assertLess(float(np.percentile(np.abs(cleaned - honest)[~hot], 99)), 3.0)   # the lump is gone
        np.testing.assert_allclose((cleaned - bias)[hot], (honest - bias)[hot], atol=8.0)  # hot pixels kept


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**CARDS, **cards})).writeto(path)
    return path


def star_field(seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    rate = np.zeros(SHAPE)
    for x, y in rng.uniform(20, [SHAPE[1] - 20, SHAPE[0] - 20], (45, 2)):
        rate += rng.uniform(300, 3000) / (2 * np.pi * 1.7 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 11.56)
    return rate


class LeakedDarkCalibrationTest(unittest.TestCase):
    def test_lights_are_calibrated_with_the_cleaned_dark_and_redone_when_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(4)
            noise = lambda: rng.normal(0, 3.0, SHAPE)
            biases = [write(root / "bias" / f"b{i}.fits", BIAS + noise(), EXPTIME=0.0) for i in range(8)]
            darks = [write(root / "darks" / f"d10_{i}.fits", master(10.0, leak=1.0) + noise(), EXPTIME=10.0)
                     for i in range(6)]
            darks += [write(root / "darks" / f"d1_{i}.fits", master(1.0) + noise(), EXPTIME=1.0) for i in range(6)]
            flats = [write(root / "flats" / f"f{i}.fits", BIAS + 20000 + rng.normal(0, 40, SHAPE), EXPTIME=0.5,
                           FILTER="L") for i in range(5)]
            rate = star_field()
            lights = []
            for i, seconds in enumerate((10.0, 10.0, 10.0, 1.0, 1.0)):
                sky = 30.0 * seconds
                image = master(seconds) + sky + np.roll(rate, i, axis=1) * seconds + noise()
                lights.append(write(root / "lights" / f"light_{i:02d}.fits", image, EXPTIME=seconds, FILTER="L",
                                    **{"DATE-OBS": f"2026-11-10T0{i}:00:00"}))
            out = root / "out"
            logs = []
            config = CalibrationConfig(darks, flats, lights, out, biases=biases, solve_wcs=False, workflow_mode="dso")
            run_calibration_pipeline(config, log=logs.append)
            self.assertTrue(any("10 s darks saw light" in line for line in logs))
            self.assertTrue((out / "masters" / "master_dark_light_leaked.fits").exists())
            self.assertIn("DARKSRC", fits.getheader(out / "masters" / "master_dark.fits"))
            calibrated = out / "calibrated" / "light_00.fits"
            self.assertIn("DARKSRC", fits.getheader(calibrated))
            data = fits.getdata(calibrated).astype(float)
            lump, plain = data[380:420, 108:148], data[40:80, 560:600]     # where the leak was strongest vs weak
            self.assertLess(abs(np.median(lump) - np.median(plain)), 4.0)  # no negative print (it was ~90 ADU)
            # Lights calibrated before the dark was cleaned (no DARKSRC) are calibrated again.
            stale = [out / "calibrated" / f"light_{i:02d}.fits" for i in range(3)]
            for path in stale:
                with fits.open(path, mode="update") as hdul:
                    del hdul[0].header["DARKSRC"]
            logs.clear()
            run_calibration_pipeline(config, log=logs.append)
            self.assertFalse(any("skipping calibration and alignment" in line for line in logs))
            redone = [line for line in logs if "recalibrating light" in line]
            self.assertGreaterEqual(len(redone), 2)                      # the alignment reference is redone apart
            for path in stale:
                self.assertIn("DARKSRC", fits.getheader(path))
            self.assertFalse(any("light_03.fits" in line for line in redone))   # its 1 s dark never changed


class MeshBackgroundTest(unittest.TestCase):
    def test_mesh_removes_patchy_sky_and_keeps_a_cluster_glow(self):
        from neon_photometry.dso_processing import mesh_background, mesh_sky_mask
        rng = np.random.default_rng(9)
        shape = (900, 1400)
        yy, xx = np.indices(shape)
        patches = sum(amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 160.0 ** 2))
                      for cx, cy, amp in ((300, 250, 12.0), (1000, 600, -9.0), (700, 150, 7.0)))
        glow = 25.0 * np.exp(-((xx - 700) ** 2 + (yy - 500) ** 2) / (2 * 45.0 ** 2))   # a cluster core
        stars = np.zeros(shape)
        for x, y in rng.uniform([10, 10], [shape[1] - 10, shape[0] - 10], (900, 2)):
            stars += rng.uniform(200, 3000) / 18.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 5.8)
        plane = (100.0 + patches + glow + stars + rng.normal(0, 2.0, shape)).astype(np.float32)
        sky = mesh_sky_mask(plane[None])
        result = plane - mesh_background(plane, sky, 90)
        far_from_core = np.hypot(xx - 700, yy - 500) > 200
        leftover = (result - stars - glow)[far_from_core]
        self.assertLess(float(np.subtract(*np.percentile(leftover, [98, 2]))), 12.0)   # the patches (21 ADU) are gone
        core = (result - stars)[480:520, 680:720]
        self.assertGreater(float(np.median(core)), 15.0)                                # the core keeps its glow


class ColourNoiseTest(unittest.TestCase):
    def test_sky_turns_neutral_and_stars_and_glow_keep_their_colour(self):
        from neon_photometry.dso_processing import colour_noise_reduction, star_mask_and_component
        rng = np.random.default_rng(10)
        shape = (400, 500)
        yy, xx = np.indices(shape)
        star = 3000.0 / 18.0 * np.exp(-((xx - 250) ** 2 + (yy - 200) ** 2) / 5.8)
        glow = 40.0 * np.exp(-((xx - 100) ** 2 + (yy - 300) ** 2) / (2 * 30.0 ** 2))
        tint = 0.8 * np.sin(xx / 25.0)[None] * np.asarray([1.0, 0.2, -1.2])[:, None, None]   # faint coloured blotches
        colour = np.asarray([1.6, 1.0, 0.5])[:, None, None]                                    # an orange star and glow
        planes = (colour * (star + glow) + tint + rng.normal(0, 3.0, (3, *shape))).astype(np.float32)
        mask = star_mask_and_component(planes.mean(axis=0))[0]
        result, info = colour_noise_reduction(planes, 0.5, mask)
        np.testing.assert_allclose(result.mean(axis=0), planes.mean(axis=0), atol=1e-3)     # brightness untouched
        sky = (np.hypot(xx - 250, yy - 200) > 30) & (np.hypot(xx - 100, yy - 300) > 90)
        before = np.std(gaussian_tint(planes[2] - planes[0])[sky])
        after = np.std(gaussian_tint(result[2] - result[0])[sky])
        self.assertLess(after, 0.3 * before)                                                 # blotches gone
        core = (slice(197, 204), slice(247, 254))
        self.assertAlmostEqual(float(result[0][core].sum() / result[1][core].sum()), 1.6, delta=0.1)
        glow_area = (slice(290, 310), slice(90, 110))
        self.assertGreater(float(result[0][glow_area].mean() / result[2][glow_area].mean()), 2.4)


def gaussian_tint(image):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(image, 8.0)


class SettingsMismatchTest(unittest.TestCase):
    def test_previous_filter_and_previous_exposure_frames_are_found(self):
        rng = np.random.default_rng(8)
        colours = rng.uniform(0.2, 2.8, 120)
        entries = []
        for index in range(12):
            ratios = rng.normal(0, 0.02, colours.size)
            scale = rng.uniform(0.95, 1.08)
            if index == 0:
                ratios = ratios + 0.45 * (colours - 1.0)                  # through the previous filter
            if index == 6:
                scale = 0.1                                               # a 10 s frame among 1 s ones
            entries.append({"scale": scale, "matched_stars": 120, "star_log_ratios": ratios + np.log(scale)})
        reasons = settings_mismatches(entries)
        self.assertEqual(set(reasons), {0, 6})
        self.assertIn("another filter", reasons[0])
        self.assertIn("longer exposure", reasons[6])
        # The same with the odd frame as the normalization reference (all others then look shifted).
        reference = entries[0]["star_log_ratios"]
        shifted = [{**entry, "star_log_ratios": entry["star_log_ratios"] - reference} for entry in entries]
        self.assertIn(0, settings_mismatches(shifted))
        self.assertEqual(settings_mismatches(entries[1:6]), {})


if __name__ == "__main__":
    unittest.main()
