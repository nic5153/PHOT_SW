"""HCG and LCG lights of one filter and exposure stack together instead of being dropped.

Conversion gain changes a frame's ADU scale: the same sky and stars read
several times higher in HCG than in LCG. Quality review and the stack's
"taken with other settings" check must compare a frame only with its own mode;
stack normalization then scales every frame to the reference.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.imaging import settings_mismatches
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import (
    _apply_sequence_frame_quality_flags,
    rebuild_reviewed_calibration_products,
    run_calibration_pipeline,
)

SHAPE = (192, 256)
SGP = {"GAIN": "100", "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "CCD-TEMP": -10.0,
       "INSTRUME": "ASCOM ToupTek Camera 1", "READOUTM": "Default", "READMODE": "Default", "FILTER": "L"}
ADU_SCALE = {"HCG": 3.0, "LCG": 1.0}      # ADU per photon: HCG reads 3x higher
PEDESTAL = {"HCG": 320.0, "LCG": 180.0}


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**SGP, **cards})).writeto(path)
    return path


def star_field(seed=2):
    """Photon rate (per second): a grid of isolated stars (normalization uses isolated ones) on a 4/s sky."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    rate = np.full(SHAPE, 4.0)
    for x in range(28, SHAPE[1] - 20, 40):
        for y in range(28, SHAPE[0] - 20, 40):
            x0, y0 = x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)
            rate += rng.uniform(150, 600) / (2 * np.pi * 1.7 ** 2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2)
                                                                          / (2 * 1.7 ** 2))
    return rate


class ModeAwareMismatchTest(unittest.TestCase):
    def test_another_modes_adu_scale_is_not_a_longer_exposure(self):
        # Six LCG frames scaled to an LCG reference, three HCG frames reading 3x brighter.
        normalization = [{"scale": 1.0, "matched_stars": 40}] * 6 + [{"scale": 1 / 3, "matched_stars": 40}] * 3
        self.assertEqual(set(settings_mismatches(normalization)), {6, 7, 8})     # one mode assumed: dropped
        modes = ["lcg"] * 6 + ["hcg"] * 3
        self.assertEqual(settings_mismatches(normalization, modes), {})
        # A frame really brighter than the rest of its own mode is still caught, and named.
        brighter = list(normalization)
        brighter[2] = {"scale": 0.5, "matched_stars": 40}
        reasons = settings_mismatches(brighter, modes)
        self.assertEqual(set(reasons), {2})
        self.assertIn("(camera mode lcg)", reasons[2])


class ModeAwareQualityTest(unittest.TestCase):
    def products(self, root, with_modes):
        products = []
        for index in range(9):
            mode = "HCG" if index >= 6 else "LCG"
            aligned = write(root / f"aligned_{with_modes}" / f"light_{index}.fits", np.zeros((16, 16)))
            scale = ADU_SCALE[mode]
            products.append({
                "aligned": str(aligned), "filter_name": "L", "exposure": 30.0,
                "camera_mode": mode.lower() if with_modes else None,
                "quality_metrics": {"quality_version": 2, "background_median": 120.0 * scale,
                                    "background_std": 11.0 * scale, "detected_sources": 60.0, "median_fwhm": 3.0,
                                    "stellar_flux": 9000.0 * scale},
            })
        return products

    def test_frames_are_judged_against_their_own_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixed = _apply_sequence_frame_quality_flags(root, self.products(root, with_modes=False))
            self.assertTrue(all(not product["included"] for product in mixed[6:]))          # HCG read as outliers
            self.assertIn("background_level_outlier", mixed[6]["quality_flags"])
            apart = _apply_sequence_frame_quality_flags(root, self.products(root, with_modes=True))
            self.assertEqual([product["quality_flags"] for product in apart], [[]] * 9)
            self.assertTrue(all(product["included"] for product in apart))


class MixedModeStackTest(unittest.TestCase):
    def test_hcg_and_lcg_lights_of_one_filter_and_exposure_are_all_stacked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            rate, seconds = star_field(), 30.0
            darks, lights = [], []
            for mode, count in (("LCG", 6), ("HCG", 3)):
                darks += [write(root / "Darks" / mode / f"dark_{i}.fit",
                                PEDESTAL[mode] + rng.normal(0, 2.0, SHAPE), EXPOSURE=seconds) for i in range(3)]
                for _ in range(count):
                    index = len(lights)
                    image = PEDESTAL[mode] + ADU_SCALE[mode] * rate * seconds + rng.normal(0, 4.0, SHAPE)
                    lights.append(write(root / "Lights" / mode / "L" / f"light_{index:02d}.fit", image,
                                        EXPOSURE=seconds, **{"DATE-OBS": f"2026-11-28T0{index}:00:00"}))
            out = root / "out"
            manifest = run_calibration_pipeline(CalibrationConfig(darks, [], lights, out, solve_wcs=False,
                                                                  align_frames=False, workflow_mode="dso"),
                                                log=lambda _: None)
            modes = {Path(frame["source"]).parent.parent.name: frame["camera_mode"] for frame in manifest["frames"]}
            self.assertEqual(modes, {"HCG": "hcg", "LCG": "lcg"})
            self.assertEqual([frame["quality_flags"] for frame in manifest["frames"]], [[]] * 9)
            self.assertEqual(manifest["stacked_frame_count"], 9)
            logs = []
            result = rebuild_reviewed_calibration_products(out, log=logs.append)
            imaging = result["imaging_products"]
            self.assertIsNone(imaging["left_out_frames"], logs)
            self.assertEqual(imaging["filter_frame_counts"], {"L": 9})
            self.assertEqual(fits.getheader(imaging["channel_stacks"]["L"])["NCOMBINE"], 9)
            scales = {}
            for frame in result["frames"]:
                scales.setdefault(frame["camera_mode"], []).append(frame["scale"])
            # Normalization put both modes on the reference's scale: HCG frames scaled by about 1/3 against LCG.
            self.assertAlmostEqual(np.median(scales["hcg"]) / np.median(scales["lcg"]), 1 / 3, delta=0.02)
            # The stack is in the reference frame's units: its sky is that mode's 4/s x 30 s.
            reference_mode = min(scales, key=lambda mode: abs(np.median(scales[mode]) - 1.0))
            stack = np.asarray(fits.getdata(imaging["channel_stacks"]["L"], memmap=False), dtype=float)
            self.assertLess(abs(np.median(stack) / (ADU_SCALE[reference_mode.upper()] * 4.0 * seconds) - 1.0), 0.05)


if __name__ == "__main__":
    unittest.main()
