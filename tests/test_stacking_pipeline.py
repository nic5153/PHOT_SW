import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.calibration import MASTER_CALIBRATION_VERSION
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import (
    _check_calibration_inputs, _warn_cloud_output, rebuild_reviewed_calibration_products, run_calibration_pipeline,
)

SHAPE = (180, 240)
POINTS = np.array([[40, 48], [91, 34], [176, 61], [60, 118], [129, 136], [202, 125], [134, 75], [185, 156],
                   [215, 30], [28, 150], [100, 90], [160, 105], [95, 155], [25, 95]], float)
FLUXES = np.array([22000, 28000, 20000, 18000, 24000, 17000, 21000, 19000, 16000, 23000, 15000, 25000, 18500, 20500], float)
HOT = [(30, 150), (77, 20), (160, 99)]
TRANSPARENCY = (1.0, 0.8, 0.9, 1.1, 0.7, 0.95)
CARDS = {"GAIN": 100, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "INSTRUME": "SIM", "CCD-TEMP": -10.0}


def stars(shift):
    yy, xx = np.indices(SHAPE)
    image = np.zeros(SHAPE)
    for (x, y), flux in zip(POINTS - np.asarray(shift), FLUXES):
        image += flux / (2 * np.pi * 1.5 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    return image


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**CARDS, **cards})).writeto(path)
    return path


def make_dataset(root, dark_exposure=120.0, light_exposure=120.0):
    rng = np.random.default_rng(11)
    yy, xx = np.indices(SHAPE)
    response = 1 - 0.15 * ((xx - 120) ** 2 + (yy - 90) ** 2) / (120 ** 2 + 90 ** 2)
    rate = np.full(SHAPE, 2.0)
    for y, x in HOT:
        rate[y, x] = 40.0
    bias = 500.0
    biases = [write(root / "bias" / f"b{i}.fits", bias + rng.normal(0, 4, SHAPE), EXPTIME=0.0) for i in range(8)]
    darks = [write(root / "darks" / f"d{i}.fits", bias + rate * dark_exposure + rng.normal(0, 4, SHAPE),
                   EXPTIME=dark_exposure) for i in range(8)]
    flats = [write(root / "flats" / f"f{i}.fits", bias + response * 20000 + rng.normal(0, 30, SHAPE),
                   EXPTIME=0.5, FILTER="L") for i in range(6)]
    lights = []
    for i, transparency in enumerate(TRANSPARENCY):
        sky = 800 + 60 * i
        signal = response * (sky + transparency * stars((i * 1.3, -i * 0.7)))
        lights.append(write(root / "lights" / f"light_{i:02d}.fits",
                            bias + rate * light_exposure + signal + rng.normal(0, 6, SHAPE),
                            EXPTIME=light_exposure, FILTER="L", **{"DATE-OBS": f"2026-09-20T0{i}:00:00"}))
    return biases, darks, flats, lights


class StackingPipelineTest(unittest.TestCase):
    def test_dso_run_uses_bias_mask_cubic_alignment_and_weighted_normalized_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            biases, darks, flats, lights = make_dataset(root)
            out = root / "out"
            config = CalibrationConfig(darks, flats, lights, out, solve_wcs=False, workflow_mode="dso", biases=biases)
            manifest = run_calibration_pipeline(config, log=lambda _: None)
            self.assertEqual(fits.getheader(out / "masters" / "master_bias.fits")["MASTVER"], MASTER_CALIBRATION_VERSION)
            flat_header = fits.getheader(next(iter(manifest["master_flats"].values())))
            self.assertEqual(flat_header["FLATDSRC"], "BIAS")
            mask = fits.getdata(out / "masters" / "bad_pixel_mask.fits", memmap=False)
            self.assertTrue(all(mask[y, x] & 1 for y, x in HOT))
            self.assertTrue(all(fits.getheader(frame["aligned"])["ALNINTP"] == "cubic" for frame in manifest["frames"]))
            self.assertTrue(all(fits.getheader(frame["calibrated"])["NEONCOSM"] >= len(HOT) for frame in manifest["frames"]))
            self.assertIsNotNone(manifest["calibration_provenance"]["master_bias"])

            result = rebuild_reviewed_calibration_products(out, log=lambda _: None)
            self.assertEqual(result["stack_method"], "winsorized")
            frames = result["frames"]
            self.assertTrue(all(frame["stack_weight"] > 0 for frame in frames))
            self.assertAlmostEqual(max(frame["stack_weight"] for frame in frames), 1.0)
            # scale x transparency is the reference's transparency for every frame.
            products = [frame["scale"] * transparency for frame, transparency in zip(frames, TRANSPARENCY)]
            np.testing.assert_allclose(products, np.median(products), rtol=0.03)
            self.assertEqual(fits.getheader(result["imaging_products"]["channel_stacks"]["L"])["STACKMTH"], "winsorized")

    def test_parallel_calibration_matches_sequential(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            biases, darks, flats, lights = make_dataset(root)
            runs = {}
            for name, workers in (("sequential", 1), ("parallel", 2)):
                config = CalibrationConfig(darks, flats, lights, root / name, solve_wcs=False, biases=biases)
                config.parallel_workers = workers
                logs = []
                runs[name] = run_calibration_pipeline(config, log=logs.append)
                self.assertEqual(runs[name]["calibration_workers"], workers)
            self.assertTrue(any("Parallel calibrate+align: 2 worker(s)" in line for line in logs))
            for first, second in zip(runs["sequential"]["frames"], runs["parallel"]["frames"]):
                np.testing.assert_array_equal(fits.getdata(first["aligned"], memmap=False),
                                              fits.getdata(second["aligned"], memmap=False))
                self.assertEqual(first["quality_metrics"], second["quality_metrics"])
                self.assertEqual(first["included"], second["included"])
                self.assertEqual(fits.getheader(second["aligned"])["ALNINTP"], "bilinear")
            # Resume after losing two aligned checkpoints re-aligns only those frames.
            for frame in runs["parallel"]["frames"][2:4]:
                Path(frame["aligned"]).unlink()
            config = CalibrationConfig(darks, flats, lights, root / "parallel", solve_wcs=False, biases=biases)
            config.parallel_workers = 2
            logs = []
            run_calibration_pipeline(config, log=logs.append)
            self.assertEqual(sum("Resume checkpoint: reusing aligned light" in line for line in logs), 4)

    def test_dark_scaling_uses_bias_subtracted_dark(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            biases, darks, flats, lights = make_dataset(root, dark_exposure=60.0)
            config = CalibrationConfig(darks, flats, lights[:3], root / "unscaled", solve_wcs=False, align_frames=False)
            with self.assertRaisesRegex(ValueError, "Incompatible light calibration"):
                run_calibration_pipeline(config, log=lambda _: None)
            config = CalibrationConfig(darks, flats, lights[:3], root / "scaled", solve_wcs=False,
                                       align_frames=False, biases=biases)
            config.dark_scaling = True
            manifest = run_calibration_pipeline(config, log=lambda _: None)
            frame = manifest["frames"][0]
            self.assertAlmostEqual(frame["dark_scale"], 2.0)
            calibrated = fits.getdata(frame["calibrated"], memmap=False)
            for y, x in HOT:
                neighbours = np.median(calibrated[y - 2:y + 3, x - 2:x + 3])
                self.assertLess(abs(calibrated[y, x] - neighbours), 60)

    def test_old_median_masters_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "masters").mkdir()
            fits.PrimaryHDU(np.zeros((8, 8), np.float32)).writeto(root / "masters" / "master_dark.fits")
            config = CalibrationConfig([root / "dark.fits"], [], [root / "light.fits"], root)
            (root / "calibration_inputs.json").write_text(json.dumps(
                {"darks": [str((root / "dark.fits").resolve())], "flats": [], "dark_flats": [], "biases": []}))
            with self.assertRaisesRegex(ValueError, "older version"):
                _check_calibration_inputs(config, root / "masters")

    def test_output_inside_sync_folder_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            light = write(root / "light.fits", np.zeros((2160, 3840 // 8)))
            config = CalibrationConfig([], [], [light] * 300, root / "OneDrive - Sim" / "out")
            logs = []
            _warn_cloud_output(config, logs.append)
            self.assertTrue(logs and logs[0].startswith("WARNING") and "OneDrive" in logs[0] and "GB" in logs[0])
            logs.clear()
            _warn_cloud_output(CalibrationConfig([], [], [light], root / "local"), logs.append)
            self.assertEqual(logs, [])


if __name__ == "__main__":
    unittest.main()
