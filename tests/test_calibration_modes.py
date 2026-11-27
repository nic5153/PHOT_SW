"""Lights shot in several camera modes (HCG/LCG on an IMX585) in one calibration run.

Each light must be calibrated with the darks (and bias) of its own camera mode,
never an average across modes. The frames mimic the user's SGP + ASCOM ToupTek
headers: GAIN as a string, EXPOSURE (no EXPTIME), READOUTM/READMODE='Default'.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import run_calibration_pipeline

SHAPE = (48, 64)
SGP = {"GAIN": "100", "EGAIN": 1, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "CCD-TEMP": -10.0,
       "INSTRUME": "ASCOM ToupTek Camera 1", "READOUTM": "Default", "READMODE": "Default", "FILTER": "L"}
# Same gain, offset and exposure; only the conversion-gain mode differs.
MODES = {
    "HCG": {"pedestal": 320.0, "hot": (10, 12), "hot_adu": 600.0, "sky": 500.0},
    "LCG": {"pedestal": 180.0, "hot": (30, 40), "hot_adu": 250.0, "sky": 200.0},
}


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**SGP, **cards})).writeto(path)
    return path


def dark_signal(mode, seconds=60.0):
    spec = MODES[mode]
    image = np.full(SHAPE, spec["pedestal"] + 0.01 * seconds, np.float32)
    image[spec["hot"]] += spec["hot_adu"] * seconds / 60.0
    return image


def make_run(root, *, by="folder", modes=("HCG", "LCG"), light_counts=(3, 2), dark_modes=None,
             light_exposure=60.0, dark_exposures=(60.0,)):
    """Darks of ``dark_modes`` and lights of ``modes``, told apart by READOUTM, by folder name, or not at all."""
    def place(kind, mode, name):
        if by == "folder":
            # Mixed case: the folder fallback is case-insensitive.
            return root / kind / "2026-11-20" / (mode if mode == "HCG" else mode.lower()) / name
        return root / kind / name

    def cards(mode):
        return {"READOUTM": mode} if by == "readoutm" else {}

    darks = [write(place("darks", mode, f"dark_{mode}_{seconds:g}s_{i}.fits"), dark_signal(mode, seconds),
                   EXPOSURE=seconds, IMAGETYP="Dark Frame", **cards(mode))
             for mode in (dark_modes or modes) for seconds in dark_exposures for i in range(3)]
    lights, expected = [], {}
    index = 0
    for mode, count in zip(modes, light_counts):
        for _ in range(count):
            image = dark_signal(mode, light_exposure) + MODES[mode]["sky"]
            path = write(place("lights", mode, f"light_{index:03d}.fits"), image, EXPOSURE=light_exposure,
                         IMAGETYP="Light Frame", **{"DATE-OBS": f"2026-11-21T0{index}:00:00"}, **cards(mode))
            lights.append(path)
            expected[path.name] = (mode, MODES[mode]["sky"])
            index += 1
    return darks, lights, expected


def calibrate(root, darks, lights, **options):
    config = CalibrationConfig(darks, [], lights, root / "out", solve_wcs=False, align_frames=False, **options)
    logs = []
    manifest = run_calibration_pipeline(config, log=logs.append)
    return manifest, logs


class CameraModeCalibrationTest(unittest.TestCase):
    def assert_own_mode(self, manifest, expected, masters):
        for frame in manifest["frames"]:
            name = Path(frame["source"]).name
            mode, sky = expected[name]
            calibrated = np.asarray(fits.getdata(frame["calibrated"], memmap=False), dtype=float)
            # Pedestal and hot pixel both removed: only the sky is left. An average of the
            # two modes' darks would leave +-70 ADU of pedestal and both hot pixels.
            np.testing.assert_allclose(calibrated, sky, atol=1e-3, err_msg=f"{name} ({mode})")
            self.assertEqual(frame["camera_mode"], mode.lower())
            self.assertEqual(Path(frame["master_dark_used"]).name, masters[mode])
            header = fits.getheader(frame["calibrated"])
            self.assertEqual(header["DARKMAST"], masters[mode])
            self.assertEqual(header["CAMMODE"], mode.lower())

    def test_hcg_and_lcg_told_apart_by_readout_mode_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, expected = make_run(root, by="readoutm")
            manifest, logs = calibrate(root, darks, lights)
            # The mode most lights use (HCG, 3 of 5) keeps master_dark.fits.
            masters = {"HCG": "master_dark.fits", "LCG": "master_dark_lcg_60s.fits"}
            self.assert_own_mode(manifest, expected, masters)
            self.assertEqual(set(manifest["master_darks"]), {"hcg/60", "lcg/60"})
            self.assertTrue((root / "out" / "masters" / "master_dark_lcg_60s.fits").exists())
            self.assertEqual(fits.getheader(root / "out" / "masters" / "master_dark_lcg_60s.fits")["READOUTM"], "LCG")
            records = {record["tag"]: record for record in manifest["camera_modes"]}
            self.assertEqual({tag: record["lights"] for tag, record in records.items()}, {"hcg": 3, "lcg": 2})
            self.assertEqual((records["hcg"]["mode_label"], records["hcg"]["mode_label_sources"]), ("HCG", {"header": 3}))
            self.assertTrue(any(line.startswith("Camera modes: 2") for line in logs), logs)
            self.assertTrue(any(line.startswith("Camera mode lcg:") and "master_dark_lcg_60s.fits" in line
                                for line in logs), logs)
            self.assertIn("Camera mode label of master_dark_lcg_60s.fits (60 s darks): LCG from header (3)", logs)
            self.assertEqual(fits.getheader(root / "out" / "calibrated" / "light_000.fits")["NEONMSRC"], "header")
            # A second run reuses every checkpoint: the recorded masters are still the ones in use.
            logs.clear()
            run_calibration_pipeline(CalibrationConfig(darks, [], lights, root / "out", solve_wcs=False,
                                                       align_frames=False), log=logs.append)
            self.assertTrue(any("skipping calibration and alignment" in line for line in logs), logs)

    def test_hcg_and_lcg_told_apart_by_folder_name_when_no_card_records_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, expected = make_run(root, by="folder")
            manifest, logs = calibrate(root, darks, lights)
            self.assert_own_mode(manifest, expected, {"HCG": "master_dark.fits", "LCG": "master_dark_lcg_60s.fits"})
            labels = [line for line in logs if line.startswith("Camera mode label")]
            self.assertEqual(labels[0], "Camera mode labels (HCG/LCG/HDR from a mode folder on the path, else a header "
                                        "card naming the mode): lights: HCG from folder name (3), LCG from folder name (2)")
            self.assertIn("Camera mode label of master_dark.fits (60 s darks): HCG from folder name (3)", labels)
            self.assertIn("Camera mode label of master_dark_lcg_60s.fits (60 s darks): LCG from folder name (3)", labels)
            frame = next(frame for frame in manifest["frames"] if expected[Path(frame["source"]).name][0] == "LCG")
            header = fits.getheader(frame["calibrated"])
            self.assertEqual((header["NEONMODE"], header["NEONMSRC"]), ("LCG", "folder"))
            master = fits.getheader(root / "out" / "masters" / "master_dark.fits")
            self.assertEqual((master["NEONMODE"], master["NEONMSRC"]), ("HCG", "folder"))
            records = {record["tag"]: record for record in manifest["camera_modes"]}
            self.assertEqual((records["lcg"]["mode_label"], records["lcg"]["mode_label_sources"]),
                             ("LCG", {"folder name": 3}))

    def test_each_mode_uses_its_own_bias_when_darks_are_scaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, expected = make_run(root, by="folder", light_exposure=30.0, dark_exposures=(60.0,))
            biases = [write(root / "bias" / mode / f"bias_{mode}_{i}.fits",
                            np.full(SHAPE, MODES[mode]["pedestal"], np.float32), EXPOSURE=0.0, IMAGETYP="Bias Frame")
                      for mode in ("LCG", "HCG") for i in range(3)]
            manifest, logs = calibrate(root, darks, lights, biases=biases, dark_scaling=True)
            masters = root / "out" / "masters"
            # master_bias.fits is the bias of master_dark.fits' mode, whatever order the biases came in.
            self.assertEqual(fits.getheader(masters / "master_bias.fits")["NEONMODE"], "HCG")
            self.assertEqual(fits.getheader(masters / "master_bias_lcg.fits")["NEONMODE"], "LCG")
            for frame in manifest["frames"]:
                mode, sky = expected[Path(frame["source"]).name]
                calibrated = np.asarray(fits.getdata(frame["calibrated"], memmap=False), dtype=float)
                np.testing.assert_allclose(calibrated, sky, atol=1e-2, err_msg=mode)   # hot pixel scaled by 0.5
                self.assertAlmostEqual(frame["dark_scale"], 0.5)
                bias_name = "master_bias.fits" if mode == "HCG" else "master_bias_lcg.fits"
                self.assertEqual(Path(frame["master_bias_used"]).name, bias_name)
                self.assertEqual(fits.getheader(frame["calibrated"])["BIASMAST"], bias_name)

    def test_a_light_whose_mode_has_no_darks_stops_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, _ = make_run(root, by="folder", dark_modes=("HCG",))
            with self.assertRaisesRegex(ValueError, r"has NEONMODE=LCG, dark has HCG: no darks were taken in the "
                                                    r"light's camera mode \(.*LCG \(from folder name\)\) at 60 s"):
                calibrate(root, darks, lights)
            self.assertFalse(list((root / "out" / "calibrated").glob("*.fits")))

    def test_a_light_whose_mode_lacks_its_exposure_stops_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, _ = make_run(root, by="readoutm", dark_exposures=(60.0,))
            darks = [path for path in darks if "LCG" not in path.name]
            darks += [write(root / "darks" / f"dark_LCG_30s_{i}.fits", dark_signal("LCG", 30.0), EXPOSURE=30.0,
                            READOUTM="LCG") for i in range(3)]
            with self.assertRaisesRegex(ValueError, r"light_003\.fits has EXPTIME=60, darks in camera mode "
                                                    r".*READOUTM LCG.* have 30 s\. Add darks at 60 s in that mode"):
                calibrate(root, darks, lights)

    def test_an_old_master_averaged_over_both_modes_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, _ = make_run(root, by="folder")
            masters = root / "out" / "masters"
            masters.mkdir(parents=True)
            # What an earlier version left: one master dark from all six 60 s darks, HCG and LCG together.
            averaged = (dark_signal("HCG") + dark_signal("LCG")) / 2
            fits.PrimaryHDU(averaged, fits.Header({"IMAGETYP": "MASTER DARK", "NCOMBINE": 6, "MASTVER": 2,
                                                   "EXPTIME": 60.0})).writeto(masters / "master_dark.fits")
            fits.PrimaryHDU(np.ones(SHAPE, np.float32), fits.Header({"NEONSKIP": True})).writeto(
                masters / "master_flat.fits")
            with self.assertRaisesRegex(ValueError, r"master_dark\.fits .* combined from 6 frame\(s\), but its "
                                                    r"camera-mode and exposure group now has 3.*new output directory"):
                calibrate(root, darks, lights)

    def test_a_light_whose_header_cannot_tell_the_modes_apart_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, _ = make_run(root, by="folder")
            untagged = write(root / "lights" / "loose" / "light_999.fits", dark_signal("HCG") + 500.0, EXPOSURE=60.0,
                             **{"DATE-OBS": "2026-11-21T09:00:00"})
            with self.assertRaisesRegex(ValueError, r"light_999\.fits .* matches darks of several camera modes"):
                calibrate(root, darks, lights + [untagged])


class SingleModeUnchangedTest(unittest.TestCase):
    def test_one_mode_keeps_exposure_grouping_names_and_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # No mode folder and READOUTM='Default': the frames carry no mode label, as before.
            darks, lights, expected = make_run(root, by="none", modes=("HCG",), light_counts=(3,),
                                               dark_exposures=(60.0, 10.0))
            short = write(root / "lights" / "light_010.fits", dark_signal("HCG", 10.0) + 500.0, EXPOSURE=10.0,
                          **{"DATE-OBS": "2026-11-21T08:00:00"})
            manifest, logs = calibrate(root, darks, lights + [short])
            self.assertEqual(set(manifest["master_darks"]), {"60", "10"})
            names = sorted(path.name for path in (root / "out" / "masters").glob("master_dark*.fits"))
            self.assertEqual(names, ["master_dark.fits", "master_dark_10s.fits"])
            self.assertIn("Master darks per exposure: 60 s from 3 frame(s), 10 s from 3 frame(s)", logs)
            self.assertFalse(any(line.startswith("Camera mode") for line in logs), logs)
            self.assertEqual(len(manifest["camera_modes"]), 1)
            for frame in manifest["frames"]:
                calibrated = np.asarray(fits.getdata(frame["calibrated"], memmap=False), dtype=float)
                np.testing.assert_allclose(calibrated, 500.0, atol=1e-3)
                self.assertIsNone(frame["camera_mode"])
                header = fits.getheader(frame["calibrated"])
                for card in ("CAMMODE", "NEONMODE", "NEONMSRC"):
                    self.assertNotIn(card, header)
                self.assertEqual(header["DARKMAST"], "master_dark_10s.fits" if frame["source"].endswith("light_010.fits")
                                 else "master_dark.fits")

    def test_one_mode_from_folder_names_keeps_the_usual_file_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, _ = make_run(root, by="folder", modes=("LCG",), light_counts=(2,))
            manifest, logs = calibrate(root, darks, lights)
            self.assertEqual(set(manifest["master_darks"]), {"60"})
            self.assertEqual([path.name for path in (root / "out" / "masters").glob("master_dark*.fits")],
                             ["master_dark.fits"])
            self.assertTrue(any(line.startswith("Camera mode labels") and "LCG from folder name (2)" in line
                                for line in logs), logs)
            self.assertFalse(any(line.startswith("Camera modes:") for line in logs))

    def test_darks_of_a_mode_no_light_uses_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, lights, expected = make_run(root, by="readoutm", modes=("HCG",), light_counts=(2,),
                                               dark_modes=("HCG", "LCG"))
            manifest, logs = calibrate(root, darks, lights)
            self.assertTrue(any(line.startswith("Darks in camera mode") and "READOUTM LCG" in line
                                and "not used: no lights in that mode" in line for line in logs), logs)
            self.assertEqual(set(manifest["master_darks"]), {"60"})
            for frame in manifest["frames"]:
                calibrated = np.asarray(fits.getdata(frame["calibrated"], memmap=False), dtype=float)
                np.testing.assert_allclose(calibrated, 500.0, atol=1e-3)
            self.assertEqual(fits.getheader(root / "out" / "masters" / "master_dark.fits")["READOUTM"], "HCG")


if __name__ == "__main__":
    unittest.main()
