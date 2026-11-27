"""HCG/LCG/HDR mode folders (Lights/HCG/R/2s/...) set the camera mode, and leave the other folder inference alone.

The user's ToupTek ASCOM headers write READOUTM='Default' whatever the
conversion gain, and SGP cannot put the mode in the file name, so each mode's
frames go in a folder named HCG, LCG or HDR at any depth.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.calibration_inspect import _folder_filter
from neon_photometry.fitsio import discover_fits, infer_frame_type
from neon_photometry.imaging import infer_filter_name
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import _path_filter_name, run_calibration_pipeline

SHAPE = (40, 56)
SGP = {"GAIN": "100", "EGAIN": 1, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "CCD-TEMP": -10.0,
       "INSTRUME": "ASCOM ToupTek Camera 1", "READOUTM": "Default", "READMODE": "Default"}
PEDESTAL = {"HCG": 320.0, "LCG": 180.0}
HOT = {"HCG": ((8, 9), 500.0), "LCG": ((25, 30), 200.0)}
SKY = {"HCG": 450.0, "LCG": 150.0}
EXPOSURE = {"HCG": 2.0, "LCG": 10.0}


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**SGP, **cards})).writeto(path)
    return path


def dark(mode):
    image = np.full(SHAPE, PEDESTAL[mode], np.float32)
    (y, x), adu = HOT[mode]
    image[y, x] += adu
    return image


class FolderInferenceTest(unittest.TestCase):
    """A mode folder must not stop frame type or filter inference from reaching Lights/, R/ and so on."""

    def test_frame_type_still_comes_from_the_organizing_folder(self):
        no_type = fits.Header()
        for path, kind in (("M31/Lights/HCG/R/2s/light_001.fit", "light"), ("M31/Lights/R/HCG/light_001.fit", "light"),
                           ("Darks/HCG/dark_001.fit", "dark"), ("Bias/lcg/bias_001.fit", "bias"),
                           ("Flats/HDR/R/flat_001.fit", "flat"), ("DarkFlats/HCG/df_001.fit", "dark_flat"),
                           ("Calibration/LCG/Darks/dark_001.fit", "dark")):
            self.assertEqual(infer_frame_type(Path(path), no_type), kind, path)

    def test_filter_still_comes_from_the_header_or_a_filter_folder(self):
        for path, name in (("Lights/HCG/R/2s/x.fit", "R"), ("Lights/R/HCG/x.fit", "R"), ("Lights/HDR/Ha/x.fit", "HA"),
                           ("Lights/LCG/x.fit", "UNKNOWN"), ("Lights/HDR/x.fit", "UNKNOWN")):
            self.assertEqual(infer_filter_name(Path(path)), name, path)
            self.assertEqual(infer_filter_name(Path(path), fits.Header({"FILTER": "Green"})), "G")
        self.assertEqual(_folder_filter("/mnt/z/Flats/HCG/G/flat_001.fit"), "G")
        self.assertIsNone(_folder_filter("/mnt/z/Flats/HCG/flat_001.fit"))

    def test_discovery_classifies_the_mode_folder_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = {
                "Lights/HCG/R/2s/NGC 884_Light_0002_Red_01.fit": ("light", 2.0),
                "Lights/LCG/R/10s/NGC 884_Light_0010_Red_01.fit": ("light", 10.0),
                "Darks/HCG/NGC 884_Dark_0002_None_01.fit": ("dark", 2.0),
                "Bias/LCG/NGC 884_Bias_0000_None_01.fit": ("bias", 0.0),
                "Flats/HCG/R/NGC 884_Flat_Red_01.fit": ("flat", 0.5),
                "DarkFlats/HCG/NGC 884_DarkFlat_01.fit": ("dark_flat", 0.5),
            }
            for name, (_, seconds) in frames.items():
                # No IMAGETYP and no FILTER: the folders alone classify the frame.
                write(root / name, np.zeros(SHAPE), EXPOSURE=seconds, **{"DATE-OBS": "2026-11-28T03:00:00"})
            records = {Path(record.path).relative_to(root.resolve()).as_posix(): record for record in discover_fits(root)}
            for name, (kind, seconds) in frames.items():
                self.assertEqual((records[name].frame_type, records[name].exposure), (kind, seconds), name)
            self.assertEqual(_path_filter_name(root / "Lights/HCG/R/2s/NGC 884_Light_0002_Red_01.fit"), "R")


class ModeFolderCalibrationTest(unittest.TestCase):
    def layout(self, root, *, flats_in_mode_folder):
        """The suggested layout: Lights/<mode>/R/<s>s, Darks/<mode>, Bias/<mode>, Flats[/<mode>]/R."""
        lights, darks, biases = [], [], []
        index = 0
        for mode in ("HCG", "LCG"):
            seconds = EXPOSURE[mode]
            darks += [write(root / "Darks" / mode / f"NGC 884_Dark_{seconds:04g}_None_{i:02d}.fit", dark(mode),
                            EXPOSURE=seconds, IMAGETYP="Dark Frame") for i in range(3)]
            biases += [write(root / "Bias" / mode / f"NGC 884_Bias_0000_None_{i:02d}.fit",
                             np.full(SHAPE, PEDESTAL[mode], np.float32), EXPOSURE=0.0, IMAGETYP="Bias Frame")
                       for i in range(3)]
            for _ in range(2):
                lights.append(write(root / "Lights" / mode / "R" / f"{seconds:g}s" /
                                    f"NGC 884_2026-11-28_Light_{seconds:04g}_Red_{index:02d}.fit",
                                    dark(mode) + SKY[mode], EXPOSURE=seconds, FILTER="Red", IMAGETYP="Light Frame",
                                    **{"DATE-OBS": f"2026-11-28T0{index}:00:00"}))
                index += 1
        flat_dir = root / "Flats" / ("HCG" if flats_in_mode_folder else "") / "R"
        flats = [write(flat_dir / f"NGC 884_Flat_Red_{i:02d}.fit", np.full(SHAPE, PEDESTAL["HCG"] + 20000.0, np.float32),
                       EXPOSURE=0.5, FILTER="Red", IMAGETYP="Flat Frame", **{"DATE-OBS": "2026-11-28T12:00:00"})
                 for i in range(3)]
        return lights, darks, biases, flats

    def run_layout(self, root, **layout):
        lights, darks, biases, flats = self.layout(root, **layout)
        config = CalibrationConfig(darks, flats, lights, root / "out", biases=biases, solve_wcs=False,
                                   align_frames=False)
        logs = []
        return run_calibration_pipeline(config, log=logs.append), logs

    def test_each_light_uses_its_mode_folders_darks_and_flats_get_their_modes_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, logs = self.run_layout(root, flats_in_mode_folder=True)
            for frame in manifest["frames"]:
                mode = "HCG" if "/HCG/" in Path(frame["source"]).as_posix() else "LCG"
                calibrated = np.asarray(fits.getdata(frame["calibrated"], memmap=False), dtype=float)
                np.testing.assert_allclose(calibrated, SKY[mode], atol=1e-3, err_msg=mode)
                self.assertEqual(frame["camera_mode"], mode.lower())
                self.assertEqual(frame["filter_name"], "R")
            masters = root / "out" / "masters"
            self.assertEqual(sorted(path.name for path in masters.glob("master_*.fits")),
                             ["master_bias.fits", "master_bias_lcg.fits", "master_dark.fits",
                              "master_dark_lcg_10s.fits", "master_flat.fits"])
            self.assertEqual(fits.getheader(masters / "master_flat.fits")["FLATBIAS"], 3)   # the HCG bias
            self.assertIn("Camera mode label of master_bias_lcg.fits (biases): LCG from folder name (3)", logs)

    def test_flats_outside_a_mode_folder_are_not_given_either_modes_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, logs = self.run_layout(root, flats_in_mode_folder=False)
            self.assertEqual(fits.getheader(root / "out" / "masters" / "master_flat.fits")["FLATDCOR"], "NONE")
            self.assertTrue(any("more than one camera mode and used neither" in line for line in logs), logs)
            self.assertEqual(len(manifest["frames"]), 4)

    def test_a_mode_folder_that_disagrees_with_the_header_stops_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lights, darks, biases, flats = self.layout(root, flats_in_mode_folder=True)
            wrong = write(root / "Lights" / "LCG" / "R" / "10s" / "NGC 884_2026-11-28_Light_0010_Red_99.fit",
                          dark("LCG") + SKY["LCG"], EXPOSURE=10.0, FILTER="Red", READOUTM="HCG",
                          **{"DATE-OBS": "2026-11-28T09:00:00"})
            config = CalibrationConfig(darks, flats, lights + [wrong], root / "out", biases=biases, solve_wcs=False,
                                       align_frames=False)
            with self.assertRaisesRegex(ValueError, r"Light_0010_Red_99\.fit is in a folder named LCG, but its header "
                                                    r"records HCG \(READOUTM='HCG'\)"):
                run_calibration_pipeline(config, log=lambda _: None)
            self.assertFalse(list((root / "out" / "calibrated").glob("*.fit*")))


if __name__ == "__main__":
    unittest.main()
