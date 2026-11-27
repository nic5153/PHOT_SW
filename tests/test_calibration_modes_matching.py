"""The camera-mode key and mode-aware matching of darks, biases and dark flats."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.calibration import (
    bias_matches,
    camera_mode,
    create_master_bias,
    create_master_flat,
    frame_header,
    group_by_mode,
    match_camera_mode,
    mode_tags,
    validate_calibration_metadata,
    with_frame_mode,
)

SHAPE = (32, 40)
SGP = {"GAIN": "100", "OFFSET": 50, "XBINNING": 1, "YBINNING": 1, "INSTRUME": "ASCOM ToupTek Camera 1",
       "READOUTM": "Default", "READMODE": "Default", "CCD-TEMP": -10.0}


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**SGP, **cards})).writeto(path)
    return path


class CameraModeKeyTest(unittest.TestCase):
    def test_gain_as_string_or_number_is_one_mode(self):
        as_text = camera_mode(fits.Header({**SGP, "GAIN": "100"}))
        as_number = camera_mode(fits.Header({**SGP, "GAIN": 100.0}))
        self.assertEqual(as_text, as_number)
        self.assertIn("gain 100", as_text.label())
        self.assertNotEqual(as_text, camera_mode(fits.Header({**SGP, "GAIN": "0"})))
        self.assertEqual(as_text.differences(camera_mode(fits.Header({**SGP, "GAIN": "0"}))), ["GAIN 100 vs 0"])

    def test_readout_mode_card_is_part_of_the_mode(self):
        hcg, lcg = fits.Header({**SGP, "READOUTM": "HCG"}), fits.Header({**SGP, "READOUTM": "LCG"})
        self.assertFalse(bias_matches(hcg, lcg))
        self.assertTrue(bias_matches(hcg, fits.Header({**SGP, "READOUTM": "hcg "})))
        unrecorded = fits.Header({key: value for key, value in SGP.items() if key != "READOUTM"})
        self.assertTrue(bias_matches(hcg, unrecorded))    # a card only one side records cannot tell them apart

    def test_mode_folder_sets_the_mode_label(self):
        header = fits.Header(SGP)
        labelled = with_frame_mode(header, Path("/mnt/z/M31/hcg/light_001.fits"))
        self.assertEqual((labelled["NEONMODE"], labelled["NEONMSRC"]), ("HCG", "folder"))
        self.assertEqual(with_frame_mode(header, Path("Z:/M31/LCG/2026-11-20/light_001.fits"))["NEONMODE"], "LCG")
        self.assertNotIn("NEONMODE", with_frame_mode(header, Path("/mnt/z/M31/lights/light_001.fits")))
        self.assertNotIn("NEONMODE", header)                                                       # the original is unchanged
        self.assertEqual(camera_mode(with_frame_mode(header, Path("/d/HDR/x.fits"))).mode_label, "HDR")
        self.assertIn("HDR (from folder name)", camera_mode(with_frame_mode(header, Path("/d/HDR/x.fits"))).label())

    def test_header_card_naming_the_mode_is_used_when_no_folder_does(self):
        for cards, label in (({"READOUTM": "HCG"}, "HCG"), ({"READMODE": "LCG mode"}, "LCG"),
                             ({"READOUTM": "High Conversion Gain"}, "HCG"), ({"HCG": False}, "LCG"),
                             ({"HCG": "T"}, "HCG"), ({"HDR": True}, "HDR")):
            labelled = with_frame_mode(fits.Header({**SGP, **cards}), Path("/data/lights/x.fits"))
            self.assertEqual((labelled["NEONMODE"], labelled["NEONMSRC"]), (label, "header"), cards)
        # 'Default' (what the ToupTek ASCOM driver writes) and unrelated readout modes name nothing.
        for cards in ({}, {"READOUTM": "Fast"}, {"HDR": False}, {"READOUTM": "HCGX"}):
            self.assertNotIn("NEONMODE", with_frame_mode(fits.Header({**SGP, **cards}), Path("/data/lights/x.fits")))

    def test_a_folder_that_disagrees_with_the_header_stops(self):
        with self.assertRaisesRegex(ValueError, r"x\.fits is in a folder named LCG, but its header records HCG "
                                                r"\(READOUTM='High Conversion Gain'\)"):
            with_frame_mode(fits.Header({**SGP, "READOUTM": "High Conversion Gain"}), Path("/data/LCG/x.fits"))
        agreeing = with_frame_mode(fits.Header({**SGP, "HCG": True}), Path("/data/HCG/x.fits"))
        self.assertEqual((agreeing["NEONMODE"], agreeing["NEONMSRC"]), ("HCG", "folder"))

    def test_frames_differing_only_in_recorded_cards_stay_one_mode(self):
        full = fits.Header(SGP)
        sparse = fits.Header({key: value for key, value in SGP.items() if key not in ("INSTRUME", "READMODE")})
        self.assertEqual(len(group_by_mode([("a", full), ("b", sparse)])), 1)
        hcg, lcg = fits.Header({**SGP, "NEONMODE": "HCG"}), fits.Header({**SGP, "NEONMODE": "LCG"})
        groups = group_by_mode([("a", hcg), ("b", lcg), ("c", hcg)])
        self.assertEqual([items for _, items in groups], [["a", "c"], ["b"]])
        modes = [mode for mode, _ in groups]
        self.assertEqual(match_camera_mode(camera_mode(lcg), modes), [modes[1]])
        self.assertEqual(len(match_camera_mode(camera_mode(full), modes)), 2)   # cannot tell HCG from LCG

    def test_mode_tags_name_what_differs(self):
        hcg, lcg = camera_mode(fits.Header({**SGP, "NEONMODE": "HCG"})), camera_mode(fits.Header({**SGP, "NEONMODE": "LCG"}))
        self.assertEqual(mode_tags([hcg, lcg]), {hcg: "hcg", lcg: "lcg"})
        high, low = camera_mode(fits.Header({**SGP, "GAIN": "100"})), camera_mode(fits.Header({**SGP, "GAIN": "0"}))
        self.assertEqual(mode_tags([high, low]), {high: "gain100", low: "gain0"})
        self.assertEqual(mode_tags([high]), {high: ""})


class ModeValidationTest(unittest.TestCase):
    def frames(self, root):
        darks = [write(root / "darks" / mode / f"d{i}.fits", np.full(SHAPE, level), EXPOSURE=60.0)
                 for mode, level in (("HCG", 320.0), ("LCG", 180.0)) for i in range(2)]
        lights = [write(root / "lights" / mode / "l.fits", np.full(SHAPE, 900.0), EXPOSURE=60.0) for mode in ("HCG", "LCG")]
        return darks, lights

    def test_one_master_dark_needs_one_mode_and_per_mode_masters_accept_several(self):
        with tempfile.TemporaryDirectory() as tmp:
            darks, lights = self.frames(Path(tmp))
            # Same gain, offset and exposure: before modes were compared these were averaged into one master.
            with self.assertRaisesRegex(ValueError, r"Incompatible dark calibration: .* camera mode \(NEONMODE LCG vs HCG\)"):
                validate_calibration_metadata(darks, [], lights, lambda _: None)
            validate_calibration_metadata(darks, [], lights, lambda _: None, per_mode_masters=True)

    def test_offset_shift_still_matches_a_light_to_its_own_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            darks, _ = self.frames(Path(tmp))
            light = write(Path(tmp) / "lights" / "LCG" / "off.fits", np.full(SHAPE, 900.0), EXPOSURE=60.0, OFFSET=100)
            with self.assertRaisesRegex(ValueError, "OFFSET=100"):
                validate_calibration_metadata(darks[2:], [], [light], lambda _: None)
            validate_calibration_metadata(darks, [], [light], lambda _: None, per_mode_masters=True,
                                          allow_offset_shift=True)

    def test_temperature_is_compared_with_the_lights_own_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks = [write(root / "darks" / "HCG" / "d.fits", np.zeros(SHAPE), EXPOSURE=60.0, **{"CCD-TEMP": -10.0}),
                     write(root / "darks" / "LCG" / "d.fits", np.zeros(SHAPE), EXPOSURE=60.0, **{"CCD-TEMP": 0.0})]
            lights = [write(root / "lights" / "HCG" / "l.fits", np.zeros(SHAPE), EXPOSURE=60.0, **{"CCD-TEMP": -10.0}),
                      write(root / "lights" / "LCG" / "l.fits", np.zeros(SHAPE), EXPOSURE=60.0, **{"CCD-TEMP": 0.0})]
            logs = []
            validate_calibration_metadata(darks, [], lights, logs.append, per_mode_masters=True)
            self.assertEqual(logs, [])


class ModeAwareFlatsTest(unittest.TestCase):
    def flat_pattern(self):
        yy, xx = np.indices(SHAPE)
        return 0.8 + 0.4 * xx / (SHAPE[1] - 1) + 0.1 * yy / (SHAPE[0] - 1)

    def test_dark_flats_and_biases_come_from_the_flats_own_readout_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pattern = self.flat_pattern()
            pedestal = {"HCG": 320.0, "LCG": 100.0}
            flats = [write(root / "flats" / f"f{i}.fits", pedestal["HCG"] + 1000.0 * pattern, EXPOSURE=0.5,
                           READOUTM="HCG", FILTER="L") for i in range(3)]
            dark_flats = [write(root / "darkflats" / f"df_{mode}_{i}.fits", np.full(SHAPE, level), EXPOSURE=0.5,
                                READOUTM=mode) for mode, level in pedestal.items() for i in range(3)]
            expected = pattern / np.median(pattern)
            zeros = np.zeros(SHAPE, np.float32)
            flat = create_master_flat(flats, zeros, lambda _: None, dark_flat_paths=dark_flats)
            np.testing.assert_allclose(flat, expected, rtol=1e-4)      # LCG dark flats mixed in would bend it
            biases = [(np.full(SHAPE, level, np.float32), fits.Header({**SGP, "READOUTM": mode, "NAXIS1": SHAPE[1],
                                                                       "NAXIS2": SHAPE[0]}))
                      for mode, level in (("LCG", pedestal["LCG"]), ("HCG", pedestal["HCG"]))]
            provenance = {}
            flat = create_master_flat(flats, zeros, lambda _: None, biases=biases, provenance=provenance)
            np.testing.assert_allclose(flat, expected, rtol=1e-4)
            self.assertEqual(provenance["FLATBIAS"], 3)

    def test_a_flat_that_cannot_tell_two_modes_dark_flats_apart_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flats = [write(root / "flats" / "f.fits", 20000.0 + np.zeros(SHAPE), EXPOSURE=0.5)]
            dark_flats = [write(root / "darkflats" / mode / f"df{i}.fits", np.full(SHAPE, 300.0), EXPOSURE=0.5)
                          for mode in ("HCG", "LCG") for i in range(2)]
            with self.assertRaisesRegex(ValueError, "matches dark flats of several camera modes"):
                create_master_flat(flats, np.zeros(SHAPE, np.float32), lambda _: None, dark_flat_paths=dark_flats)
            # One mode's dark flats suit an unlabelled flat.
            flat = create_master_flat(flats, np.zeros(SHAPE, np.float32), lambda _: None,
                                      dark_flat_paths=[path for path in dark_flats if "HCG" in path.parts])
            np.testing.assert_allclose(flat, 1.0)

    def test_an_unlabelled_flat_beside_two_modes_biases_is_not_bias_subtracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pattern = self.flat_pattern()
            flats = [write(root / "Flats" / "R" / f"f{i}.fits", 300.0 + 1000.0 * pattern, EXPOSURE=0.5, FILTER="R")
                     for i in range(3)]
            biases = [(np.full(SHAPE, level, np.float32), with_frame_mode(fits.Header(
                {**SGP, "NAXIS1": SHAPE[1], "NAXIS2": SHAPE[0]}), Path(f"/data/Bias/{mode}/b.fits")))
                for mode, level in (("HCG", 300.0), ("LCG", 100.0))]
            logs, provenance = [], {}
            create_master_flat(flats, np.zeros(SHAPE, np.float32), logs.append, biases=biases, provenance=provenance)
            self.assertEqual(provenance["FLATDCOR"], "NONE")
            self.assertTrue(any(line.startswith("WARNING: 3 flat check(s) found a dark or bias in more than one "
                                                "camera mode") and "HCG | LCG" in line for line in logs), logs)
            # In its mode's folder the flat gets that mode's bias.
            labelled = [write(root / "Flats" / "HCG" / "R" / f"f{i}.fits", 300.0 + 1000.0 * pattern, EXPOSURE=0.5,
                              FILTER="R") for i in range(3)]
            provenance = {}
            flat = create_master_flat(labelled, np.zeros(SHAPE, np.float32), lambda _: None, biases=biases,
                                      provenance=provenance)
            self.assertEqual(provenance["FLATBIAS"], 3)
            np.testing.assert_allclose(flat, pattern / np.median(pattern), rtol=1e-4)

    def test_master_bias_refuses_mixed_readout_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            biases = [write(root / "bias" / f"b_{mode}.fits", np.full(SHAPE, 300.0), EXPOSURE=0.0, READOUTM=mode)
                      for mode in ("HCG", "LCG")]
            with self.assertRaisesRegex(ValueError, r"Bias frames mix camera settings: .*READOUTM LCG vs HCG"):
                create_master_bias(biases, lambda _: None)
            self.assertEqual(frame_header(biases[0])["READOUTM"], "HCG")


if __name__ == "__main__":
    unittest.main()
