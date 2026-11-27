"""Calibration frame inspection: master checks and raw frames against their group."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits

from neon_photometry import calibration_inspect as ci


RNG = np.random.default_rng(7)


def _blob(shape, x, y, sigma, amplitude):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def _vignetted(shape, falloff=0.2):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    r2 = ((xx - shape[1] / 2) / (shape[1] / 2)) ** 2 + ((yy - shape[0] / 2) / (shape[0] / 2)) ** 2
    return 1.0 - falloff * r2 / 2


def _write_master(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=fits.Header(cards)).writeto(path)


def _write_raw(path, data, minute, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = fits.Header({"DATE-OBS": f"2026-11-10T03:{minute:02d}:00", **cards})
    fits.PrimaryHDU(np.clip(np.round(data), 0, 65535).astype(np.uint16), header=header).writeto(path)
    return str(path)


class MasterChecks(unittest.TestCase):
    shape = (384, 512)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "output"
        masters = self.out / "masters"
        bias = 500 + RNG.normal(0, 2, self.shape)
        _write_master(masters / "master_bias.fits", bias, IMAGETYP="MASTER BIAS", NCOMBINE=50, GAIN=100)
        clean = bias + 20 + RNG.normal(0, 2, self.shape)
        hot = RNG.integers(0, clean.size, 30)
        clean.flat[hot] += 5000
        _write_master(masters / "master_dark_10s.fits", clean, IMAGETYP="MASTER DARK", NCOMBINE=25, EXPTIME=10.0,
                      GAIN=100, DARKNOIS=10.0, **{"CCD-TEMP": -10.0})
        leaked = bias + 60 + _blob(self.shape, 256, 192, 60, 40) + RNG.normal(0, 2, self.shape)
        _write_master(masters / "master_dark.fits", leaked, IMAGETYP="MASTER DARK", NCOMBINE=6, EXPTIME=30.0,
                      GAIN=100, DARKNOIS=10.0, **{"CCD-TEMP": -10.0})
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        ring = np.hypot(xx - 300, yy - 200)
        donut = 1.0 - 0.05 * ((ring > 10) & (ring < 22))
        flat = _vignetted(self.shape) * donut * (1 + RNG.normal(0, 0.003, self.shape))
        flat /= np.median(flat)
        _write_master(masters / "master_flat_r.fits", flat, NCOMBINE=20, FLATDCOR="MATCHED", FLATDSRC="BIAS",
                      FLATNBAD=0, FLATNITE="2026-11-09")
        _write_master(masters / "master_flat_g.fits", _vignetted(self.shape), NCOMBINE=4, FLATDCOR="NONE",
                      FLATDSRC="NONE")
        self.manifest = {"master_flats": {"R": str((masters / "master_flat_r.fits").resolve()),
                                          "G": str((masters / "master_flat_g.fits").resolve())}}
        self.qc = self.out / "calibration_qc"
        self.qc.mkdir(parents=True)
        self.results = {item["name"]: item for item in ci.inspect_masters(self.out, self.manifest, self.qc, log=lambda _: None)}

    def tearDown(self):
        self.tmp.cleanup()

    def titles(self, name, level=None):
        return [check["title"] for check in self.results[name]["checks"] if level is None or check["level"] == level]

    def test_leaked_dark_is_uneven_and_clean_dark_is_even(self):
        self.assertIn("Uneven signal across the sensor", self.titles("master_dark.fits", "bad"))
        self.assertEqual(self.results["master_dark.fits"]["level"], "bad")
        self.assertIn("Only 6 darks", self.titles("master_dark.fits", "warn"))
        self.assertIn("Even signal", self.titles("master_dark_10s.fits", "ok"))
        values = self.results["master_dark_10s.fits"]["values"]
        self.assertEqual(values["hot_pixels"], 30)
        self.assertAlmostEqual(values["rate"], 2.0, delta=0.05)
        self.assertEqual(self.results["master_dark_10s.fits"]["label"], "Master dark · 10 s")

    def test_flat_dust_vignetting_and_pedestal(self):
        flat = self.results["master_flat_r.fits"]
        self.assertEqual(flat["label"], "Master flat · R")
        self.assertGreaterEqual(len(flat["dust"]), 1)
        nearest = min(flat["dust"], key=lambda item: np.hypot(item["x"] - 300, item["y"] - 200))
        self.assertLess(np.hypot(nearest["x"] - 300, nearest["y"] - 200), 12)
        self.assertGreater(nearest["depth"], 0.02)  # a 5% ring, smoothed over ~8 px
        self.assertEqual(len(flat["dust"]), 1)  # no false shadows from the vignetting
        self.assertIn("Pedestal removed", self.titles("master_flat_r.fits", "ok"))
        self.assertGreater(flat["values"]["falloff"], 0.1)
        self.assertIn("Flat not dark- or bias-subtracted", self.titles("master_flat_g.fits", "warn"))
        self.assertIn("Only 4 flats", self.titles("master_flat_g.fits", "warn"))

    def test_previews_are_written_in_the_report_folder(self):
        for name in ("master_dark.fits", "master_flat_r.fits", "master_bias.fits"):
            images = self.results[name]["images"]
            for key in ("preview", "map"):
                path = Path(images[key])
                self.assertTrue(path.exists(), path)
                self.assertEqual(path.parent, self.qc.resolve())
        self.assertNotIn("master_flat.fits", self.results)  # no compatibility copy here, nothing invented

    def test_compatibility_copy_of_the_first_flat_is_skipped(self):
        masters = self.out / "masters"
        (masters / "master_flat.fits").write_bytes((masters / "master_flat_g.fits").read_bytes())
        names = [entry["path"].name for entry in ci._master_entries(self.out, self.manifest)]
        self.assertNotIn("master_flat.fits", names)
        self.assertEqual(names[:3], ["master_dark.fits", "master_dark_10s.fits", "master_bias.fits"])


class FrameChecks(unittest.TestCase):
    shape = (128, 192)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "raw"
        self.cache = Path(self.tmp.name) / "output" / "calibration_qc" / "cache"
        self.inputs = {"darks": [], "flats": [], "biases": [], "dark_flats": []}
        common = {"GAIN": 100, "OFFSET": 30, "XBINNING": 1}
        for index in range(8):
            data = 1010 + RNG.normal(0, 10, self.shape)
            cards = dict(common, EXPTIME=10.0, IMAGETYP="Dark Frame", **{"CCD-TEMP": -10.0})
            if index == 4:
                data += _blob(self.shape, 96, 64, 25, 150)  # this frame saw light
            if index == 5:
                cards["CCD-TEMP"] = -7.0
            if index == 6:
                cards["GAIN"] = 120
            self.inputs["darks"].append(_write_raw(root / "Darks" / f"dark_{index:02d}.fit", data, index, **cards))
        for index in range(6):
            self.inputs["biases"].append(_write_raw(root / "Bias" / f"bias_{index:02d}.fit",
                                                    1000 + RNG.normal(0, 5, self.shape), 20 + index,
                                                    **common, EXPTIME=0.0, IMAGETYP="Bias Frame"))
        vignette = _vignetted(self.shape)
        for index in range(8):
            level = 500 if index == 0 else 20000
            data = 1000 + level * vignette * (1 + RNG.normal(0, 0.01, self.shape))
            if index == 3:
                data[:64, :96] = 1000 + (data[:64, :96] - 1000) * 0.88  # a shadow over one corner
            cards = dict(common, EXPTIME=1.5, FILTER="Red", IMAGETYP="Flat Frame")
            if index == 5:
                cards["FILTER"] = "Green"  # in the R folder: header and folder disagree
            self.inputs["flats"].append(_write_raw(root / "Flats" / "R" / f"flat_{index:02d}.fit", data, 30 + index, **cards))
        self.groups = {group["label"]: group for group in ci.analyse_frames(self.inputs, self.cache, log=lambda _: None)}

    def tearDown(self):
        self.tmp.cleanup()

    def frame(self, group, name):
        return next(frame for frame in self.groups[group]["frames"] if frame["name"] == name)

    def flags(self, group, name):
        return " | ".join(flag["text"] for flag in self.frame(group, name)["flags"])

    def test_groups(self):
        self.assertEqual(sorted(self.groups), ["Biases · gain 100 · offset 30", "Darks · 10 s", "Flats · G", "Flats · R"])
        self.assertEqual(self.groups["Darks · 10 s"]["count"], 8)
        self.assertEqual(self.groups["Flats · R"]["count"], 7)

    def test_dark_frame_outliers(self):
        self.assertIn("Uneven by", self.flags("Darks · 10 s", "dark_04.fit"))
        self.assertIn("above the group median", self.flags("Darks · 10 s", "dark_04.fit"))
        self.assertIn("Sensor at -7.0 °C", self.flags("Darks · 10 s", "dark_05.fit"))
        self.assertIn("Gain 120", self.flags("Darks · 10 s", "dark_06.fit"))
        self.assertEqual(self.frame("Darks · 10 s", "dark_06.fit")["level_flag"], "bad")
        for name in ("dark_00.fit", "dark_01.fit", "dark_02.fit", "dark_07.fit"):
            self.assertEqual(self.frame("Darks · 10 s", name)["flags"], [], name)
        self.assertEqual(self.groups["Darks · 10 s"]["flagged"], 3)
        self.assertTrue(any(check["title"] == "3 of 8 frames flagged" for check in self.groups["Darks · 10 s"]["checks"]))

    def test_flat_frame_outliers(self):
        first = self.flags("Flats · R", "flat_00.fit")
        self.assertIn("far too faint", first)
        self.assertIn("first frame of its sequence", first)
        self.assertIn("Shape differs", self.flags("Flats · R", "flat_03.fit"))
        self.assertEqual(self.frame("Flats · R", "flat_03.fit")["level_flag"], "bad")
        for name in ("flat_01.fit", "flat_02.fit", "flat_04.fit", "flat_07.fit"):
            self.assertEqual(self.frame("Flats · R", name)["flags"], [], name)
        lone = self.groups["Flats · G"]
        self.assertTrue(any(check["title"] == "Only one frame" for check in lone["checks"]))
        self.assertIn("in a R folder", self.flags("Flats · G", "flat_05.fit"))
        fraction = self.frame("Flats · R", "flat_01.fit")["level_fraction"]
        self.assertGreater(fraction, 0.25)
        self.assertLess(fraction, 0.40)

    def test_biases_and_group_stats(self):
        biases = self.groups["Biases · gain 100 · offset 30"]
        self.assertEqual(biases["flagged"], 0)
        stats = dict(map(tuple, self.groups["Darks · 10 s"]["stats"]))
        self.assertEqual(stats["Exposure"], "10 s")
        self.assertIn("Dark current", stats)  # rate from the matching biases
        self.assertAlmostEqual(self.groups["Darks · 10 s"]["rate"], 1.0, delta=0.5)

    def test_measurements_are_cached(self):
        path = self.inputs["darks"][0]
        with mock.patch.object(ci, "_read_raw", side_effect=AssertionError("re-read")):
            stats, blocks = ci.measure_frame(path, "dark", self.cache)
        self.assertEqual(stats["name"], "dark_00.fit")
        self.assertEqual(blocks.shape, (8, 12))
        Path(path).touch()  # a changed file is measured again
        with mock.patch.object(ci, "_read_raw", side_effect=OSError("re-read")):
            with self.assertRaises(OSError):
                ci.measure_frame(path, "dark", self.cache)


class GroupLightLeak(unittest.TestCase):
    shape = (128, 192)

    def test_whole_group_that_saw_light(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = {"darks": [], "biases": []}
            common = {"GAIN": 100, "OFFSET": 30, "IMAGETYP": "Dark Frame", "CCD-TEMP": -10.0}
            for index in range(5):
                inputs["darks"].append(_write_raw(root / "d10" / f"a{index}.fit", 1010 + RNG.normal(0, 8, self.shape),
                                                  index, EXPTIME=10.0, **common))
                leaked = 1030 + 300 + _blob(self.shape, 60, 50, 30, 80) + RNG.normal(0, 8, self.shape)
                inputs["darks"].append(_write_raw(root / "d30" / f"b{index}.fit", leaked, 10 + index,
                                                  EXPTIME=30.0, **common))
                inputs["biases"].append(_write_raw(root / "bias" / f"c{index}.fit", 1000 + RNG.normal(0, 5, self.shape),
                                                   20 + index, GAIN=100, OFFSET=30, EXPTIME=0.0))
            groups = {group["label"]: group for group in ci.analyse_frames(inputs, None, log=lambda _: None)}
        leaked, clean = groups["Darks · 30 s"], groups["Darks · 10 s"]
        self.assertEqual(leaked["flagged"], 0)  # every frame alike: nothing stands out frame by frame
        self.assertEqual(leaked["level"], "bad")
        self.assertIn("These darks saw light", [check["title"] for check in leaked["checks"]])
        self.assertNotIn("bad", [check["level"] for check in clean["checks"]])


class Helpers(unittest.TestCase):
    def test_midmean_follows_small_shifts_in_quantized_data(self):
        base = np.round(RNG.normal(1000, 20, 200_000) / 16) * 16  # 12-bit data stored in 16-ADU steps
        shifted = np.round((RNG.normal(1000, 20, 200_000) + 4) / 16) * 16
        # The median moves in whole 16-ADU steps (0 or 16 for a 4 ADU shift); the midmean follows it.
        self.assertIn(abs(float(np.median(shifted) - np.median(base))), (0.0, 16.0))
        self.assertAlmostEqual(float(ci._midmean(shifted) - ci._midmean(base)), 4.0, delta=1.0)

    def test_full_scale_from_the_stored_integers(self):
        self.assertEqual(ci._full_scale(fits.Header({"BITPIX": 16, "BZERO": 32768})), 65535)
        self.assertEqual(ci._full_scale(fits.Header({"BITPIX": 16})), 32767)
        self.assertIsNone(ci._full_scale(fits.Header({"BITPIX": -32})))
        self.assertEqual(ci._full_scale(fits.Header({"BITPIX": -32, "SATURATE": 60000})), 60000)


class EndToEnd(unittest.TestCase):
    def test_report_is_written_and_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            shape = (128, 192)
            _write_master(out / "masters" / "master_dark.fits", 1010 + RNG.normal(0, 2, shape), NCOMBINE=20,
                          EXPTIME=10.0, DARKNOIS=10.0)
            darks = [_write_raw(Path(tmp) / "raw" / f"d{index}.fit", 1010 + RNG.normal(0, 10, shape), index,
                                EXPTIME=10.0) for index in range(4)]
            (out / "calibration_manifest.json").write_text(json.dumps({"darks": darks, "flats": []}))
            lines = []
            report = ci.run_calibration_inspection({"output_dir": str(out), "darks": ["ignored.fit"]}, lines.append)
            self.assertEqual(report["kind"], "calibration_inspection")
            self.assertEqual(report["source"], "run")  # the run's manifest wins over the selection
            self.assertEqual(report["summary"]["frames"], 4)
            self.assertEqual(report["summary"]["masters"], 1)
            saved = ci.load_report(out)
            self.assertEqual(saved["created"], report["created"])
            self.assertTrue(any(line.startswith("Calibration inspection complete") for line in lines))
            json.dumps(saved, allow_nan=False)

    def test_selection_is_used_before_a_run_and_nothing_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            darks = [_write_raw(Path(tmp) / "raw" / f"d{index}.fit", 1000 + RNG.normal(0, 10, (64, 96)), index,
                                EXPTIME=5.0) for index in range(3)]
            report = ci.run_calibration_inspection({"output_dir": str(out), "darks": darks}, lambda _: None)
            self.assertEqual(report["source"], "selection")
            self.assertEqual(report["masters"], [])
            with self.assertRaises(ValueError):
                ci.run_calibration_inspection({"output_dir": str(Path(tmp) / "empty")}, lambda _: None)
            with self.assertRaises(ValueError):
                ci.run_calibration_inspection({"output_dir": ""}, lambda _: None)


if __name__ == "__main__":
    unittest.main()
