import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neon_photometry.transit_submission import clean_obscode, star_name
from neon_photometry.transits import Shape, transit_flux, transit_options, write_transit_product

try:
    from test_transits import TRUE, _light_curve, _write
except ImportError:  # run as tests.test_transit_submission
    from tests.test_transits import TRUE, _light_curve, _write


def _catalogue(**overrides):
    shape = Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
    depth = 1 - transit_flux(np.array([TRUE["tc"]]), TRUE["tc"], shape, 0.39, 0.26)[0]
    values = {"planet": "TEST-1 b", "period": TRUE["period"], "period_err": 2e-6, "t0": TRUE["tc"] - 40 * TRUE["period"],
              "t0_err": 3e-4, "a_rs": shape.a, "impact": TRUE["b"], "expected_depth_ppt": depth * 1000,
              "baseline": "auto"}
    values.update(overrides)
    return values


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "output"

    def tearDown(self):
        self.tmp.cleanup()

    def _fit(self, csv_path, **body):
        options = transit_options({"csv": str(csv_path), **body})
        return write_transit_product(csv_path, prayer_bead_shifts=0, **options)

    def test_files_follow_the_formats_and_use_honest_errors(self):
        t, flux, err, airmass, segment = _light_curve(seed=3)
        # The photometry claims errors five times smaller than the real scatter.
        csv_path = _write(self.root / "photometry.csv", t, flux, err / 5, airmass, segment)
        payload = self._fit(csv_path, **_catalogue(), obscode="abc1")
        sub = payload["submission"]
        self.assertGreater(sub["error_scale"], 3.5)
        self.assertTrue(any("smaller than the real scatter" in item for item in sub["review"]))
        self.assertTrue(any("clock" in item for item in sub["manual"]))
        self.assertEqual(sub["star"], "TEST-1")
        self.assertEqual(sub["aavso_filter"], "TR")

        rows = [line.split() for line in Path(sub["files"]["varastro"]).read_text().splitlines()]
        self.assertEqual(len(rows), payload["summary"]["points"])
        self.assertTrue(all(len(row) == 3 for row in rows))
        times = np.array([float(r[0]) for r in rows])
        mags = np.array([float(r[1]) for r in rows])
        np.testing.assert_allclose(times, np.sort(t)[: times.size], atol=1e-6)
        outside = (times < payload["contacts"]["t1"]) | (times > payload["contacts"]["t4"])
        self.assertAlmostEqual(float(np.median(mags[outside])), 0.0, places=4)
        self.assertGreater(float(np.median(mags[~outside])), 0.005)       # fainter in transit

        text = Path(sub["files"]["aavso"]).read_text().splitlines()
        header = {line.split("=", 1)[0]: line.split("=", 1)[1] for line in text if line.startswith("#") and "=" in line}
        for key, value in (("#TYPE", "EXOPLANET"), ("#OBSCODE", "ABC1"), ("#DELIM", ","), ("#DATE_TYPE", "BJD_TDB"),
                           ("#STAR_NAME", "TEST-1"), ("#EXOPLANET_NAME", "TEST-1 b"), ("#MEASUREMENT_TYPE", "Rnflux"),
                           ("#FILTER", "TR"), ("#EXPOSURE_TIME", "120"),
                           ("#SOFTWARE", "Custom Python photometry pipeline")):
            self.assertEqual(header.get(key), value, key)
        self.assertIn("#DATE,DIFF,ERR,DETREND_1,DETREND_2", text)
        self.assertNotIn(",", header["#NOTES"])
        # The AAVSO guide: CMOS cameras are reported as CCD and named in the notes.
        self.assertEqual(header["#OBSTYPE"], "CCD")
        self.assertIn("CMOS camera", header["#NOTES"])
        self.assertIn("residual RMS", header["#NOTES"])
        self.assertEqual(header["#DETREND_PARAMETERS"], "AIRMASS, FITTED BASELINE")
        rows = [line.split(",") for line in text if not line.startswith("#")]
        # Database field sizes: the measurement Decimal(15,8), the error and detrend values Decimal(12,6).
        self.assertTrue(all(len(value.split(".")[1]) <= 6 for row in rows for value in row[2:]))
        self.assertTrue(all(len(row[1].split(".")[1]) <= 8 for row in rows))
        data = np.array([[float(v) for v in line.split(",")] for line in text if not line.startswith("#")])
        self.assertEqual(data.shape, (payload["summary"]["points"], 5))
        # Errors are scaled to the scatter: their median matches the residual RMS within 25%.
        residual = data[:, 1] / data[:, 4] - 1
        self.assertLess(abs(np.median(data[:, 2]) / np.std(residual[outside]) - 1), 0.25)

        report = Path(sub["report"]).read_text()
        self.assertIn("Time standard: BJD (TDB)", report)
        self.assertIn("Nothing has been uploaded", report)
        self.assertEqual(json.loads(Path(sub["report"]).with_suffix(".json").read_text())["status"], sub["status"])

    def test_good_full_transit_is_not_blocked(self):
        csv_path = _write(self.root / "photometry.csv", *_light_curve(seed=4))
        sub = self._fit(csv_path, **_catalogue())["submission"]
        self.assertEqual(sub["blockers"], [], sub["blockers"])
        self.assertIn(sub["status"], ("ready", "review"))
        self.assertTrue(any("observer code is not set" in item for item in sub["manual"]))

    def test_large_o_minus_c_blocks_as_a_likely_clock_error(self):
        csv_path = _write(self.root / "photometry.csv", *_light_curve(seed=5))
        sub = self._fit(csv_path, **_catalogue(t0=TRUE["tc"] - 40 * TRUE["period"] + 12 / 1440))["submission"]
        self.assertEqual(sub["status"], "not_ready")
        self.assertTrue(any("clock" in item and "O - C" in item for item in sub["blockers"]))

    def test_depth_far_from_the_catalogue_blocks(self):
        csv_path = _write(self.root / "photometry.csv", *_light_curve(seed=6))
        sub = self._fit(csv_path, **_catalogue(expected_depth_ppt=45.0, a_rs=None, impact=None))["submission"]
        self.assertEqual(sub["status"], "not_ready")
        self.assertTrue(any("depth differs from the catalogue" in item for item in sub["blockers"]))

    def test_utc_times_block_and_no_planet_writes_no_files(self):
        t, flux, err, airmass, segment = _light_curve(seed=7)
        csv_path = _write(self.root / "photometry.csv", t, flux, err, airmass, segment)
        with csv_path.open() as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["bjd_tdb"] = ""
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        sub = self._fit(csv_path, period=TRUE["period"])["submission"]
        self.assertEqual(sub["status"], "not_ready")
        self.assertTrue(any("not BJD_TDB" in item for item in sub["blockers"]))
        self.assertTrue(any("No planet name" in item for item in sub["blockers"]))
        self.assertEqual(sub["files"], {})
        self.assertTrue(Path(sub["report"]).exists())

    def test_binning_and_instrument_come_from_the_run_manifest(self):
        from astropy.io import fits
        csv_path = _write(self.root / "targets" / "01_T" / "photometry.csv", *_light_curve(seed=8))
        frame = self.root / "calibrated" / "f0000.fit"
        frame.parent.mkdir(parents=True)
        header = fits.Header({"XBINNING": 2, "YBINNING": 2, "INSTRUME": "Test cam", "TELESCOP": "Test scope",
                              "CREATOR": "Capture 1.0", "EGAIN": 1})
        fits.writeto(frame, np.zeros((4, 4), np.float32), header)
        (self.root / "calibration_manifest.json").write_text(json.dumps(
            {"frames": [{"source": "/elsewhere/f0000.fit", "calibrated": str(frame)}]}))
        sub = self._fit(csv_path, **_catalogue())["submission"]
        self.assertEqual(sub["observation"]["binning"], "2x2")
        text = Path(sub["files"]["aavso"]).read_text()
        self.assertIn("#BINNING=2x2", text)
        self.assertTrue(any("Capture 1.0" in item for item in sub["manual"]))
        self.assertIn("Test scope / Test cam", Path(sub["report"]).read_text(encoding="utf-8"))

    def test_names_and_codes(self):
        self.assertEqual(star_name("TOI-6034 b"), "TOI-6034")
        self.assertEqual(star_name("WASP-12b"), "WASP-12")
        self.assertEqual(star_name("HAT-P-32 b"), "HAT-P-32")
        self.assertEqual(clean_obscode(" abcd "), "ABCD")
        self.assertIsNone(clean_obscode(""))
        with self.assertRaises(ValueError):
            clean_obscode("AB CD")
        with self.assertRaises(ValueError):   # AAVSO observer codes have at most 5 characters
            clean_obscode("ABCDEF")

    def test_a_ccd_camera_is_not_called_cmos(self):
        csv_path = _write(self.root / "photometry.csv", *_light_curve(seed=9))
        sub = self._fit(csv_path, **_catalogue(), cmos=False)["submission"]
        self.assertNotIn("CMOS", Path(sub["files"]["aavso"]).read_text())


if __name__ == "__main__":
    unittest.main()
