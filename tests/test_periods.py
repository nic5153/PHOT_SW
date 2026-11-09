import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neon_photometry.periods import (
    analyse,
    period_search_options,
    sibling_check_csvs,
    write_period_search_product,
)

COLUMNS = ["frame", "filter_name", "jd", "bjd_tdb", "relative_aperture_flux", "relative_aperture_flux_err",
           "relative_psf_flux", "relative_psf_flux_err", "target_saturated", "frame_fwhm", "target_background",
           "target_neighbours", "psf_method", "airmass", "sky_flag"]


def _superhump(phase):
    """Fast rise, slow decline (magnitudes: negative = brighter), 0.2 mag full amplitude."""
    phase = phase % 1.0
    return np.where(phase < 0.3, -0.1 + 0.2 * phase / 0.3 - 0.1, 0.1 - 0.2 * (phase - 0.3) / 0.7) * -1


def _night_times(starts, hours, cadence_min=2.0):
    return np.concatenate([start + np.arange(0, hours / 24, cadence_min / 1440) for start in starts])


def _write(path, t, mag, err, *, blended=False, seed=0, flags=None):
    rng = np.random.default_rng(seed)
    flags = flags if flags is not None else ["clear"] * len(t)
    observed = mag + rng.normal(0, err)
    flux = 10 ** (-0.4 * observed)
    flux_err = err * flux / 1.0857
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (ti, fi, ei) in enumerate(zip(t, flux, flux_err)):
            writer.writerow({"frame": f"f{i:04d}.fit", "filter_name": "L", "jd": ti, "bjd_tdb": ti + 0.003,
                             "relative_aperture_flux": fi * 1.6, "relative_aperture_flux_err": ei * 1.6,
                             "relative_psf_flux": fi, "relative_psf_flux_err": ei, "target_saturated": "False",
                             "frame_fwhm": 4.0 + 0.3 * np.sin(ti * 7.0), "target_background": 2e4 + 50 * i,
                             "target_neighbours": 1 if blended else 0,
                             "psf_method": "shared-PSF simultaneous fit with neighbours",
                             "airmass": 1.2 + 0.1 * i / len(t), "sky_flag": flags[i]})
    return path


PERIOD = 0.0652


class PeriodSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "output" / "targets"

    def tearDown(self):
        self.tmp.cleanup()

    def _target(self, starts, hours, err, *, decline=0.15, faint_night=None, blended=True):
        t = _night_times(starts, hours)
        mag = 15.6 + decline * (t - t[0]) + _superhump((t - starts[0]) / PERIOD)
        errors = np.full(t.size, err)
        if faint_night is not None:
            late = t >= faint_night
            t = np.concatenate([t, _night_times([faint_night], 2.0)])
            mag = np.concatenate([mag[~late], np.full(t.size - (~late).sum(), 18.2)])
            errors = np.concatenate([errors[~late], np.full(t.size - (~late).sum(), 0.55)])
            order = np.argsort(t)
            t, mag, errors = t[order], mag[order], errors[order]
        return t, mag, errors

    def test_single_night_period_amplitude_and_faint_night_dropped(self):
        t, mag, err = self._target([2461315.70], 6.5, 0.03, faint_night=2461321.85)
        target = _write(self.root / "01_V" / "photometry.csv", t, mag, err, blended=True, seed=1)
        flat = _write(self.root / "02_K" / "photometry.csv", t, np.full(t.size, 15.5), np.full(t.size, 0.03), seed=2)
        result = analyse(target, check_csvs=[flat])
        best = result["best"]
        self.assertIn("deblended PSF", result["series"].flux_label)
        self.assertLess(abs(best.period - PERIOD), 3 * best.period_err + 1e-4, best.as_dict())
        self.assertAlmostEqual(best.full_amplitude, 0.2, delta=0.04)
        dropped = [night for night in result["nights"] if not night["used"]]
        self.assertEqual(len(dropped), 1)
        self.assertIn("too noisy", dropped[0]["reason"])
        self.assertTrue(any("Single night" in line for line in result["verdict"]))
        self.assertTrue(any("02_K passes" in line for line in result["verdict"]), result["verdict"])
        self.assertGreaterEqual(len(result["maxima"]), 4)

    def test_alias_between_nights_resolved_when_nights_are_close(self):
        t, mag, err = self._target([2461315.70, 2461316.70], 5.0, 0.02, decline=0.1)
        target = _write(self.root / "01_V" / "photometry.csv", t, mag, err, seed=3)
        result = analyse(target, check_csvs=[])
        best = result["best"]
        self.assertLess(abs(best.frequency - 1 / PERIOD), 4 * best.frequency_err)
        self.assertGreater(result["aliases"][1]["delta_chi2_scaled"], 10, result["aliases"][:2])
        self.assertEqual(len(result["per_night"]), 2)

    def test_period_derivative_from_maxima(self):
        t = _night_times([2461315.70, 2461316.70, 2461317.70], 6.0)
        cycles = (t - t[0]) / PERIOD
        pdot = 8e-5
        # Phase with a linearly increasing period: P(E) = P0 (1 + pdot E / 2 ... ) via E(t) inversion.
        phase = cycles - 0.5 * pdot * cycles ** 2
        mag = 15.6 + 0.1 * (t - t[0]) + _superhump(phase)
        target = _write(self.root / "01_V" / "photometry.csv", t, mag, np.full(t.size, 0.01), seed=4)
        result = analyse(target, check_csvs=[])
        ephemeris = result["ephemeris"]
        self.assertIsNotNone(ephemeris)
        self.assertIn("pdot", ephemeris)
        self.assertAlmostEqual(ephemeris["pdot"], pdot, delta=4 * ephemeris["pdot_err"] + 2e-5)

    def test_cloud_flagged_frames_are_left_out_and_reported(self):
        t, mag, err = self._target([2461315.70], 6.0, 0.03)
        flags = ["clear"] * t.size
        mag = mag.copy()
        for i in range(100, 130):  # a cloud bank: corrupted points the flags should remove
            flags[i] = "cloud"
            mag[i] += 0.8
        target = _write(self.root / "01_V" / "photometry.csv", t, mag, err, seed=7, flags=flags)
        result = analyse(target, check_csvs=[])
        self.assertEqual(result["excluded_frames"], {"cloud": 30})
        self.assertEqual(result["series"].t.size + result["series"].clipped, t.size - 30)
        self.assertTrue(any("30 cloud" in line for line in result["verdict"]), result["verdict"])
        self.assertLess(abs(result["best"].period - PERIOD), 3 * result["best"].period_err + 1e-4)
        kept = analyse(target, check_csvs=[], exclude_flags=())
        self.assertEqual(kept["excluded_frames"], {})

    def test_product_files_options_and_sibling_checks(self):
        t, mag, err = self._target([2461315.70], 6.0, 0.03)
        target = _write(self.root / "01_V" / "photometry.csv", t, mag, err, seed=5)
        check = _write(self.root / "02_K" / "photometry.csv", t, np.full(t.size, 15.4), np.full(t.size, 0.03), seed=6)
        self.assertEqual(sibling_check_csvs(target), [check])
        options = period_search_options({"csv": str(target), "f_min": "5", "f_max": "30", "harmonics": "3",
                                         "decorrelate": "fwhm,sky"})
        self.assertEqual(options["check_csvs"], [check])
        self.assertEqual((options["f_min"], options["f_max"], options["harmonics"]), (5.0, 30.0, 3))
        payload = write_period_search_product(target, **options)
        for key in ("plot", "json", "detrended_csv", "maxima_csv"):
            self.assertTrue(Path(payload[key]).exists(), key)
        saved = json.loads(Path(payload["json"]).read_text())
        self.assertEqual(saved["method"], "period_search")
        self.assertEqual(saved["settings"]["decorrelate"], ["fwhm", "sky"])
        self.assertEqual(len(saved["checks"]), 1)
        self.assertTrue(saved["robustness"])  # the other flux measurement at least
        with self.assertRaises(ValueError):
            period_search_options({"csv": str(target), "detrend": "spline"})


if __name__ == "__main__":
    unittest.main()
