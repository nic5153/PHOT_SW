import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from neon_photometry import transits
from neon_photometry.transits import (
    Shape,
    analyse_transit,
    lookup_planet,
    occulted_fraction,
    planet_parameters,
    transit_flux,
    transit_options,
    write_transit_product,
)

TRUE = {"tc": 2461350.7500, "k": 0.12, "t14": 2.6 / 24, "b": 0.4, "period": 3.5}
COLUMNS = ["frame", "filter_name", "jd", "bjd_tdb", "relative_aperture_flux", "relative_aperture_flux_err",
           "relative_psf_flux", "relative_psf_flux_err", "target_saturated", "frame_fwhm", "target_background",
           "shift_x", "shift_y", "airmass", "sky_flag", "meridian_segment", "exposure_s", "target_neighbours",
           "psf_method"]


def _overlap_area(z, k):
    """Exact area of a unit circle covered by a circle of radius k at distance z."""
    if z >= 1 + k:
        return 0.0
    if z <= 1 - k:
        return math.pi * k * k
    if z <= k - 1:
        return math.pi
    k0 = math.acos((k * k + z * z - 1) / (2 * k * z))
    k1 = math.acos((1 - k * k + z * z) / (2 * z))
    return k * k * k0 + k1 - 0.5 * math.sqrt(max(4 * z * z - (1 + z * z - k * k) ** 2, 0))


def _light_curve(start=-3.0, end=3.0, cadence_min=2.0, noise=0.0025, seed=0, flip_at=None, flip_step=0.0,
                 shape=None, red=0.0):
    rng = np.random.default_rng(seed)
    t = TRUE["tc"] + np.arange(start / 24, end / 24, cadence_min / 1440)
    shape = shape or Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
    x = (t - t.mean()) / np.ptp(t)
    airmass = 1.1 + 0.8 * (x + 0.5) ** 2
    baseline = (1 + 0.012 * x - 0.006 * x ** 2) * 10 ** (-0.4 * 0.05 * (airmass - 1.3))
    segment = np.zeros(t.size, int)
    if flip_at is not None:
        segment = (t > TRUE["tc"] + flip_at / 24).astype(int)
        baseline = baseline * (1 + flip_step * segment)
    flux = transit_flux(t, TRUE["tc"], shape, 0.39, 0.26, 120 / 86400) * baseline
    correlated = np.convolve(rng.normal(0, red, t.size + 10), np.ones(10) / math.sqrt(10), mode="valid")[: t.size]
    flux = flux * (1 + rng.normal(0, noise, t.size) + correlated)
    return t, flux, np.full(t.size, noise), airmass, segment


def _write(path, t, flux, err, airmass, segment, *, flags=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for i in range(t.size):
            writer.writerow({"frame": f"f{i:04d}.fit", "filter_name": "R", "jd": t[i] - 0.004, "bjd_tdb": t[i],
                             "relative_aperture_flux": flux[i] * 0.3, "relative_aperture_flux_err": err[i] * 0.3,
                             "relative_psf_flux": flux[i] * 0.3, "relative_psf_flux_err": err[i] * 0.3,
                             "target_saturated": "False", "frame_fwhm": 3.0 + 0.2 * math.sin(i / 9),
                             "target_background": 2000 + i, "shift_x": 0.1 * (i % 30), "shift_y": 0.0,
                             "airmass": airmass[i], "sky_flag": (flags[i] if flags else "clear"),
                             "meridian_segment": segment[i], "exposure_s": 120, "target_neighbours": 0,
                             "psf_method": "shared-PSF"})
    return path


class ModelTests(unittest.TestCase):
    def test_uniform_disk_matches_exact_overlap(self):
        for k in (0.05, 0.12, 0.3):
            z = np.linspace(0, 1 + k + 0.05, 60)
            numeric = occulted_fraction(z, k, 0.0, 0.0)
            exact = np.array([_overlap_area(v, k) / math.pi for v in z])
            np.testing.assert_allclose(numeric, exact, atol=2e-5 * max(1, k / 0.1) ** 2)

    def test_central_depth_with_limb_darkening(self):
        k, u1, u2 = 0.05, 0.4, 0.25
        depth = occulted_fraction([0.0], k, u1, u2)[0]
        self.assertAlmostEqual(depth / (k * k / (1 - u1 / 3 - u2 / 6)), 1.0, delta=0.002)

    def test_duration_and_contacts(self):
        shape = Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
        self.assertAlmostEqual(shape.duration(), TRUE["t14"], places=9)
        half = shape.duration() / 2
        before, after = transit_flux(np.array([TRUE["tc"] - half - 1e-4, TRUE["tc"] - half + 1e-3]), TRUE["tc"],
                                     shape, 0.4, 0.25)
        self.assertEqual(before, 1.0)
        self.assertLess(after, 1.0)
        # Exposure averaging keeps the depth at mid-transit and softens the contacts.
        flat = transit_flux(np.array([TRUE["tc"]]), TRUE["tc"], shape, 0.4, 0.25)[0]
        smooth = transit_flux(np.array([TRUE["tc"]]), TRUE["tc"], shape, 0.4, 0.25, 120 / 86400)[0]
        self.assertAlmostEqual(flat, smooth, places=4)


class FitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "output" / "targets"

    def tearDown(self):
        self.tmp.cleanup()

    def _truth_depth(self):
        shape = Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
        return 1 - transit_flux(np.array([TRUE["tc"]]), TRUE["tc"], shape, 0.39, 0.26)[0]

    def test_recovers_depth_time_and_duration_with_realistic_errors(self):
        csv_path = _write(self.root / "01_T" / "photometry.csv", *_light_curve(seed=1))
        result = analyse_transit(csv_path, period=TRUE["period"], prayer_bead_shifts=20)
        s = result["summary"]
        truth = self._truth_depth() * 1000
        self.assertLess(abs(s["depth_ppt"] - truth), 3 * s["depth_err_ppt"], s)
        self.assertLess(abs(s["tc"] - TRUE["tc"]) * 1440, 3 * s["tc_err"] * 1440 + 0.5)
        self.assertAlmostEqual(s["t14_hours"], 2.6, delta=0.15)
        # 180 points of 2.5 ppt with b free: simulations give ~1.2 ppt and a depth pull spread of ~0.7-1.0.
        self.assertLess(s["depth_err_ppt"], 1.8)
        self.assertGreater(s["depth_err_ppt"], 0.5)
        # The simulated airmass is a quadratic in time, so a degree-2 polynomial describes it almost as well;
        # which of the two BIC ranks first varies with the numpy/scipy build. The airmass model must be
        # among the equally good ones (delta BIC < 2).
        self.assertTrue(any("airmass" in row["baseline"] and row["delta_bic"] < 2
                            for row in result["model_table"]), result["model_table"])
        self.assertTrue(result["coverage"]["ingress_observed"] and result["coverage"]["egress_observed"])

    def test_catalogue_shape_and_ephemeris_give_o_minus_c(self):
        csv_path = _write(self.root / "01_T" / "photometry.csv", *_light_curve(seed=2))
        shape = Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
        result = analyse_transit(csv_path, period=TRUE["period"], t0=TRUE["tc"] - 10 * TRUE["period"] + 2 / 1440,
                                 a_rs=shape.a, impact=TRUE["b"], expected_depth_ppt=self._truth_depth() * 1000,
                                 stellar_radius=1.0, prayer_bead_shifts=0)
        s = result["summary"]
        self.assertEqual(result["fit"].free, ("tc", "k"))
        self.assertEqual(s["epoch"], 10)
        self.assertAlmostEqual(s["o_minus_c_min"], -2.0, delta=3 * s["o_minus_c_err_min"] + 0.5)
        self.assertLess(abs(s["depth_difference_sigma"]), 3)
        self.assertAlmostEqual(s["rp_rjup"], TRUE["k"] * 9.731, delta=0.1)

    def test_meridian_flip_offset_does_not_bias_the_depth(self):
        csv_path = _write(self.root / "01_T" / "photometry.csv",
                          *_light_curve(seed=3, flip_at=0.4, flip_step=0.02))
        s = analyse_transit(csv_path, period=TRUE["period"], prayer_bead_shifts=0)["summary"]
        self.assertLess(abs(s["depth_ppt"] - self._truth_depth() * 1000), 3 * s["depth_err_ppt"])

    def test_partial_transit_is_flagged(self):
        csv_path = _write(self.root / "01_T" / "photometry.csv", *_light_curve(start=-0.6, end=3.0, seed=4))
        result = analyse_transit(csv_path, period=TRUE["period"], t14_hours=2.6, prayer_bead_shifts=0)
        self.assertTrue(any("partial transit" in line for line in result["verdict"]), result["verdict"])

    def test_check_star_null_test_and_products(self):
        t, flux, err, airmass, segment = _light_curve(seed=5)
        target = _write(self.root / "01_T" / "photometry.csv", t, flux, err, airmass, segment)
        flat = transit_flux(t, 0.0, Shape(0.1, 10, 0, 3), 0.4, 0.2)  # no transit in the window
        rng = np.random.default_rng(6)
        check = _write(self.root / "02_K" / "photometry.csv", t, flat * (1 + rng.normal(0, 0.002, t.size)),
                       np.full(t.size, 0.002), airmass, segment)
        options = transit_options({"csv": str(target), "period": "3.5", "baseline": "auto"})
        self.assertEqual(options["check_csvs"], [check])
        payload = write_transit_product(target, **{**options})
        for key in ("plot", "json", "detrended_csv"):
            self.assertTrue(Path(payload[key]).exists(), key)
        self.assertEqual(len(payload["checks"]), 1)
        self.assertLess(abs(payload["checks"][0]["sigma"]), 3)
        self.assertTrue(any("passes the null test" in line for line in payload["verdict"]))
        json.loads(Path(payload["json"]).read_text())
        with self.assertRaises(ValueError):
            transit_options({"csv": str(target), "baseline": "5"})

    def test_the_target_from_another_run_is_never_its_own_check_star(self):
        # An output folder with a single-target run at the top and a target + check run under targets/:
        # the earlier light curve of the same star shows the transit and must not be used as a check.
        t, flux, err, airmass, segment = _light_curve(seed=7)
        target = _write(self.root / "targets" / "01_T" / "photometry.csv", t, flux, err, airmass, segment)
        earlier = _write(self.root / "photometry.csv", t, flux * 1.001, err, airmass, segment)
        flat = transit_flux(t, 0.0, Shape(0.1, 10, 0, 3), 0.4, 0.2)
        check = _write(self.root / "targets" / "02_K" / "photometry.csv", t,
                       flat * (1 + np.random.default_rng(8).normal(0, 0.002, t.size)), np.full(t.size, 0.002),
                       airmass, segment)
        for path, ra in ((target, 317.900118), (earlier, 317.900120), (check, 317.6)):
            (path.parent / "finder_chart.json").write_text(json.dumps({"measured": {"ra": ra, "dec": 68.402, "x": 1, "y": 1}}))
        result = analyse_transit(target, check_csvs=[earlier, check], period=TRUE["period"], prayer_bead_shifts=0)
        self.assertEqual([c["label"] for c in result["checks"]], ["02_K"])
        self.assertEqual([s["csv"] for s in result["skipped_checks"]], [str(earlier)])
        self.assertTrue(any("measures the target star itself" in line for line in result["verdict"]), result["verdict"])

    def test_planet_lookup_parsing(self):
        row = {"pl_name": "HAT-P-32 b", "pl_orbper": 2.15000820, "pl_orbpererr1": 1.3e-7,
               "pl_tranmid": 2455867.402743, "pl_tranmiderr1": 4.9e-5, "pl_trandur": 3.11, "pl_trandep": 2.3,
               "pl_ratror": 0.1508, "pl_ratdor": 6.05, "pl_imppar": None, "pl_orbincl": 88.9, "st_rad": 1.37,
               "st_teff": 6207, "sy_vmag": 11.3, "ra": 31.04, "dec": 46.69}
        parsed = planet_parameters(row)
        self.assertAlmostEqual(parsed["impact"], 6.05 * math.cos(math.radians(88.9)), places=6)
        self.assertAlmostEqual(parsed["expected_depth_ppt"], 23.0)
        with mock.patch("neon_photometry.remote_catalogs._fetch", return_value=json.dumps([row]).encode()) as fetch:
            self.assertEqual(lookup_planet("HAT-P-32 b")["planet"], "HAT-P-32 b")
            self.assertIn("hat-p-32 b", fetch.call_args[0][1]["query"].lower())


if __name__ == "__main__":
    unittest.main()
