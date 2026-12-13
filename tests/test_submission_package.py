import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from neon_photometry.models import StarPosition
from neon_photometry.submission_package import (AAVSO_IMAGE_LIMIT_BYTES, parse_databases, parse_stars,
                                                write_sources_record, write_submission_package)
from neon_photometry.transits import Shape, transit_flux, transit_options

try:
    from test_transits import TRUE, _light_curve, _write
    from test_transit_submission import _catalogue
except ImportError:  # run as tests.test_submission_package
    from tests.test_transits import TRUE, _light_curve, _write
    from tests.test_transit_submission import _catalogue

TARGET = (200.0, 200.0)
COMPARISONS = [("C-A", 120.0, 80.0), ("C-B", 300.0, 310.0)]
CHECK = (60.0, 330.0)
FAINT = (250.0, 90.0)


def _stack(path: Path) -> None:
    """A plate-solved 400 x 400 stack (1.2"/px, TAN) with the stars of the test field."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:400, 0:400]
    image = 100 + rng.normal(0, 2, (400, 400))
    # The target and comparison stars are equally bright; FAINT is a third as bright.
    for (x, y), amplitude in [(TARGET, 3000), *[((x, y), 3000) for _, x, y in COMPARISONS], (CHECK, 3000), (FAINT, 1000)]:
        image += amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0 ** 2))
    header = fits.Header()
    header.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=317.9, CRVAL2=68.4, CRPIX1=201.0, CRPIX2=201.0,
                  CDELT1=-1.2 / 3600, CDELT2=1.2 / 3600, CUNIT1="deg", CUNIT2="deg")
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, image.astype(np.float32), header)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve() / "output"
        _stack(self.root / "aligned_stack.fits")
        self.csv = _write(self.root / "targets" / "01_TEST-1" / "photometry.csv", *_light_curve(seed=21))
        t, flux, err, airmass, segment = _light_curve(seed=22)
        shape = Shape.from_duration(TRUE["k"], TRUE["t14"], TRUE["b"], TRUE["period"])
        flat = flux / transit_flux(t, TRUE["tc"], shape, 0.39, 0.26, 120 / 86400)
        self.check = _write(self.root / "targets" / "02_CHECK" / "photometry.csv", t, flat, err, airmass, segment)
        write_sources_record(self.check.parent, StarPosition("CHECK", *CHECK), [])

    def tearDown(self):
        self.tmp.cleanup()

    def _package(self, *, saved_comparisons=True, **body):
        comparisons = [StarPosition(label, x, y) for label, x, y in COMPARISONS] if saved_comparisons else []
        write_sources_record(self.csv.parent, StarPosition("TEST-1", *TARGET), comparisons)
        options = transit_options({"csv": str(self.csv), **_catalogue(), "obscode": "abc1", **body})
        return write_submission_package(self.csv, database=body.get("database", "both"),
                                        comparisons=body.get("comparisons"), prayer_bead_shifts=0, **options)

    def test_aavso_package_holds_the_report_a_marked_field_image_and_the_form_values(self):
        result = self._package()
        aavso, varastro = result["packages"]
        self.assertEqual(aavso["database"], "aavso")
        self.assertEqual(aavso["problems"], [], aavso["problems"])
        names = [item["name"] for item in aavso["files"]]
        self.assertTrue(any(name.endswith("_aavso.txt") for name in names))
        self.assertTrue(any(name.endswith("_field.jpg") for name in names))
        self.assertTrue(any("_lightcurve." in name for name in names))
        self.assertIn("README.txt", names)
        for item in aavso["files"]:
            self.assertEqual(Path(item["path"]).parent, Path(aavso["folder"]))
            self.assertTrue(Path(item["path"]).exists())
        # The AAVSO form: images under 2 MB together.
        self.assertLess(aavso["image_bytes"], AAVSO_IMAGE_LIMIT_BYTES)
        field = next(item for item in aavso["files"] if item["name"].endswith("_field.jpg"))
        with Image.open(io.BytesIO(Path(field["path"]).read_bytes())) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertGreater(min(image.size), 500)

        readme = Path(aavso["readme"]).read_text(encoding="utf-8")
        for text in ("Report form:", "Image(s):", "GDPR", "Select Site:", "Equipment Package:", "#OBSCODE=ABC1",
                     "2 comparison stars marked", "Nothing has been uploaded"):
            self.assertIn(text, readme)

        self.assertEqual(varastro["database"], "varastro")
        self.assertTrue(any(item["name"].endswith("_varastro.txt") for item in varastro["files"]))
        self.assertIn("Time standard: BJD (TDB)", Path(varastro["readme"]).read_text(encoding="utf-8"))
        self.assertEqual(result["fit"]["summary"]["planet"], "TEST-1 b")

    def test_field_image_marks_each_star_at_its_sky_position(self):
        from neon_photometry.submission_package import field_stars, run_folder, write_field_chart
        write_sources_record(self.csv.parent, StarPosition("TEST-1", *TARGET),
                             [StarPosition(label, x, y) for label, x, y in COMPARISONS])
        stars = field_stars(self.csv, comparisons=None, check_csvs=[self.check])
        self.assertEqual(stars["comparison_source"], "the photometry run's record")
        chart = write_field_chart(run_folder(self.csv), Path(self.tmp.name) / "field.jpg", target=stars["target"],
                                  comparisons=stars["comparisons"], checks=stars["checks"], name="TEST-1",
                                  night="2026-12-06")
        kinds = [star["kind"] for star in chart["stars"]]
        self.assertEqual(kinds, ["target", "comparison", "comparison", "check"])
        self.assertEqual([star["tag"] for star in chart["stars"]], ["T", "C1", "C2", "K1"])
        target = chart["stars"][0]
        self.assertAlmostEqual(target["ra"], 317.9, places=4)     # CRPIX 201 (1-based) is pixel 200
        self.assertAlmostEqual(target["dec"], 68.4, places=4)
        comparison = chart["stars"][1]
        self.assertAlmostEqual(comparison["dec"], 68.4 + (80 - 200) * 1.2 / 3600, places=3)

    def test_missing_comparison_positions_block_until_given(self):
        blocked = self._package(saved_comparisons=False, database="aavso")["packages"][0]
        self.assertEqual(blocked["status"], "not_ready")
        self.assertTrue(any("comparison stars are not marked" in item for item in blocked["problems"]))
        given = self._package(saved_comparisons=False, database="aavso",
                              comparisons="C1, 120, 80\nC2, 300, 310")["packages"][0]
        self.assertEqual(given["problems"], [])
        self.assertIn("the Comparisons box in the app", Path(given["readme"]).read_text(encoding="utf-8"))

    def test_comparison_stars_are_checked_against_the_recorded_fluxes(self):
        # Two comparison stars as bright as the target: the photometry recorded twice the target's flux.
        frames = [{"target_aperture_flux": 1000.0 * (1 + 0.01 * i), "comparison_aperture_flux": 2000.0 * (1 + 0.01 * i),
                   "aperture_radius_px": 5.0, "annulus_inner_px": 15.0, "annulus_outer_px": 20.0} for i in range(8)]
        (self.csv.parent / "photometry.json").write_text(json.dumps(frames), encoding="utf-8")
        right = self._package(database="aavso")["packages"][0]
        self.assertEqual(right["problems"], [])
        self.assertIn("they are the stars measured", Path(right["readme"]).read_text(encoding="utf-8"))
        # A stale Comparisons box with a fainter star in place of the second comparison star.
        wrong = self._package(saved_comparisons=False, database="aavso",
                              comparisons=f"C1, 120, 80\nC2, {FAINT[0]}, {FAINT[1]}")["packages"][0]
        self.assertEqual(wrong["status"], "not_ready")
        self.assertTrue(any("not the ones this light curve was measured against" in item for item in wrong["problems"]))

    def test_without_a_plate_solution_the_package_says_what_is_missing(self):
        with fits.open(self.root / "aligned_stack.fits", memmap=False) as hdul:
            data = hdul[0].data.copy()
        (self.root / "aligned_stack.fits").unlink()
        fits.writeto(self.root / "aligned_stack.fits", data)
        package = self._package(database="aavso")["packages"][0]
        self.assertEqual(package["status"], "not_ready")
        self.assertTrue(any("plate solution" in item for item in package["problems"]))
        self.assertTrue(any(item["name"].endswith("_aavso.txt") for item in package["files"]))

    def test_request_parsing(self):
        self.assertEqual(parse_databases("both"), ["aavso", "varastro"])
        self.assertEqual(parse_databases(None), ["aavso"])
        with self.assertRaises(ValueError):
            parse_databases("exoclock")
        stars = parse_stars("A, 1, 2\n\n 3.5, 4.5")
        self.assertEqual([(s.label, s.x, s.y) for s in stars], [("A", 1.0, 2.0), ("COMP-2", 3.5, 4.5)])
        self.assertEqual(parse_stars([{"label": "B", "x": 5, "y": 6}])[0].x, 5.0)
        with self.assertRaises(ValueError):
            parse_stars("A, 1")
        record = json.loads((self.check.parent / "photometry_sources.json").read_text(encoding="utf-8"))
        self.assertEqual(record["target"], {"label": "CHECK", "x": CHECK[0], "y": CHECK[1]})


if __name__ == "__main__":
    unittest.main()
