import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.coordinates import FK5
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
from PIL import Image

from neon_photometry.fitsio import write_fits
from neon_photometry.survey_packets import build_candidate_packet


class SurveyPacketTests(unittest.TestCase):
    def fixture(self, root):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.6847, 41.2687]
        wcs.wcs.crpix = [64.5, 48.5]
        # Rotation and parity exercise WCS-based direction arrows.
        wcs.wcs.cd = np.array([[-.0002, .0001], [.0001, .0002]])
        wcs.wcs.radesys = "ICRS"
        yy, xx = np.mgrid[:96, :128]
        reference = 100 + .1 * xx + np.random.default_rng(5).normal(size=xx.shape)
        transient = 100 * np.exp(-((xx-80.2)**2 + (yy-31.7)**2)/8)
        products = {}
        for kind, image in (("reference", reference), ("discovery", reference+transient), ("difference", transient)):
            path = root / f"{kind}.fits"
            write_fits(path, image, wcs.to_header())
            products[kind] = str(path)
        candidate = {
            "id": "M31-20260926-001", "x": 80.2, "y": 31.7,
            "ra_deg": 10.6847, "dec_deg": 41.2687, "coordinate_frame": "ICRS",
            "products": products,
            "discovery": {"jd": 2461309.5, "filter": "L", "reporting_band": "Luminance",
                "exposure_seconds": 60., "instrument": "test camera", "flux_adu": 1000., "flux_error_adu": 50.,
                "snr": 20., "flux_kind": "difference", "magnitude": 16., "magnitude_error": .1},
            "astrometry": {"centroid_sigma_arcsec": .08, "wcs_systematic_arcsec": .3,
                "systematic_provenance": "Independent local catalog residuals"},
            "confirmations": [{"path": str(root / f"exposure-{index}.fits"), "jd": 2461309.5+index*.001,
                "exposure_seconds": 60., "snr": 10., "flux_adu": 500., "flux_error_adu": 50.,
                "ra_deg": 10.69, "dec_deg": 41.27} for index in range(3)],
        }
        return candidate, wcs

    def test_centroid_coordinates_chart_and_draft_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate, wcs = self.fixture(root)
            with patch("socket.socket", side_effect=AssertionError("Packet must be offline")):
                result = build_candidate_packet(candidate, {}, {}, {"tns_api_key": "DO-NOT-PERSIST"}, root / "packets")
            data = json.loads(Path(result["manifest"]).read_text())
            expected = pixel_to_skycoord(80.2, 31.7, wcs, origin=0).icrs.transform_to(FK5(equinox=Time("J2000")))
            self.assertAlmostEqual(data["position"]["fk5_j2000"]["ra_deg"], expected.ra.deg, places=10)
            self.assertNotAlmostEqual(data["position"]["icrs"]["ra_deg"], 10.6847, places=5)
            self.assertAlmostEqual(data["position"]["uncertainty"]["total_sigma_arcsec"], np.hypot(.08, .3))
            self.assertEqual(data["independent_detection_count"], 3)
            self.assertEqual(data["status"], "review_required")
            self.assertFalse(data["submitted"])
            self.assertIsNone(data["discovery"]["reportable_total_magnitude"])
            self.assertTrue(any("difference flux" in message for message in data["readiness_blockers"]))
            self.assertEqual(data["external_checks"]["tns"]["status"], "not_checked")
            self.assertEqual(data["discovery"]["mjd"], 61309.)
            self.assertIn("Derived", data["discovery"]["interval_provenance"])
            self.assertNotIn("DO-NOT-PERSIST", Path(result["context"]).read_text())
            with Image.open(result["finding_chart"]) as image:
                self.assertEqual(image.size, (2100, 1400))
            self.assertTrue(Path(result["photometry_csv"]).read_text().startswith("path,utc,jd,mjd"))

    def test_missing_evidence_never_becomes_a_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_candidate_packet({"id": "../../escaped", "discovery": {"magnitude": float("nan")}}, {}, {}, {}, Path(tmp))
            data = json.loads(Path(result["manifest"]).read_text())
            self.assertTrue(Path(result["manifest"]).resolve().is_relative_to(Path(tmp).resolve()))
            self.assertIsNone(data["position"]["icrs"])
            self.assertIsNone(data["discovery"]["jd"])
            self.assertIsNone(data["discovery"]["magnitude"])
            self.assertIsNone(result["finding_chart"])
            self.assertGreater(len(data["readiness_blockers"]), 10)

    def test_non_detection_must_be_prior_at_same_position_and_insignificant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate, _ = self.fixture(root)
            candidate["last_non_detection"] = {"jd": 2461308.5, "forced_flux_adu": 12., "forced_flux_error_adu": 10.,
                "position_verified": True, "absence_verified": True, "limit_sigma": 5,
                "limiting_magnitude": 19., "limiting_magnitude_provenance": "Local calibration checked",
                "filter": "L", "exposure_seconds": 180.}
            result = build_candidate_packet(candidate, {}, {}, {}, root/"a")
            data = json.loads(Path(result["manifest"]).read_text())
            self.assertTrue(data["last_non_detection"]["valid_measured_non_detection"])
            self.assertEqual(data["last_non_detection"]["five_sigma_flux_limit_adu"], 50.)
            candidate["last_non_detection"]["forced_flux_adu"] = 60.
            candidate["confirmations"][2]["path"] = candidate["confirmations"][0]["path"]
            result = build_candidate_packet(candidate, {}, {}, {}, root/"b")
            data = json.loads(Path(result["manifest"]).read_text())
            self.assertFalse(data["last_non_detection"]["valid_measured_non_detection"])
            self.assertEqual(data["independent_detection_count"], 2)


if __name__ == "__main__":
    unittest.main()
