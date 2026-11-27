"""Colour problems found on a real star-cluster run: stub WCS, clipped star cores, sky offsets, catalogue access."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from neon_photometry import survey_catalogs
from neon_photometry.fitsio import header_has_wcs, header_has_wcs_hint
from neon_photometry.imaging import repair_saturated_colour, saturated_mask
from neon_photometry.stretch import channel_sky_offsets, preview_payload, render_artistic

SHAPE = (120, 160)


def solved_header(shape=SHAPE):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [35.07, 57.12]
    w.wcs.cdelt = [-0.00029, 0.00029]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class WcsGateTest(unittest.TestCase):
    def test_pointing_only_header_is_not_a_plate_solution(self):
        stub = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 1920, "CRPIX2": 1080,
                            "CRVAL1": 35.156, "CRVAL2": 57.11, "EQUINOX": 2000})
        self.assertFalse(header_has_wcs(stub))           # no scale: astropy would assume 1 degree per pixel
        self.assertFalse(header_has_wcs_hint(stub))
        stub["CDELT1"], stub["CDELT2"] = 1.0, 1.0
        self.assertFalse(header_has_wcs(stub))           # implausible scale
        self.assertTrue(header_has_wcs(solved_header()))
        self.assertTrue(header_has_wcs_hint(solved_header()))


def star(shape, x, y, flux, sigma=1.8):
    yy, xx = np.indices(shape)
    return flux / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


class SaturatedColourTest(unittest.TestCase):
    def test_clipped_red_core_gets_the_colour_of_its_wings(self):
        rng = np.random.default_rng(1)
        shape = (80, 80)
        colour = {"R": 2.4, "G": 1.0, "B": 0.3}          # an orange star
        true = {name: 200 + star(shape, 40, 40, 4500000 * gain) for name, gain in colour.items()}
        clip = 70000.0
        observed = {name: np.minimum(plane, clip if name == "R" else np.inf) + rng.normal(0, 3, shape)
                    for name, plane in true.items()}
        masks = {name: saturated_mask(observed[name], clip) if name == "R" else np.zeros(shape, bool)
                 for name in observed}
        repaired, info = repair_saturated_colour(observed, masks)
        self.assertEqual(info["repaired"], 1)
        core = (slice(38, 43), slice(38, 43))
        before = (observed["R"][core] - 200).sum() / (observed["G"][core] - 200).sum()
        after = (repaired["R"][core] - 200).sum() / (repaired["G"][core] - 200).sum()
        self.assertLess(before, 1.5)                      # clipped: too little red, looks green-white
        self.assertAlmostEqual(after, 2.4, delta=0.25)    # restored orange
        np.testing.assert_allclose(repaired["G"], observed["G"], rtol=1e-6)
        far = (slice(0, 10), slice(0, 10))
        np.testing.assert_allclose(repaired["R"][far], observed["R"][far], rtol=1e-6)


class NeutralSkyTest(unittest.TestCase):
    def test_sky_offsets_line_up_channels_in_viewer_and_export(self):
        rng = np.random.default_rng(2)
        cube = np.stack([sky + rng.normal(0, 5, SHAPE) + star(SHAPE, 80, 60, 50000)
                         for sky in (510.0, 190.0, 160.0)]).astype(np.float32)
        offsets = channel_sky_offsets(np.moveaxis(cube, 0, -1))
        np.testing.assert_allclose(offsets, [320.0, 0.0, -30.0], atol=2.0)
        with tempfile.TemporaryDirectory() as tmp:
            fits.writeto(Path(tmp) / "rgb_linear.fits", cube, solved_header())
            preview = str(Path(tmp) / "lrgb_preview.png")
            payload = preview_payload(preview)
            np.testing.assert_allclose(payload["sky_offsets"], [320.0, 0.0, -30.0], atol=2.0)
            levels = payload["auto_neutral"]["mtf"]
            settings = {"path": preview, "function": "mtf", "param": levels["param"], "black": levels["black"],
                        "white": levels["white"]}
            skies = {}
            for neutral in (False, True):
                with Image.open(render_artistic({**settings, "neutral": neutral})["file"]) as image:
                    skies[neutral] = np.asarray(image, dtype=float)[5:30, 5:40].reshape(-1, 3).mean(axis=0)
            self.assertGreater(skies[False][0] - skies[False][2], 40)     # red sky without it
            self.assertLess(np.ptp(skies[True]), 6)                       # grey sky with it


class CatalogueAccessTest(unittest.TestCase):
    def test_gaia_query_is_translated_for_the_esa_archive(self):
        request = survey_catalogs._gaia_adql({"-source": "I/355/gaiadr3", "-c": "35.070000 +57.120000",
                                              "-c.rm": "30.00", "-out": "RA_ICRS DE_ICRS Gmag BP-RP",
                                              "-out.max": "5000", "Gmag": "<16"})
        query = request["QUERY"]
        self.assertIn('bp_rp AS "BP-RP"', query)
        self.assertIn("CIRCLE('ICRS', 35.0700000000, 57.1200000000, 0.5000000000)", query)
        self.assertIn("phot_g_mean_mag < 16.0", query)
        self.assertTrue(query.startswith("SELECT TOP 5000"))

    def test_mirror_is_used_only_for_catalogues_it_holds(self):
        calls = []

        def fake(url, params, **kwargs):
            calls.append(url)
            if url == survey_catalogs.ENDPOINTS["vizier"]:
                raise HTTPError(url, 404, "Not Found", {}, None)
            return b"<VOTABLE/>"

        with mock.patch.object(survey_catalogs, "_fetch_once", side_effect=fake):
            survey_catalogs._fetch(survey_catalogs.ENDPOINTS["vizier"], {"-source": "B/vsx/vsx", "-c": "1 +1"})
            self.assertEqual(calls[-1], survey_catalogs.ENDPOINTS["vizier_cfa"])
            survey_catalogs._fetch(survey_catalogs.ENDPOINTS["vizier"], {"-source": "I/355/gaiadr3", "-c": "1 +1"})
            self.assertEqual(calls[-1], survey_catalogs.ENDPOINTS["gaia_esa"])
            with self.assertRaises(HTTPError):   # no silent empty answer from the mirror
                survey_catalogs._fetch(survey_catalogs.ENDPOINTS["vizier"], {"-source": "II/349/ps1", "-c": "1 +1"})


if __name__ == "__main__":
    unittest.main()
