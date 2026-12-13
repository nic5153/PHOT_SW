"""Star colours against Gaia: reference colours, swapped-filter check, catalogue fallback and caching,
quadratic frame backgrounds, frame coverage and the coverage crop."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from neon_photometry import dso_processing, remote_catalogs
from neon_photometry.dso_processing import (
    CHANNEL_ORDERS, check_channel_order, color_scales_from_gaia, process_image, reference_star_colours,
)
from neon_photometry.imaging import BACKGROUND_TERMS, NOISE_BLOCK, _fit_background, evaluate_background
from neon_photometry.preprocessing import frame_coverage, resolve_stack_options

SHAPE = (240, 320)


def wcs_header(shape=SHAPE):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [35.07, 57.12]
    w.wcs.cdelt = [-0.00029, 0.00029]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


def camera_fluxes(bp_rp, rng, noise=0.03):
    """R, G, B star fluxes of a camera whose filters follow the reference, with gains and a small tilt."""
    red, blue = reference_star_colours(bp_rp)
    brightness = rng.uniform(5e3, 5e4, len(bp_rp))
    g = brightness
    r = brightness * 0.8 * np.exp(red + 0.15 * (bp_rp - 0.82) + rng.normal(0, noise, len(bp_rp)))
    b = brightness * 1.4 * np.exp(blue - 0.1 * (bp_rp - 0.82) + rng.normal(0, noise, len(bp_rp)))
    return np.stack([r, g, b])


class ReferenceColourTest(unittest.TestCase):
    def test_redder_stars_have_more_red_and_less_blue_and_the_sun_is_white(self):
        x = np.linspace(-0.4, 3.8, 50)
        red, blue = reference_star_colours(x)
        self.assertTrue(np.all(np.diff(red) > 0))
        self.assertTrue(np.all(np.diff(blue) < 0))
        solar = reference_star_colours(np.array([dso_processing.SOLAR_BP_RP]))
        np.testing.assert_allclose(solar, [[0.0], [0.0]], atol=2e-3)
        self.assertGreater(reference_star_colours(np.array([3.5]))[0][0], 0.9)   # still rising for M stars


class ChannelOrderTest(unittest.TestCase):
    def test_swapped_filters_are_found_and_correct_ones_left_alone(self):
        rng = np.random.default_rng(4)
        bp_rp = rng.uniform(0.2, 2.8, 400)
        flux = camera_fluxes(bp_rp, rng)
        correct = check_channel_order(bp_rp, flux)
        self.assertEqual(correct["best"], "labelled")
        self.assertFalse(correct["decisive"])
        for name in ("swap_rg", "swap_gb", "swap_rb"):
            order = list(CHANNEL_ORDERS[name])    # each swap is its own inverse
            result = check_channel_order(bp_rp, flux[order])
            self.assertEqual(result["best"], name)
            self.assertTrue(result["decisive"], name)
            self.assertGreater(result["scatter"]["labelled"], 3 * result["scatter"][name])
        narrow = (bp_rp > 0.7) & (bp_rp < 0.95)  # too little colour range to tell
        self.assertFalse(check_channel_order(bp_rp[narrow], flux[[1, 0, 2]][:, narrow])["decisive"])

    def test_white_point_is_the_solar_colour_despite_the_filters_tilt(self):
        rng = np.random.default_rng(5)
        bp_rp = rng.uniform(0.2, 2.8, 300)
        flux = camera_fluxes(bp_rp, rng, noise=0.02)
        measured = {"bp_rp": bp_rp, "flux": flux, "catalogued": 300, "crowded": 0, "saturated": 0}
        red_scale, blue_scale, info = color_scales_from_gaia(None, None, None, None, measured=measured)
        self.assertAlmostEqual(red_scale, 1 / 0.8, delta=0.02)
        self.assertAlmostEqual(blue_scale, 1 / 1.4, delta=0.02)
        self.assertLess(info["scatter"]["R"], 0.2)


def gaussian(shape, x, y, flux, sigma=1.6):
    yy, xx = np.indices(shape)
    return flux / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


class SwappedFilterProcessingTest(unittest.TestCase):
    def test_processing_reorders_swapped_stacks_and_plots_star_colours(self):
        rng = np.random.default_rng(6)
        positions, colours = [], []
        planes = np.zeros((3, *SHAPE))
        grid = [(x, y) for x in range(24, SHAPE[1] - 24, 22) for y in range(24, SHAPE[0] - 24, 22)]
        for x, y in grid:
            colour = rng.uniform(0.2, 2.8)
            fluxes = camera_fluxes(np.array([colour]), rng, noise=0.01)[:, 0]
            for index in range(3):
                planes[index] += gaussian(SHAPE, x, y, fluxes[index])
            positions.append((x, y))
            colours.append(colour)
        cube = np.stack([planes[1], planes[0], planes[2]])     # "R" holds the green-filter data
        cube = (cube + 50 + rng.normal(0, 1.0, cube.shape)).astype(np.float32)
        catalogue = (np.asarray(positions, float), np.asarray(colours), np.full(len(colours), 12.0))
        with tempfile.TemporaryDirectory() as tmp:
            imaging = Path(tmp)
            fits.PrimaryHDU(cube, wcs_header()).writeto(imaging / "rgb_linear.fits")
            logs = []
            with mock.patch.object(dso_processing, "_gaia_stars", lambda header, shape, cache=None: catalogue):
                summary = process_image(imaging, {"color": "gaia", "background": "off", "noise_reduction": 0,
                                                  "crop": False}, log=logs.append)
            step = next(step for step in summary["steps"] if step["step"] == "color")
            self.assertEqual(step["method"], "gaia")
            self.assertEqual(step["channel_check"]["best"], "swap_rg")
            self.assertTrue(step["channel_check"]["applied"])
            self.assertTrue(Path(step["plot"]).exists())
            self.assertTrue(any("R and G stacks are swapped" in line for line in logs))
            result = fits.getdata(summary["processed"], memmap=False)   # processing again replaces this file
            x, y = positions[int(np.argmax(colours))]          # the reddest star comes out red
            core = (slice(y - 3, y + 4), slice(x - 3, x + 4))
            self.assertGreater(result[0][core].sum(), 1.5 * result[1][core].sum())
            x, y = positions[int(np.argmin(colours))]          # the bluest one blue-white
            self.assertGreater(result[2][(slice(y - 3, y + 4), slice(x - 3, x + 4))].sum(),
                               result[0][(slice(y - 3, y + 4), slice(x - 3, x + 4))].sum())
            saved = json.loads((imaging / "processed" / "processing.json").read_text())
            self.assertTrue(next(s for s in saved["steps"] if s["step"] == "color")["channel_check"]["applied"])
            logs.clear()
            with mock.patch.object(dso_processing, "_gaia_stars", lambda header, shape, cache=None: catalogue):
                summary = process_image(imaging, {"color": "gaia", "background": "off", "noise_reduction": 0,
                                                  "crop": False, "channel_check": False}, log=logs.append)
            step = next(step for step in summary["steps"] if step["step"] == "color")
            self.assertFalse(step["channel_check"]["applied"])
            self.assertTrue(any("left as recorded" in line for line in logs))

    def test_gaia_rows_are_cached_for_the_field(self):
        table = Table({"RA_ICRS": [35.07, 35.08], "DE_ICRS": [57.12, 57.125], "Gmag": [10.0, 11.0],
                       "BP-RP": [0.8, 1.9]})
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "gaia.npz"
            with mock.patch("neon_photometry.finder._vizier", return_value=table) as vizier:
                first = dso_processing._gaia_stars(wcs_header(), SHAPE, cache=cache)
                second = dso_processing._gaia_stars(wcs_header(), SHAPE, cache=cache)
            self.assertEqual(vizier.call_count, 1)
            np.testing.assert_allclose(first[0], second[0])
            np.testing.assert_allclose(second[1], [0.8, 1.9])
            moved = wcs_header()
            moved["CRVAL1"] = 36.5                                # another field: asks again
            with mock.patch("neon_photometry.finder._vizier", return_value=table) as vizier:
                dso_processing._gaia_stars(moved, SHAPE, cache=cache)
            self.assertEqual(vizier.call_count, 1)


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, url: str):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class GaiaArchiveFallbackTest(unittest.TestCase):
    def test_aip_job_is_used_when_the_esa_archive_is_down(self):
        calls = []

        def fake_once(url, params, **kwargs):
            calls.append(url)
            raise HTTPError(url, 503, "Service Unavailable", {}, None)

        def fake_job(url, params, **kwargs):
            calls.append(url)
            self.assertIn("gaiadr3.gaia_source", params["QUERY"])
            return b"<VOTABLE/>"

        with mock.patch.object(remote_catalogs, "_fetch_once", side_effect=fake_once), \
                mock.patch.object(remote_catalogs, "_fetch_tap_job", side_effect=fake_job), \
                mock.patch.object(remote_catalogs.time, "sleep"):
            data = remote_catalogs._fetch(remote_catalogs.ENDPOINTS["vizier"],
                                          {"-source": "I/355/gaiadr3", "-c": "35.07 +57.12", "-c.rm": "30"})
        self.assertEqual(data, b"<VOTABLE/>")
        self.assertEqual(calls, [remote_catalogs.ENDPOINTS["gaia_esa"]] * 2 + [remote_catalogs.ENDPOINTS["gaia_aip"]])

    def test_aip_job_is_used_when_the_esa_archive_answers_with_a_web_page(self):
        # Nov 2026: the ESA TAP address answers every query with its archive
        # web page (HTTP 200), which used to reach the VOTable parser and fail
        # as "1:0: syntax error" instead of falling back to AIP.
        page = b"<!doctype html>\n<html lang=\"en\"><head><title>Gaia Science Archive</title></head></html>"
        calls = []

        def fake_once(url, params, **kwargs):
            calls.append(url)
            return page

        def fake_job(url, params, **kwargs):
            calls.append(url)
            return b'<?xml version="1.0"?>\n<VOTABLE version="1.3"><RESOURCE/></VOTABLE>'

        with mock.patch.object(remote_catalogs, "_fetch_once", side_effect=fake_once), \
                mock.patch.object(remote_catalogs, "_fetch_tap_job", side_effect=fake_job):
            data = remote_catalogs._fetch(remote_catalogs.ENDPOINTS["vizier"],
                                          {"-source": "I/355/gaiadr3", "-c": "86.7 +0.05", "-c.rm": "37"})
        self.assertIn(b"<VOTABLE", data)
        self.assertEqual(calls, [remote_catalogs.ENDPOINTS["gaia_esa"], remote_catalogs.ENDPOINTS["gaia_aip"]])

        # Both archives without a table: the error says so instead of a parser message.
        with mock.patch.object(remote_catalogs, "_fetch_once", return_value=page), \
                mock.patch.object(remote_catalogs, "_fetch_tap_job", return_value=b""):
            with self.assertRaisesRegex(ValueError, "gaia.aip.de answered with an empty response instead of a VOTable"):
                remote_catalogs._fetch(remote_catalogs.ENDPOINTS["vizier"],
                                       {"-source": "I/355/gaiadr3", "-c": "86.7 +0.05", "-c.rm": "37"})

    def test_votable_recognised_but_not_web_pages(self):
        self.assertTrue(remote_catalogs._is_votable(b"<VOTABLE/>"))
        self.assertTrue(remote_catalogs._is_votable(b'\xef\xbb\xbf<?xml version="1.0"?>\n<!-- c -->\n<votable>'))
        self.assertFalse(remote_catalogs._is_votable(b"<!doctype html><html><body>Download as VOTable</body></html>"))
        self.assertFalse(remote_catalogs._is_votable(b"<!doctype html>\n<html><title>Gaia Science Archive</title>"))
        self.assertFalse(remote_catalogs._is_votable(b""))

    def test_tap_job_is_created_polled_and_read(self):
        base = remote_catalogs.ENDPOINTS["gaia_aip"]
        job = base + "/abc123"
        phases = iter([b"EXECUTING", b"COMPLETED"])
        requests = []

        class Opener:
            def open(self, request, timeout=None):
                requests.append((request.get_method(), request.full_url))
                if request.full_url == base:
                    self_body = request.data.decode()
                    assert "PHASE=RUN" in self_body
                    return FakeResponse(b"<uws:job><uws:jobId>abc123</uws:jobId></uws:job>", job)
                if request.full_url.endswith("/phase"):
                    return FakeResponse(next(phases), request.full_url)
                return FakeResponse(b"<VOTABLE>rows</VOTABLE>", request.full_url)

        with mock.patch.object(remote_catalogs, "build_opener", return_value=Opener()), \
                mock.patch.object(remote_catalogs.time, "sleep"):
            data = remote_catalogs._fetch_tap_job(base, {"QUERY": "SELECT 1"})
        self.assertEqual(data, b"<VOTABLE>rows</VOTABLE>")
        self.assertEqual([url for _, url in requests], [base, job + "/phase", job + "/phase", job + "/results/result"])

        class Elsewhere(Opener):
            def open(self, request, timeout=None):
                return FakeResponse(b"", "https://example.org/job/1")

        with mock.patch.object(remote_catalogs, "build_opener", return_value=Elsewhere()):
            with self.assertRaises(ValueError):
                remote_catalogs._fetch_tap_job(base, {"QUERY": "SELECT 1"})


class QuadraticBackgroundTest(unittest.TestCase):
    def test_stored_planes_still_evaluate_and_a_quadratic_is_recovered(self):
        u, v = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 7))
        plane = (3.0, 2.0, -1.0)
        np.testing.assert_allclose(evaluate_background(plane, u, v), 3.0 + 2.0 * u - 1.0 * v)
        self.assertEqual(evaluate_background((5.0,), 0.3, 0.2), 5.0)
        self.assertEqual(BACKGROUND_TERMS["quadratic"], 6)
        shape = (NOISE_BLOCK * 24, NOISE_BLOCK * 32)
        rows, columns = np.indices((24, 32))
        bu = ((columns + 0.5) * NOISE_BLOCK - 0.5 - (shape[1] - 1) / 2) / shape[1]
        bv = ((rows + 0.5) * NOISE_BLOCK - 0.5 - (shape[0] - 1) / 2) / shape[0]
        truth = (10.0, 4.0, -3.0, 8.0, 2.0, -6.0)
        difference = evaluate_background(truth, bu, bv) + np.random.default_rng(1).normal(0, 0.05, bu.shape)
        difference[5, 7] = 500.0                            # a star residual, clipped
        np.testing.assert_allclose(_fit_background(difference, shape, "quadratic"), truth, atol=0.1)
        fitted_plane = _fit_background(difference, shape, "plane")
        self.assertEqual(fitted_plane[3:], (0.0, 0.0, 0.0))
        self.assertEqual(resolve_stack_options({}, "dso")["background"], "quadratic")
        self.assertEqual(resolve_stack_options({"channel_map": "swap_rg"}, "dso")["channel_map"], "swap_rg")
        with self.assertRaises(ValueError):
            resolve_stack_options({"channel_map": "rgb_backwards"}, "dso")


class CoverageTest(unittest.TestCase):
    def test_coverage_counts_frames_and_processing_crops_partial_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index, shift in enumerate((0.0, 40.0)):
                header = fits.Header({"ALNSDX": shift, "ALNSDY": 0.0, "MERFLIP": False, "ALNROT": 0.0})
                path = root / f"aligned_{index}.fits"
                fits.PrimaryHDU(np.zeros((8, 8), np.float32), header).writeto(path)
                paths.append(path)
            coverage = frame_coverage(paths, SHAPE, step=4)
            self.assertAlmostEqual(float(coverage[100, 10]), 0.5)
            self.assertAlmostEqual(float(coverage[100, 200]), 1.0)

            imaging = root / "imaging"
            imaging.mkdir()
            rng = np.random.default_rng(2)
            cube = (100 + rng.normal(0, 1, (3, *SHAPE))).astype(np.float32)
            fits.PrimaryHDU(cube, wcs_header()).writeto(imaging / "rgb_linear.fits")
            fits.PrimaryHDU(np.round(coverage * 100).astype(np.uint8)).writeto(imaging / "coverage.fits")
            summary = process_image(imaging, {"color": "off", "background": "off", "noise_reduction": 0},
                                    log=lambda _: None)
            box = next(step for step in summary["steps"] if step["step"] == "crop")["box"]
            self.assertGreaterEqual(box["x0"], 40)
            self.assertEqual(summary["width"], SHAPE[1] - box["x0"])


if __name__ == "__main__":
    unittest.main()
