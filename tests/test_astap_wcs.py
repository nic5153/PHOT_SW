from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from neon_photometry.fitsio import header_has_wcs
from neon_photometry.wcs_solver import _solve_with_astap, ensure_wcs


class AstapWcsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "light.fit"
        self.original = fits.Header({"DATE-OBS": "2026-09-21T05:25:07", "EXPTIME": 4,
                                     "FILTER": "Lum", "GAIN": 100, "OFFSET": 50})
        fits.writeto(self.path, np.arange(120, dtype=np.uint16).reshape(10, 12), self.original)
        self.original = fits.getheader(self.path)
        self.original_bytes = self.path.read_bytes()
        self.solved = fits.PrimaryHDU().header
        self.solved.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                            "CRPIX1": 6.5, "CRPIX2": 5.5,
                            "CRVAL1": 339.4497, "CRVAL2": 1.5339,
                            "CD1_1": -0.00029, "CD1_2": 0.0000018,
                            "CD2_1": -0.0000018, "CD2_2": -0.00029,
                            "PLTSOLVD": True,
                            "DATE-OBS": "2000-01-01T00:00:00", "EXPTIME": 999})

    def run_solver(self, payload, returncode=0):
        messages = []

        def solve(*args, **kwargs):
            if payload is not None:
                self.path.with_suffix(".wcs").write_bytes(payload)
            return subprocess.CompletedProcess(args[0], returncode, "", "")

        with patch("neon_photometry.wcs_solver.subprocess.run", side_effect=solve):
            result = _solve_with_astap(self.path, self.original, "astap.exe", messages.append)
        return result, messages

    def test_astap_text_and_fits_headers_preserve_image_metadata(self):
        for separator, padding in (("\n", False), ("\r\n", False), ("", True)):
            with self.subTest(separator=repr(separator)):
                payload = self.solved.tostring(sep=separator, padding=padding).encode("ascii")
                result, _ = self.run_solver(payload)
                self.assertTrue(header_has_wcs(result))
                for key in ("NAXIS", "NAXIS1", "NAXIS2", "BITPIX", "BZERO", "BSCALE",
                            "DATE-OBS", "EXPTIME", "FILTER", "GAIN", "OFFSET"):
                    self.assertEqual(result[key], self.original[key], key)
                np.testing.assert_allclose(WCS(result).all_pix2world([[6.5, 5.5]], 1),
                                           [[339.4497, 1.5339]], atol=1e-8)
                self.assertTrue(result["PLTSOLVD"])
                self.assertEqual(self.path.read_bytes(), self.original_bytes)

    def test_invalid_outputs_are_logged_and_left_unsolved(self):
        no_solution = fits.Header({"PLTSOLVD": False})
        incomplete = self.solved.copy()
        del incomplete["CRVAL1"]
        singular = self.solved.copy()
        singular["CD1_1"] = singular["CD1_2"] = 0.0
        payloads = [b"", b"not a FITS header\n", no_solution.tostring(sep="\n", padding=False).encode(),
                    incomplete.tostring(sep="\n", padding=False).encode(),
                    singular.tostring(sep="\n", padding=False).encode()]
        for payload in payloads:
            with self.subTest(payload=payload[:40]):
                result, messages = self.run_solver(payload)
                self.assertIsNone(result)
                self.assertTrue(any("WCS output rejected" in message for message in messages))

    def test_failed_solve_does_not_reuse_stale_wcs(self):
        self.path.with_suffix(".wcs").write_text(self.solved.tostring(sep="\n", padding=False))
        result, _ = self.run_solver(None, returncode=1)
        self.assertIsNone(result)
        self.assertFalse(self.path.with_suffix(".wcs").exists())

    def test_invalid_wcs_does_not_bypass_selection_gate(self):
        def solve(*args, **kwargs):
            self.path.with_suffix(".wcs").write_text("invalid output\n")
            return subprocess.CompletedProcess(args[0], 0, "", "")

        with patch("neon_photometry.wcs_solver.find_plate_solver", return_value=("astap", "astap.exe")), \
             patch("neon_photometry.wcs_solver.subprocess.run", side_effect=solve):
            result = ensure_wcs(self.path, self.original, "auto", self.path.parent, lambda _: None)
        self.assertFalse(header_has_wcs(result))
        self.assertEqual(result, self.original)


if __name__ == "__main__":
    unittest.main()
