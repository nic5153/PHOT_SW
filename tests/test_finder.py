import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from neon_photometry import finder
from neon_photometry.psf import moffat_2d

SIZE = 240
STARS = [(120.3, 118.7, 40000.0), (60.2, 70.5, 60000.0), (180.4, 60.1, 50000.0), (70.6, 190.3, 45000.0),
         (190.2, 185.4, 55000.0), (150.5, 150.2, 30000.0), (95.1, 160.8, 35000.0), (40.4, 130.2, 50000.0),
         (200.3, 120.6, 42000.0), (130.7, 40.2, 38000.0)]


def _wcs_header():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [121, 120]
    wcs.wcs.crval = [323.58218, 51.64917]
    wcs.wcs.cdelt = [-1.05 / 3600, -1.05 / 3600]  # north down, east right: the chart must flip both
    return wcs.to_header()


def _frame(rng, target_flux, seeing=1.0):
    yy, xx = np.indices((SIZE, SIZE))
    image = np.full((SIZE, SIZE), 1000.0)
    for index, (x, y, flux) in enumerate(STARS):
        flux = target_flux if index == 0 else flux
        alpha = 3.0 * seeing
        image += moffat_2d((xx, yy), flux / (np.pi * alpha ** 2 / 2.5), x, y, alpha, alpha, 0.0, 0.0, 3.5)
    return rng.normal(image, 15.0)


class FinderChartTests(unittest.TestCase):
    def test_variable_identified_and_change_measured_against_the_field(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            header = _wcs_header()
            fits.writeto(out / "aligned_stack.fits", _frame(rng, 30000.0).astype(np.float32), header)
            (out / "aligned").mkdir()
            frames = []
            for night, flux, seeing in (("2026-10-01", 40000.0, 1.0), ("2026-10-07", 2500.0, 1.3)):
                for k in range(4):
                    path = out / "aligned" / f"{night}_{k}.fits"
                    fits.writeto(path, _frame(rng, flux, seeing).astype(np.float32), header)
                    frames.append({"aligned": str(path), "included": True, "observing_night": night,
                                   "sky_level": 1000.0 + k})
            (out / "calibration_manifest.json").write_text(json.dumps({"frames": frames}))
            wcs = WCS(header)
            ra, dec = wcs.all_pix2world([[STARS[0][0], STARS[0][1]]], 0)[0]
            gaia = [{"id": "1", "ra": float(ra), "dec": float(dec), "g": 17.3, "variable": True}]
            for x, y, _ in STARS[1:]:
                sra, sdec = wcs.all_pix2world([[x, y]], 0)[0]
                gaia.append({"id": f"s{x:.0f}", "ra": float(sra), "dec": float(sdec), "g": 16.0, "variable": False})
            vsx = [{"name": "MGAB-V233", "ra": float(ra), "dec": float(dec), "type": "UGER", "range": "15-19"}]
            with mock.patch.object(finder, "_catalogues", return_value=(gaia, vsx)), \
                    mock.patch.object(finder, "ZOOM_ARCSEC", 110.0):
                summary = finder.write_finder_chart(out, STARS[0][0] + 0.2, STARS[0][1] - 0.1, label="MGAB-V233",
                                                    destination=out / "finder.png")
            self.assertTrue(Path(summary["png"]).exists())
            self.assertLess(summary["vsx_match"]["offset_arcsec"], 0.5)
            self.assertTrue(summary["gaia_match"]["variable"])
            self.assertEqual([n["night"] for n in summary["nights"]], ["2026-10-01", "2026-10-07"])
            # 40000 -> 2500 is 3.0 mag; worse seeing on night 2 is removed by the field stars.
            self.assertAlmostEqual(summary["change_vs_field_mag"], 3.0, delta=0.35)
            self.assertLess(abs(summary["field_change_mag"]["median"]), 0.6)


if __name__ == "__main__":
    unittest.main()
