import unittest
from dataclasses import MISSING, fields

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time

from neon_photometry.fitsio import _offline_earth_orientation, computed_airmass
from neon_photometry.models import PhotometryMeasurement, StarPosition
from neon_photometry.pipeline import _RunNotes, _apply_exoplanet_detrending, _apply_timing, _frame_timing


# William Herschel Telescope, as in astropy's barycentric-correction tests.
WHT_HEADER = {"SITELAT": "+28 45 30", "SITELONG": "-17 52 48", "ELEVATIO": 2327}
STAR_RA, STAR_DEC = "08 08 08", "+32 00 00"
MIDPOINT_JD_UTC = 2456326.4583333333  # 2013-02-02T23:00:00 UTC
# Barycentric light-travel time for that star, site and time: 460.58538779827836 s,
# a reference value that agrees with an independent SLALIB implementation to 20 us.
LIGHT_TRAVEL_S = 460.58538779827836
TT_MINUS_UTC_S = 35 + 32.184  # leap seconds in force in 2013 plus TT - TAI


def tdb_minus_tt(jd):
    """Leading periodic terms of TDB - TT (accurate to ~30 us)."""
    g = np.deg2rad(357.53 + 0.98560028 * (jd - 2451545.0))
    return 0.001657 * np.sin(g) + 0.000014 * np.sin(2 * g)


def blank_rows(count, **values):
    required = {item.name: 0.0 for item in fields(PhotometryMeasurement) if item.default is MISSING}
    return [PhotometryMeasurement(**{**required, "jd": None, **values}) for _ in range(count)]


def timed_rows(headers):
    rows = blank_rows(len(headers))
    timings = [_frame_timing(header) for header in headers]
    for row, timing in zip(rows, timings):
        row.jd = timing.jd
    return rows, timings


class BarycentricTimeTest(unittest.TestCase):
    def header(self, **extra):
        # A 60 s exposure centred on 23:00:00 UTC.
        return fits.Header({"DATE-OBS": "2013-02-02T22:59:30", "EXPTIME": 60, **WHT_HEADER, **extra})

    def expected_bjd(self):
        return MIDPOINT_JD_UTC + (TT_MINUS_UTC_S + tdb_minus_tt(MIDPOINT_JD_UTC) + LIGHT_TRAVEL_S) / 86400

    def test_bjd_tdb_matches_reference_value(self):
        header = self.header(OBJCTRA=STAR_RA, OBJCTDEC=STAR_DEC)
        rows, timings = timed_rows([header])
        messages = []
        summary = _apply_timing(rows, timings, StarPosition("T", 10, 10), None, header, _RunNotes(messages.append))
        self.assertAlmostEqual(rows[0].jd, MIDPOINT_JD_UTC, delta=1e-9)  # UTC column untouched
        self.assertAlmostEqual(rows[0].bjd_tdb, self.expected_bjd(), delta=0.3e-3 / 86400)
        self.assertEqual(summary["position_source"], "pointing")
        self.assertIn("telescope pointing", "\n".join(messages))

    def test_wcs_position_at_target_pixel_is_preferred_over_pointing(self):
        star = SkyCoord(STAR_RA + " " + STAR_DEC, unit=(u.hourangle, u.deg))
        # WCS reference pixel (FITS 1-based 101, 81) is the target's 0-based (100, 80).
        header = self.header(OBJCTRA="02 00 00", OBJCTDEC="-10 00 00",
                             CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRPIX1=101.0, CRPIX2=81.0,
                             CRVAL1=star.ra.deg, CRVAL2=star.dec.deg, CDELT1=-0.0003, CDELT2=0.0003)
        rows, timings = timed_rows([header])
        summary = _apply_timing(rows, timings, StarPosition("T", 100, 80), header, header, _RunNotes(lambda _: None))
        self.assertEqual(summary["position_source"], "wcs")
        self.assertAlmostEqual(summary["ra_deg"], star.ra.deg, delta=1e-9)
        self.assertAlmostEqual(rows[0].bjd_tdb, self.expected_bjd(), delta=0.3e-3 / 86400)

    def test_utc_is_never_labelled_barycentric(self):
        header = self.header()
        rows, timings = timed_rows([header])
        messages = []
        _apply_timing(rows, timings, StarPosition("T", 10, 10), None, header, _RunNotes(messages.append))
        self.assertIsNone(rows[0].bjd_tdb)
        self.assertAlmostEqual(rows[0].jd, MIDPOINT_JD_UTC, delta=1e-9)
        self.assertIn("BJD_TDB and computed airmass are unavailable", "\n".join(messages))

    def test_missing_site_falls_back_to_the_geocentre(self):
        header = fits.Header({"DATE-OBS": "2013-02-02T22:59:30", "EXPTIME": 60,
                              "OBJCTRA": STAR_RA, "OBJCTDEC": STAR_DEC})
        rows, timings = timed_rows([header])
        messages = []
        _apply_timing(rows, timings, StarPosition("T", 10, 10), None, header, _RunNotes(messages.append))
        self.assertAlmostEqual(rows[0].bjd_tdb, self.expected_bjd(), delta=0.021 / 86400)
        self.assertIsNone(rows[0].airmass)
        self.assertIn("geocentric", "\n".join(messages))


class AirmassTest(unittest.TestCase):
    site = (28.758333333333333, -17.88, 2327.0)
    jd = 2461304.82

    def sky_position(self, altitude):
        location = EarthLocation.from_geodetic(self.site[1] * u.deg, self.site[0] * u.deg, self.site[2] * u.m)
        with _offline_earth_orientation():
            horizontal = AltAz(alt=altitude * u.deg, az=180 * u.deg,
                               obstime=Time(self.jd, format="jd", scale="utc"), location=location)
            icrs = SkyCoord(horizontal).transform_to("icrs")
        return float(icrs.ra.deg), float(icrs.dec.deg)

    def test_computed_airmass_reference_values(self):
        # Young (1994): 1 at the zenith and 1.99172 at a 60 degree zenith angle.
        self.assertAlmostEqual(computed_airmass([self.jd], *self.sky_position(90), self.site)[0], 1.0, delta=1e-5)
        self.assertAlmostEqual(computed_airmass([self.jd], *self.sky_position(30), self.site)[0], 1.99172, delta=2e-4)
        self.assertTrue(np.isnan(computed_airmass([self.jd], *self.sky_position(-5), self.site)[0]))

    def test_airmass_column_prefers_header_then_computes(self):
        ra, dec = self.sky_position(45)
        base = {"EXPTIME": 0, "SITELAT": "+28 45 30", "SITELONG": "-17 52 48", "ELEVATIO": 2327,
                "DATE-OBS": Time(self.jd, format="jd").isot}
        position = SkyCoord(ra * u.deg, dec * u.deg).to_string("hmsdms", sep=" ").split(" ")
        pointing = {"OBJCTRA": " ".join(position[:3]), "OBJCTDEC": " ".join(position[3:])}
        headers = [fits.Header({**base, **pointing, "AIRMASS": 1.5}), fits.Header({**base, **pointing})]
        rows, timings = timed_rows(headers)
        _apply_timing(rows, timings, StarPosition("T", 1, 1), None, headers[0], _RunNotes(lambda _: None))
        self.assertEqual((rows[0].airmass, rows[0].airmass_source), (1.5, "header"))
        self.assertEqual(rows[1].airmass_source, "computed")
        self.assertAlmostEqual(rows[1].airmass, 1.0 / np.cos(np.deg2rad(45)), delta=3e-3)


class AirmassDetrendingTest(unittest.TestCase):
    def rows(self, flipped=None):
        time = np.linspace(-0.1, 0.1, 21)
        airmass = 1.1 + 40 * time**2  # curved in time, as near transit
        rows = blank_rows(len(time), filter_name="R")
        for index, row in enumerate(rows):
            row.jd = 2461304.8 + time[index]
            row.airmass = float(airmass[index])
            row.relative_aperture_flux = float(0.8 * (1 - 0.03 * (airmass[index] - 1)))
            row.relative_psf_flux = row.relative_aperture_flux
            if flipped is not None:
                row.meridian_flipped = index >= flipped
        return rows

    def test_airmass_regressor_removes_extinction(self):
        with_airmass = self.rows()
        details = _apply_exoplanet_detrending(with_airmass, "polynomial", 1, airmass=True)
        detrended = np.array([row.relative_aperture_detrended_flux for row in with_airmass])
        np.testing.assert_allclose(detrended, 1.0, atol=1e-9)
        coefficient = details["groups"]["R"]["aperture"]["airmass_coefficient"]
        self.assertAlmostEqual(coefficient, -0.8 * 0.03, delta=1e-9)
        without = self.rows()
        _apply_exoplanet_detrending(without, "polynomial", 1)
        self.assertGreater(np.std([row.relative_aperture_detrended_flux for row in without]), 1e-3)

    def test_airmass_regressor_respects_the_meridian_flip_rule(self):
        rows = self.rows(flipped=10)
        details = _apply_exoplanet_detrending(rows, "polynomial", 1, airmass=True)
        self.assertEqual(details["method"], "none")
        self.assertTrue(all(row.relative_aperture_detrended_flux is None for row in rows))

    def test_missing_airmass_or_svg_skips_the_regressor_with_a_note(self):
        rows = self.rows()
        rows[4].airmass = None
        details = _apply_exoplanet_detrending(rows, "polynomial", 1, airmass=True)
        self.assertIn("airmass missing", details["groups"]["R"]["airmass_note"])
        self.assertNotIn("airmass_coefficient", details["groups"]["R"]["aperture"])
        details = _apply_exoplanet_detrending(self.rows(), "svg", 2, airmass=True)
        self.assertIn("polynomial", details["groups"]["R"]["airmass_note"])


if __name__ == "__main__":
    unittest.main()
