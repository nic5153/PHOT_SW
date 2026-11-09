"""End-to-end epoch survey on synthetic M31-like frames (no plate solver or network needed)."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from neon_photometry import dia
from neon_photometry.epoch_search import run_survey
from neon_photometry.epoch_survey import init_survey

CENTRE = (10.6847, 41.2690)
SCALE = 1.5 / 3600
SHAPE = (300, 400)
TRANSIENT = (10.6847 + 40 * SCALE / math.cos(math.radians(41.269)), 41.2690 - 25 * SCALE)


def frame_wcs(dx: float, dy: float, flipped: bool) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(CENTRE)
    wcs.wcs.crpix = [(SHAPE[1] + 1) / 2 + dx, (SHAPE[0] + 1) / 2 + dy]
    sign = -1 if flipped else 1
    wcs.wcs.cd = [[-SCALE * sign, 0], [0, SCALE * sign]]
    return wcs


class EpochSurveyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.camera, cls.survey = root / "camera", root / "survey"
        rng = np.random.default_rng(7)
        # A fixed sky: stars plus a smooth "bulge".
        star_ra = CENTRE[0] + rng.uniform(-170, 170, 300) * SCALE / math.cos(math.radians(CENTRE[1]))
        star_dec = CENTRE[1] + rng.uniform(-125, 125, 300) * SCALE
        star_flux = 10 ** rng.uniform(3.3, 5.3, 300)                 # ADU per 30 s
        nights = ["2026-10-02", "2026-10-03", "2026-10-04"]
        cls.transient_frames = []
        cls.artifacts = []
        for night_index, day in enumerate(nights):
            for visit in range(2):
                flipped = visit == 1          # a meridian flip between the hourly visits, as at the telescope
                fwhm = 2.6 + 0.3 * visit + 0.2 * night_index
                for exposure_index in range(3):
                    start = Time(f"{day}T05:00:00") + (visit * 60 + exposure_index * 1.1) * 60 / 86400
                    dx, dy = rng.uniform(-3, 3, 2)
                    wcs = frame_wcs(dx, dy, flipped)
                    image = np.full(SHAPE, 800.0, np.float32)
                    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
                    cx, cy = wcs.world_to_pixel_values(*CENTRE)
                    image += 1500 * np.exp(-np.hypot((xx - cx) / 1.6, yy - cy) / 40)
                    px, py = wcs.world_to_pixel_values(star_ra, star_dec)
                    for x, y, flux in zip(px, py, star_flux):
                        rows, columns, values = dia.gaussian_stamp(SHAPE, x, y, flux, fwhm)
                        image[rows, columns] += values
                    if night_index == 2:      # the transient appears on night 3
                        x, y = (float(v) for v in wcs.world_to_pixel_values(*TRANSIENT))
                        rows, columns, values = dia.gaussian_stamp(SHAPE, x, y, 6000.0, fwhm)
                        image[rows, columns] += values
                        cls.transient_frames.append((x, y))
                    if night_index == 1 and visit == 1:   # minor planets crossing during one visit
                        for x0, step in ((120, 4.0), (300, 1.3)):     # fast (clipped from the stack) and slow
                            x, y = x0 + step * exposure_index, 200.0
                            rows, columns, values = dia.gaussian_stamp(SHAPE, x, y, 6000.0, fwhm)
                            image[rows, columns] += values
                            cls.artifacts.append(tuple(float(v) for v in wcs.pixel_to_world_values(x, y)))
                    noisy = image + rng.normal(0, 1, SHAPE) * np.sqrt(image + 25)
                    if night_index == 2 and visit == 0 and exposure_index == 1:
                        noisy[60, 300] += 8000        # cosmic ray in a single exposure
                        cls.artifacts.append(tuple(float(v) for v in wcs.pixel_to_world_values(300, 60)))
                    header = wcs.to_header()
                    header.update({"OBJECT": "M31", "IMAGETYP": "Light Frame", "FILTER": "Lum", "EXPTIME": 30.0,
                                   "GAIN": 100, "OFFSET": 50, "XBINNING": 1, "DATE-OBS": start.isot,
                                   "SITELAT": "+32 13 33.6", "SITELONG": "-110 58 28.9", "ELEVATIO": 759,
                                   "OBJCTRA": "00 42 44", "OBJCTDEC": "+41 16 09"})
                    path = cls.camera / day / "M31" / f"L_Lum_M31_{night_index}{visit}{exposure_index}_Bin1x1_30s.fit"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fits.PrimaryHDU(np.clip(noisy, 0, 65535).astype(np.uint16), header).writeto(path)
        init_survey(cls.survey, name="M31", objects=["M31"], sources=[str(cls.camera)], photometric_catalog="",
                    reference={"epochs": ["e001", "e002"], "min_nights": 2})
        cls.messages = []
        cls.result = run_survey(cls.survey, log=cls.messages.append)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def rows(self, relative):
        with (self.survey / relative).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_every_visit_processed(self):
        self.assertEqual(self.result["visits"], {"done": 6}, "\n".join(self.messages[-20:]))
        visits = self.rows("tables/visits.csv")
        self.assertEqual(len(visits), 6)
        self.assertTrue(all(v["status"] == "done" for v in visits))
        self.assertEqual(len(self.rows("tables/frames.csv")), 18)
        self.assertEqual(len(self.rows("tables/epochs.csv")), 3)
        self.assertTrue((self.survey / "fields" / "f01" / "e003" / "dates.csv").exists())
        self.assertTrue((self.survey / "fields" / "f01" / "e003" / "rms_epoch_e003.fits.fz").exists())

    def test_transient_is_confirmed_the_same_night(self):
        candidates = self.rows("candidates/candidates_all.csv")
        cos_dec = math.cos(math.radians(TRANSIENT[1]))
        near = [c for c in candidates if math.hypot((float(c["ra"]) - TRANSIENT[0]) * cos_dec,
                                                     float(c["dec"]) - TRANSIENT[1]) * 3600 < 2.0]
        self.assertEqual(len(near), 1, candidates)
        candidate = near[0]
        self.assertEqual(candidate["status"], "confirmed")
        self.assertEqual(candidate["same_night_confirmed"], "True")
        self.assertTrue(candidate["first_detection_visit"].startswith("e003"))
        self.assertTrue(candidate["last_nondetection_mjd"])                 # night 2 is a measured non-detection
        self.assertIn("nova candidate", candidate["type"])
        lc = self.rows(candidate["lc_file"])
        self.assertEqual(len(lc), 6)
        before = [r for r in lc if r["epoch"] != "e003"]
        self.assertTrue(all(abs(float(r["snr"])) < 4 for r in before))
        self.assertTrue(all(r["bjd_tdb"] for r in lc))
        self.assertTrue((self.survey / "candidates" / candidate["object"] / "report.txt").exists())
        self.assertTrue((self.survey / "candidates" / "index.html").exists())

    def test_workstation_snapshot(self):
        from neon_photometry.server import epoch_survey_snapshot
        snapshot = epoch_survey_snapshot(str(self.survey))
        self.assertTrue(snapshot["configured"])
        self.assertEqual(len(snapshot["epochs"]), 3)
        self.assertEqual(sorted(snapshot["references"]), ["f01", "f02"])     # one reference per pier side
        confirmed = [c for c in snapshot["candidates"] if c["status"] == "confirmed"]
        self.assertEqual(len(confirmed), 1)
        self.assertTrue(confirmed[0]["stamps"] and confirmed[0]["lc_path"])
        self.assertIn("candidates_all.csv", snapshot["tables"])
        self.assertFalse(snapshot["watch"]["watching"])

    def test_cosmic_ray_and_minor_planet_are_not_candidates(self):
        confirmed = [c for c in self.rows("candidates/candidates_all.csv") if c["status"] in ("new", "confirmed")]
        self.assertEqual(len(confirmed), 1, confirmed)
        detections = self.rows("candidates/detections.csv")
        for ra, dec in self.artifacts:
            near = [d for d in detections if math.hypot((float(d["ra"]) - ra) * math.cos(math.radians(dec)),
                                                         float(d["dec"]) - dec) * 3600 < 8]
            self.assertFalse([d for d in near if d["status"] == "pass"], near)
        slow = [d for d in detections if d["visit"] == "e002_v02" and d["status"] == "reject"]
        self.assertTrue(any(reason in d["reasons"] for d in slow for reason in ("moving", "inconsistent_flux")), slow)


if __name__ == "__main__":
    unittest.main()
