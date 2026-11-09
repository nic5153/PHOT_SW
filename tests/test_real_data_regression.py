"""Optional regression test against a real observing run.

Synthetic tests only exercised small rotations, which is how a multi-night
camera-rotation failure went unnoticed. Point NEON_REAL_DATA_DIR at a run with
a Lights/ folder spanning several nights (e.g. the IC5146 run) to check that
frames from every night register reliably against the first one. Raw frames
are only read; nothing is written next to them.
"""
import os
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.alignment import estimate_alignment, prepare_translation_reference
from neon_photometry.calibration import observing_night
from neon_photometry.fitsio import FITS_SUFFIXES, frame_sort_key, read_fits

ROOT = os.environ.get("NEON_REAL_DATA_DIR", "")


@unittest.skipUnless(ROOT and (Path(ROOT) / "Lights").is_dir(), "set NEON_REAL_DATA_DIR to a run with a Lights/ folder")
class RealDataRegistrationTest(unittest.TestCase):
    def test_every_night_registers_against_the_first(self):
        lights = sorted((path for path in (Path(ROOT) / "Lights").rglob("*") if path.suffix.lower() in FITS_SUFFIXES),
                        key=frame_sort_key)
        by_night = defaultdict(list)
        for path in lights:
            by_night[observing_night(fits.getheader(path))].append(path)
        nights = sorted(by_night, key=lambda night: night or "")
        # Like the pipeline, register dark-subtracted frames: in raw frames the
        # fixed hot-pixel clusters outnumber real stars.
        darks = sorted(path for path in (Path(ROOT) / "Darks").glob("*") if path.suffix.lower() in FITS_SUFFIXES)
        dark = np.median(np.stack([read_fits(path)[0] for path in darks[:9]]), axis=0) if darks else 0.0

        def calibrated(path):
            return read_fits(path)[0] - dark

        reference = prepare_translation_reference(calibrated(by_night[nights[0]][0]))
        angles = {}
        for night in nights:
            frames = by_night[night]
            for path in (frames[0], frames[len(frames) // 2]):
                with self.subTest(night=night, frame=path.name):
                    transform = estimate_alignment(reference, calibrated(path))
                    self.assertTrue(transform.reliable, transform.describe())
                    # Frames here are only dark-subtracted (no flat), so allow
                    # more centroid scatter than the ~0.25 px of fully calibrated frames.
                    self.assertLess(transform.residual_px, 1.0, transform.describe())
                    angle = transform.rotation_deg + (180.0 if transform.meridian_flipped else 0.0)
                    angles.setdefault((night, transform.meridian_flipped), []).append(angle)
        for key, values in angles.items():
            # Frames from one night and pier side share a camera angle.
            self.assertLess(np.ptp(values), 0.3, f"{key}: {values}")


if __name__ == "__main__":
    unittest.main()
