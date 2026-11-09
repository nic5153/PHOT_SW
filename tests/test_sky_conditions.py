import unittest
from types import SimpleNamespace

import numpy as np

from neon_photometry.pipeline import _FrameComparisons, _clear_sky_line, _flag_sky_conditions


def _run(airmass, cloud, patchy=()):
    """Six comparison stars dimmed by extinction (0.15 mag/airmass) plus cloud; patchy frames dim unevenly."""
    rng = np.random.default_rng(0)
    base = np.array([1.0, 0.8, 1.3, 0.9, 1.1, 0.7]) * 1e5
    records, measurements = [], []
    for i, (x, loss) in enumerate(zip(airmass, cloud)):
        dim = 10 ** (-0.4 * (0.15 * x + loss))
        stars = base * dim * (1 + rng.normal(0, 0.003, base.size))
        if i in patchy:
            stars = stars * np.array([1.0, 0.7, 1.0, 1.25, 0.8, 1.0])
        records.append(_FrameComparisons("L", [f"C{k}" for k in range(6)], stars, np.full(6, 50.0),
                                         stars, np.zeros(6, bool)))
        measurements.append(SimpleNamespace(comparison_aperture_flux=float(stars.sum()), airmass=float(x),
                                            transparency_loss_mag=None, comparison_dispersion_mag=None, sky_flag=""))
    return records, measurements


class SkyConditionTests(unittest.TestCase):
    def test_clear_line_follows_the_bright_envelope(self):
        x = np.linspace(1.1, 2.4, 80)
        m = 10.0 + 0.15 * x
        m[50:60] += 0.4  # cloud only removes light
        zero, slope = _clear_sky_line(x, m)
        self.assertAlmostEqual(slope, 0.15, delta=0.02)
        self.assertAlmostEqual(zero, 10.0, delta=0.03)

    def test_cloud_patchy_and_low_altitude_frames_are_flagged_not_removed(self):
        airmass = np.concatenate([np.linspace(1.1, 2.3, 60), np.linspace(2.6, 3.0, 5)])
        cloud = np.zeros(airmass.size)
        cloud[40:46] = 0.35
        records, measurements = _run(airmass, cloud, patchy={20, 21})
        log: list[str] = []
        _flag_sky_conditions([measurements], records, log.append)
        flags = [m.sky_flag for m in measurements]
        self.assertEqual(len(flags), airmass.size)
        self.assertTrue(all(flags[i] == "cloud" for i in range(40, 46)), flags[38:48])
        self.assertEqual(flags[20], "patchy cloud")
        self.assertEqual(flags[21], "patchy cloud")
        self.assertTrue(all(f == "low altitude" for f in flags[60:]))
        self.assertEqual(flags.count("clear"), airmass.size - 6 - 2 - 5)
        self.assertAlmostEqual(measurements[42].transparency_loss_mag, 0.35, delta=0.03)
        self.assertLess(abs(measurements[10].transparency_loss_mag), 0.02)
        self.assertTrue(any("6 frame(s) lose more than 0.10 mag" in line for line in log), log)


if __name__ == "__main__":
    unittest.main()
