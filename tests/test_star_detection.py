"""Sky background and star finding used by the photometry pipeline's blend check."""
import math
import unittest

import numpy as np
from scipy.spatial import cKDTree

from neon_photometry import star_detection


def gaussian_field(shape=(300, 400), stars=250, fwhm=3.0, seed=1):
    rng = np.random.default_rng(seed)
    positions = np.column_stack([rng.uniform(15, shape[1] - 15, stars), rng.uniform(15, shape[0] - 15, stars)])
    fluxes = 10 ** rng.uniform(3.0, 5.0, stars)
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    yy, xx = np.indices(shape)
    image = np.zeros(shape, np.float64)
    for (x, y), flux in zip(positions, fluxes):
        image += flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
    return image.astype(np.float32), positions, fluxes


class StarDetectionTest(unittest.TestCase):
    def test_find_stars_recovers_positions(self):
        image, positions, _ = gaussian_field(fwhm=3.2)
        noisy = image + np.random.default_rng(2).normal(0, 5, image.shape).astype(np.float32)
        stars = star_detection.find_stars(noisy, noise=5.0, fwhm=3.0, threshold=10)
        self.assertGreater(len(stars), 150)
        distance, _ = cKDTree(positions).query(stars.xy)
        self.assertGreater(np.mean(distance < 1.0), 0.9)
        self.assertAlmostEqual(float(np.median(stars.fwhm)), 3.2, delta=0.6)
        self.assertEqual(len(stars.subset(stars.flux > np.median(stars.flux))), len(stars) // 2)

    def test_empty_image_gives_no_stars(self):
        stars = star_detection.find_stars(np.zeros((64, 64), np.float32), noise=1.0)
        self.assertEqual(len(stars), 0)
        self.assertEqual(stars.xy.shape, (0, 2))

    def test_background_follows_a_gradient(self):
        yy, xx = np.mgrid[0:256, 0:384]
        sky = (100 + 0.2 * xx + 0.1 * yy).astype(np.float32)
        image, _, _ = gaussian_field(shape=(256, 384), fwhm=3.0)
        noise = np.random.default_rng(4).normal(0, 3, sky.shape).astype(np.float32)
        level, _ = star_detection.background(sky + image + noise, tile=32)
        inner = np.s_[32:-32, 32:-32]
        self.assertLess(np.abs(level[inner] - sky[inner]).max(), 3.0)
        # The noise map measures pixel noise, not the gradient.
        _, sigma = star_detection.background(sky + noise, tile=32)
        self.assertAlmostEqual(float(np.median(sigma[inner])), 3.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
