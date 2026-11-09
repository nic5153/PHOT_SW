import math
import unittest

import numpy as np

from neon_photometry import dia


def star_field(shape=(300, 400), stars=250, fwhm=3.0, seed=1, positions=None, fluxes=None):
    rng = np.random.default_rng(seed)
    if positions is None:
        positions = np.column_stack([rng.uniform(10, shape[1] - 10, stars), rng.uniform(10, shape[0] - 10, stars)])
        fluxes = 10 ** rng.uniform(3.0, 5.0, stars)
    image = np.zeros(shape, np.float32)
    for (x, y), flux in zip(positions, fluxes):
        rows, columns, values = dia.gaussian_stamp(shape, x, y, flux, fwhm)
        image[rows, columns] += values
    return image, positions, fluxes


class DiaTest(unittest.TestCase):
    def test_find_stars_and_fwhm(self):
        image, positions, fluxes = star_field(fwhm=3.2)
        rng = np.random.default_rng(2)
        noisy = image + rng.normal(0, 5, image.shape).astype(np.float32)
        stars = dia.find_stars(noisy, noise=5.0, fwhm=3.0, threshold=10)
        self.assertGreater(len(stars), 150)
        index, _ = dia.match_points(stars.xy, positions, 1.0)
        self.assertGreater(index.size, 0.9 * len(stars))
        self.assertAlmostEqual(dia.measure_fwhm(noisy, stars), 3.2, delta=0.25)

    def test_polymap_and_resample_recover_a_rotation(self):
        image, positions, fluxes = star_field(fwhm=3.0)
        angle = math.radians(1.5)
        matrix = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        centre = np.array([200.0, 150.0])
        moved = (positions - centre) @ matrix.T + centre + [4.3, -2.7]
        other, _, _ = star_field(fwhm=3.0, positions=moved, fluxes=fluxes)
        # Map grid (first image) -> second image from the star pairs.
        mapping = dia.PolyMap.fit(positions, moved, order=2)
        self.assertLess(mapping.rms, 1e-6)
        back = dia.resample({"data": (other, 3)}, mapping, image.shape)["data"]
        inner = np.s_[30:-30, 30:-30]
        residual = np.nan_to_num(back[inner] - image[inner])
        self.assertLess(np.abs(residual).max(), 0.05 * image.max())

    def test_refine_map_converges_from_a_rough_guess(self):
        _, positions, _ = star_field()
        target = positions + [3.0, 1.5]
        rough = dia.PolyMap.fit(positions, positions + [1.0, 0.0], order=1)
        refined = dia.refine_map(rough, target, positions, order=1)
        x, y = refined(positions[:, 0], positions[:, 1])
        np.testing.assert_allclose(np.column_stack([x, y]), target, atol=1e-6)

    def test_subtraction_matches_psf_and_finds_a_transient(self):
        rng = np.random.default_rng(5)
        reference, positions, fluxes = star_field(fwhm=2.6, seed=3)
        science, _, _ = star_field(fwhm=3.6, seed=3, positions=positions, fluxes=fluxes)
        science *= 0.8                                  # thinner cloud tonight
        transient = (211.3, 144.6, 3000.0)
        rows, columns, values = dia.gaussian_stamp(science.shape, *transient[:2], transient[2] * 0.8, 3.6)
        science[rows, columns] += values
        sigma_ref, sigma_sci = 1.0, 6.0
        reference = reference + rng.normal(0, sigma_ref, reference.shape).astype(np.float32)
        science = science + rng.normal(0, sigma_sci, science.shape).astype(np.float32)
        ref_var = np.full(reference.shape, sigma_ref ** 2, np.float32)
        sci_var = np.full(science.shape, sigma_sci ** 2, np.float32)
        bright = positions[np.argsort(fluxes)[::-1][:120]]
        result = dia.subtract(science, sci_var, reference, ref_var, bright, 3.6, 2.6)
        self.assertIsNotNone(result)
        self.assertEqual(result.direction, "reference")
        self.assertAlmostEqual(result.scale, 0.8, delta=0.02)
        # Away from the transient the difference is noise.
        quiet = result.difference[40:-40, 40:-40].copy()
        quiet[100:130, 160:200] = np.nan
        normalized = quiet / np.sqrt(result.variance[40:-40, 40:-40])
        self.assertLess(abs(np.nanstd(normalized) - 1.0), 0.25)
        score, correction = dia.score_image(result.difference, result.variance, result.psf_fwhm)
        peaks = dia.find_peaks(score, 5.0, fwhm=result.psf_fwhm)
        self.assertGreaterEqual(len(peaks), 1)
        best = peaks[0]
        self.assertLess(math.hypot(best[0] - transient[0], best[1] - transient[1]), 0.6)
        flux = dia.psf_flux(result.difference, result.variance, best[0], best[1], result.psf_fwhm)
        # Difference flux is in the (scaled) science units: 0.8 x 3000.
        self.assertLess(abs(flux.flux - 2400.0), 4 * flux.error + 0.05 * 2400)
        shape = dia.local_shape(result.difference, best[0], best[1], result.psf_fwhm)
        self.assertLess(shape["negative_fraction"], 0.3)

    def test_background_follows_a_gradient(self):
        yy, xx = np.mgrid[0:256, 0:384]
        sky = (100 + 0.2 * xx + 0.1 * yy).astype(np.float32)
        image, _, _ = star_field(shape=(256, 384), fwhm=3.0)
        level, noise = dia.background(sky + image, tile=32)
        inner = np.s_[32:-32, 32:-32]
        self.assertLess(np.abs(level[inner] - sky[inner]).max(), 3.0)


if __name__ == "__main__":
    unittest.main()
