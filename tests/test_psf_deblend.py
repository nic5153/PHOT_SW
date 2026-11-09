import unittest

import numpy as np

from neon_photometry.models import StarPosition
from neon_photometry.photometry import NoiseModel, measure_star, psf_photometry
from neon_photometry.pipeline import _RunNotes, _blend_map, _deblended_psf, _snap_to_local_source
from neon_photometry.psf import PsfShape, find_blend, fit_group, moffat_2d


SHAPE = PsfShape(alpha_x=4.2, alpha_y=3.9, theta=0.3)  # FWHM ~5.3 px, as on the MGAB-V233 stack
SKY = 800.0


def _image(stars, seed=1, size=(260, 260), lobe=0.0):
    """Moffat stars; ``lobe`` adds a fraction-of-peak bump 3.5 px off-centre
    to every star, like the asymmetric PSF on the MGAB-V233 stack."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(size)
    image = np.full(size, SKY)
    lobe_flux = lobe * np.pi * 1.6 ** 2 / (SHAPE.beta - 1.0)
    for x, y, flux in stars:
        amplitude = flux / (SHAPE.flux_per_amplitude + lobe_flux)
        image += moffat_2d((xx, yy), amplitude, x, y, SHAPE.alpha_x, SHAPE.alpha_y, SHAPE.theta, 0.0, SHAPE.beta)
        if lobe:
            image += moffat_2d((xx, yy), lobe * amplitude, x - 1.2, y + 3.3, 1.6, 1.6, 0.0, 0.0, SHAPE.beta)
    return rng.poisson(image).astype(np.float64)


# A target with a 76%-flux companion 5.7 px away, and isolated stars.
TARGET = (130.3, 120.6, 60000.0)
COMPANION = (134.6, 124.4, 45600.0)
ISOLATED = [(50.2, 50.7, 80000.0), (200.4, 60.1, 70000.0), (60.8, 200.3, 90000.0), (205.5, 205.2, 60000.0)]


class DeblendTests(unittest.TestCase):
    def test_group_fit_recovers_both_fluxes(self):
        image = _image([TARGET, COMPANION, *ISOLATED])
        fit = fit_group(image, [TARGET[:2], COMPANION[:2]], SHAPE, radius=10.6,
                        variance=lambda box: np.clip(box, 1, None))
        self.assertAlmostEqual(fit.fluxes[0] / TARGET[2], 1.0, delta=0.02)
        self.assertAlmostEqual(fit.fluxes[1] / COMPANION[2], 1.0, delta=0.02)
        self.assertLess(fit.reduced_chi2, 1.3)
        # The former single free-shape Moffat fit swallows the companion (~+85%).
        single, _ = psf_photometry(image, StarPosition("V233", *TARGET[:2]))
        self.assertGreater(single / TARGET[2], 1.5)

    def test_find_blend_finds_merged_companion_without_hints(self):
        image = _image([TARGET, COMPANION, *ISOLATED]) - SKY
        noise = float(np.sqrt(SKY))
        (x, y), found, ratios = find_blend(image, 129.6, 121.4, SHAPE, noise=noise)
        self.assertEqual(len(found), 1)
        self.assertLess(np.hypot(found[0][0] - COMPANION[0], found[0][1] - COMPANION[1]), 0.5)
        self.assertAlmostEqual(ratios[0], 0.76, delta=0.04)
        self.assertLess(np.hypot(x - TARGET[0], y - TARGET[1]), 0.3)
        # An isolated star gets no spurious neighbours from PSF-shape residuals.
        _, found, _ = find_blend(image, *ISOLATED[0][:2], SHAPE, noise=noise)
        self.assertEqual(found, [])

    def test_pipeline_deblended_ratio_matches_truth(self):
        stack = _image([TARGET, COMPANION, *ISOLATED], seed=2)
        log: list[str] = []
        targets = [StarPosition("V233", 130.0, 121.0)]
        comparisons = [StarPosition(f"C{i}", x, y) for i, (x, y, _) in enumerate(ISOLATED[:3], 1)]
        targets, comparisons, blends = _blend_map(stack, targets, comparisons, log.append)
        self.assertEqual(list(blends.neighbours), ["V233"])
        self.assertEqual(blends.shape_stars, {"C1", "C2", "C3"})
        self.assertAlmostEqual(blends.summary["V233"][0]["flux_ratio"], 0.76, delta=0.04)
        self.assertTrue(any("V233 has 1 neighbour" in line for line in log))
        frame = _image([TARGET, COMPANION, *ISOLATED], seed=3)
        stars = [*comparisons, *targets]
        measured = [measure_star(frame, star, 8, 14, 20) for star in stars]
        fluxes, errors, shape = _deblended_psf(frame, stars, measured, blends.neighbours, NoiseModel(1.0),
                                               _RunNotes(lambda _: None), "frame", blends.shape_stars)
        truth = TARGET[2] / sum(flux for *_, flux in ISOLATED[:3])
        ratio = fluxes[-1] / sum(fluxes[:-1])
        self.assertAlmostEqual(ratio / truth, 1.0, delta=0.02)
        self.assertTrue(all(np.isfinite(errors)))
        self.assertAlmostEqual(shape.fwhm, SHAPE.fwhm, delta=0.3)
        # The aperture (radius 8) still includes much of the companion.
        aperture_ratio = measured[-1].aperture_flux / sum(item.aperture_flux for item in measured[:-1])
        self.assertGreater(aperture_ratio / truth, 1.15)

    def test_asymmetric_psf_gives_no_phantom_companions(self):
        field = [(40.0 + 45.0 * (i % 4) + 0.3 * i, 40.0 + 60.0 * (i // 4) + 0.2 * i, 50000.0 + 4000.0 * i)
                 for i in range(12)]
        field = [star for star in field if np.hypot(star[0] - TARGET[0], star[1] - TARGET[1]) > 30]
        stack = _image([TARGET, COMPANION, *field], seed=4, size=(300, 300), lobe=0.25)
        log: list[str] = []
        comparisons = [StarPosition(f"C{i}", x, y) for i, (x, y, _) in enumerate(field[:4], 1)]
        targets, comparisons, blends = _blend_map(stack, [StarPosition("V233", 130.0, 121.0)], comparisons,
                                                  log.append)
        self.assertTrue(any("empirical correction" in line for line in log), log)
        self.assertEqual(list(blends.neighbours), ["V233"], log)  # no phantom beside each comparison
        self.assertEqual(len(blends.neighbours["V233"]), 1, log)
        frame = _image([TARGET, COMPANION, *field], seed=5, size=(300, 300), lobe=0.25)
        stars = [*comparisons, *targets]
        measured = [measure_star(frame, star, 8, 14, 20) for star in stars]
        fluxes, _, shape = _deblended_psf(frame, stars, measured, blends.neighbours, NoiseModel(1.0),
                                          _RunNotes(lambda _: None), "frame", blends.shape_stars, blends.psf_stars)
        self.assertIsNotNone(shape.residual)
        truth = TARGET[2] / sum(flux for *_, flux in field[:4])
        self.assertAlmostEqual(fluxes[-1] / sum(fluxes[:-1]) / truth, 1.0, delta=0.02)

    def test_snap_keeps_faint_star_beside_bright_one(self):
        faint, bright = (100.0, 100.0, 6000.0), (110.0, 104.0, 200000.0)
        image = _image([faint, bright])
        snapped = _snap_to_local_source(image, StarPosition("faint", 100.4, 99.7))
        self.assertLess(np.hypot(snapped.x - 100.0, snapped.y - 100.0), 1.5)  # not the bright star 10.8 px away
        # A rough click on empty sky still finds the nearby star.
        snapped = _snap_to_local_source(image, StarPosition("rough", 104.0, 108.0))
        self.assertLess(np.hypot(snapped.x - 110.0, snapped.y - 104.0), 1.5)


if __name__ == "__main__":
    unittest.main()
