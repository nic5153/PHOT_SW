import unittest
import warnings
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from neon_photometry.alignment import FrameAlignment, apply_alignment
from neon_photometry.variability_noise import normalize_rms
from neon_photometry.native import NativeCore


class NoiseMapTests(unittest.TestCase):
    def test_rotated_noise_and_injected_source_signal(self):
        rng = np.random.default_rng(931)
        shape = (320, 416)
        yy, xx = np.indices(shape)
        source = np.exp(-((xx-201)**2+(yy-159)**2)/(2*2**2))
        images, headers = [], []
        for i in range(120):
            # Repeated small rotations expose bilinear phase variance. A variable
            # source is added in reference coordinates to test signal retention.
            alignment = FrameAlignment(.2+(i%3)*.02,.4, bool(i%2), rotation_deg=.8)
            images.append(apply_alignment(rng.normal(0,20,shape).astype('f4'), alignment)
                          + 500 + (150+70*np.sin(i*.3))*source)
            headers.append(alignment.write_header(fits.Header()))
        cube = np.asarray(images)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            reference = np.nanmean(cube,axis=0)
            rms = np.nanstd(cube,axis=0)
        original = rms.copy()
        ratio, model, info = normalize_rms(reference, rms, headers, np.isfinite(cube).sum(axis=0))
        region = np.s_[35:-35,35:-35]
        raw = gaussian_filter(np.nan_to_num(rms,nan=20),3)[region]
        normalized = gaussian_filter(np.nan_to_num(ratio,nan=1),3)[region]
        mask = source[region] < .001
        self.assertLess(np.std(normalized[mask])/np.mean(normalized[mask]),
                        .5*np.std(raw[mask])/np.mean(raw[mask]))
        self.assertGreater(ratio[159,201], 2.5)
        self.assertTrue(np.isnan(ratio[0,0]))
        np.testing.assert_array_equal(rms, original)
        self.assertIn('not sigma', info['interpretation'])
        self.assertAlmostEqual(float(np.nanmedian(ratio)),1,delta=.06)

    def test_invalid_coverage_and_small_samples(self):
        data = np.ones((100,100),dtype='f4')
        with self.assertRaisesRegex(ValueError,'three'):
            normalize_rms(data,data,[fits.Header()])
        with self.assertRaisesRegex(ValueError,'valid'):
            normalize_rms(data,np.full_like(data,np.nan),[fits.Header()]*10)

    def test_missing_pixels_are_missing_measurements_not_zero_flux(self):
        core = NativeCore()
        core._lib = None
        data = np.full((60,60),np.nan,dtype='f4')
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            self.assertTrue(np.isnan(core.source_fwhm(data,30,30)))
            self.assertTrue(np.isnan(core.source_fwhm(data,-80,30)))
            self.assertTrue(np.isnan(core.aperture_photometry(data,30,30,5,8,12)[0]))
            data[:] = 500
            data[30,30] = np.nan
            self.assertTrue(np.isnan(core.aperture_photometry(data,30,30,5,8,12)[0]))
            self.assertTrue(np.isnan(core.aperture_photometry(data,2,30,5,8,12)[0]))


if __name__ == '__main__':
    unittest.main()
