import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from neon_photometry.survey import run_survey, build_reference, validate_survey_config, _resample


class SurveyScienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()   # Windows CI's temp path is an 8.3 short name
        self.rng = np.random.default_rng(129)
        self.yy, self.xx = np.indices((128, 128))
        self.base = np.full((128, 128), 300.)
        for y in (22, 48, 80, 105):
            for x in (22, 48, 80, 105):
                self.base += 1800*np.exp(-((self.xx-x)**2+(self.yy-y)**2)/(2*1.3**2))
        self.wcs = WCS(naxis=2)
        self.wcs.wcs.crpix = [64,64]
        self.wcs.wcs.cdelt = [-1/3600,1/3600]
        self.wcs.wcs.crval = [10.68,41.27]
        self.wcs.wcs.ctype = ['RA---TAN','DEC--TAN']

    def tearDown(self):
        self.temp.cleanup()

    def frame(self, name, jd, transient=None, cosmic=None, offset=0, sigma=None):
        data = self.base.copy()
        if sigma:
            from scipy.ndimage import gaussian_filter
            data = gaussian_filter(data,sigma)
        if transient:
            x,y = transient
            data += 650*np.exp(-((self.xx-x)**2+(self.yy-y)**2)/(2*1.3**2))
        if cosmic:
            data[cosmic[1],cosmic[0]] += 30000
        header = self.wcs.to_header()
        header['DATE-AVG'] = __import__('astropy.time',fromlist=['Time']).Time(jd,format='jd').utc.isot
        header['EXPTIME'] = 60
        header['FILTER'] = 'L'
        header['IMAGETYP'] = 'Light'
        header['INSTRUME'] = 'Synthetic'
        header['SATURATE'] = 65535
        if offset:
            data = np.roll(data,offset,axis=1)
            header['CRPIX1'] += offset
        data += self.rng.normal(0,3,data.shape)
        path=self.root/name
        fits.writeto(path,data.astype('f4'),header)
        return str(path)

    def config(self, lights, reference):
        return dict(input_dir=str(self.root),output_dir=str(self.root/'output'),lights=lights,
                    reference_paths=[reference],gain_e_per_adu=1.,min_snr=5,expected_frames=3)

    def test_new_source_confirmed_and_duplicate_repeat_idempotent(self):
        ref=self.frame('ref.fits',2461200.)
        lights=[self.frame(f'light{i}.fits',2461201.+i/1440,transient=(64,64),offset=i) for i in range(3)]
        result=run_survey(self.config(lights,ref))
        self.assertFalse(result['failed_paths'],result['messages'])
        self.assertEqual(len(result['visits']),1)
        nearby=[c for c in result['candidates'] if np.hypot(c['x']-64,c['y']-64)<3]
        self.assertEqual(len(nearby),1,result['messages'])
        candidate=nearby[0]
        self.assertEqual(len(candidate['confirmations']),3)
        self.assertGreater(candidate['discovery']['snr'],10)
        self.assertIsNone(candidate['discovery']['magnitude'])
        self.assertIsNone(candidate['astrometry']['total_sigma_arcsec'])
        self.assertGreater(candidate['artifact_checks']['detector_displacement_pixels'],1)
        second=run_survey(self.config(lights,ref))
        self.assertEqual(len(second['visits']),1)
        json.dumps(second,allow_nan=False)

    def test_cosmic_moving_source_and_stable_field_not_confirmed(self):
        ref=self.frame('ref.fits',2461200.)
        lights=[self.frame(f'light{i}.fits',2461201.+i/1440,transient=(60+i*5,64),cosmic=(60,60) if i==0 else None) for i in range(3)]
        result=run_survey(self.config(lights,ref))
        self.assertFalse(result['failed_paths'],result['messages'])
        self.assertFalse(result['candidates'])

    def test_seeing_change_does_not_promote_static_stars(self):
        ref=self.frame('ref.fits',2461200.)
        lights=[self.frame(f'light{i}.fits',2461201.+i/1440,sigma=.5+i*.1) for i in range(3)]
        result=run_survey(self.config(lights,ref))
        self.assertFalse(result['failed_paths'],result['messages'])
        self.assertFalse(result['candidates'])

    def test_duplicates_incomplete_and_future_reference_block(self):
        ref=self.frame('ref.fits',2461202.)
        light=self.frame('light.fits',2461201.,transient=(64,64))
        copy=self.root/'copy.fits';copy.write_bytes(Path(light).read_bytes())
        result=run_survey(self.config([light,str(copy)],ref))
        self.assertEqual(result['pending_paths'],[light])
        self.assertFalse(result['visits'])
        lights=[light]+[self.frame(f'light{i}.fits',2461201.+i/1440) for i in (1,2)]
        result=run_survey(self.config(lights,ref))
        self.assertEqual(len(result['failed_paths']),3)
        self.assertFalse(result['visits'])

    def test_reference_builder_and_flip_resampling(self):
        paths=[self.frame(f'prior{i}.fits',2461200.+i/1440) for i in range(3)]
        config=self.config([],paths[0])
        result=build_reference(config,paths)
        self.assertEqual(len(result['reference_paths']),1)
        self.assertTrue(fits.getheader(result['reference_paths'][0])['NEONREF'])
        self.assertTrue(Path(result['reference_paths'][0]).with_suffix('.json').exists())
        image=np.arange(128*128,dtype=float).reshape(128,128)
        native=self.wcs.to_header(); flipped=native.copy()
        flipped['CRPIX1']=129-native['CRPIX1'];flipped['CRPIX2']=129-native['CRPIX2']
        flipped['CDELT1']=-native['CDELT1'];flipped['CDELT2']=-native['CDELT2']
        result,var,bad=_resample(image[::-1,::-1],np.ones_like(image),np.zeros_like(image,dtype=bool),flipped,native,image.shape)
        np.testing.assert_allclose(result[3:-3,3:-3],image[3:-3,3:-3],atol=.002)
        self.assertGreater(float(np.nanmin(var)),.99)


if __name__=='__main__':unittest.main()
