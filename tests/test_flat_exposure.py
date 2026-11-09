import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from neon_photometry.calibration import create_master_flat, validate_calibration_metadata, FLAT_CALIBRATION_VERSION
from neon_photometry.models import CalibrationConfig, PipelineConfig, StarPosition
from neon_photometry.preprocessing import _build_master_flats, _check_calibration_inputs
from neon_photometry.pipeline import run_pipeline


class FlatExposureTest(unittest.TestCase):
    def write(self, root, name, data, exposure=4, offset=50, exposure_key='EXPTIME'):
        path = root / (name + '.fits')
        fits.writeto(path, np.asarray(data, dtype=np.float32), fits.Header({exposure_key: exposure, 'GAIN':100, 'OFFSET':offset, 'FILTER':'L', 'XBINNING':1, 'YBINNING':1}))
        return path

    def test_flats_may_differ_but_light_darks_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=np.full((32,32),100)
            dark=self.write(root,'dark',data)
            flat=self.write(root,'flat',data*100,exposure=2.44992188,offset=30)
            light=self.write(root,'light',data*5)
            validate_calibration_metadata([dark],[flat],[light],lambda _:None)
            bad=self.write(root,'bad_light',data*5,exposure=8,exposure_key='EXPOSURE')
            with self.assertRaisesRegex(ValueError,'Incompatible light calibration'):
                validate_calibration_metadata([dark],[flat],[bad],lambda _:None)

    def test_unmatched_dark_is_neither_subtracted_nor_scaled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);yy,xx=np.indices((32,32));dark_data=100+xx*5
            dark=self.write(root,'dark',dark_data)
            flat_data=1000+20*xx
            cases=[(2.45,50),(4,30)]
            for i,(exposure,offset) in enumerate(cases):
                flat=self.write(root,f'flat{i}',flat_data,exposure,offset)
                logs=[];meta={}
                actual=create_master_flat([flat],dark_data,logs.append,dark_paths=[dark],provenance=meta)
                np.testing.assert_allclose(actual,flat_data/np.median(flat_data),rtol=1e-6)
                self.assertEqual(meta['FLATDCOR'],'NONE')
                self.assertTrue(any('without dark/bias subtraction' in line for line in logs))

    def test_matching_dark_is_subtracted_before_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);yy,xx=np.indices((32,32));dark_data=100+xx*5;response=1+xx/100
            dark=self.write(root,'dark',dark_data)
            flat=self.write(root,'flat',dark_data+1000*response,exposure_key='EXPOSURE')
            meta={};actual=create_master_flat([flat],dark_data,lambda _:None,dark_paths=[dark],provenance=meta)
            np.testing.assert_allclose(actual,response/np.median(response),rtol=1e-6)
            self.assertEqual(meta['FLATDCOR'],'MATCHED')

    def test_flats_are_normalized_individually_and_missing_exposure_is_not_a_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);yy,xx=np.indices((32,32));response=1+xx/100
            dark=root/'dark.fits';fits.writeto(dark,np.full((32,32),50,dtype=np.float32))
            flats=[self.write(root,f'flat{i}',scale*response,exposure=i+1) for i,scale in enumerate([1000,3000,5000])]
            meta={};actual=create_master_flat(flats,np.full((32,32),50),lambda _:None,dark_paths=[dark],provenance=meta)
            np.testing.assert_allclose(actual,response/np.median(response),rtol=1e-6)
            self.assertEqual(meta['FLATDCOR'],'NONE')

    def test_preprocessing_and_direct_pipeline_use_independent_flat_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);yy,xx=np.indices((64,64));dark_data=np.full((64,64),40.);flat_data=1000+xx*10
            scene=500+1500*np.exp(-((xx-32)**2+(yy-32)**2)/8)
            dark=self.write(root,'dark',dark_data)
            flat=self.write(root,'flat',flat_data,exposure=2.45,offset=30)
            light=self.write(root,'light',dark_data+scene)
            for mode in ['variable_star','dso']:
                out=root/mode;out.mkdir()
                config=CalibrationConfig([dark],[flat],[light],out,solve_wcs=False,workflow_mode=mode)
                arrays,paths=_build_master_flats(config,dark_data,out,lambda _:None)
                np.testing.assert_allclose(next(iter(arrays.values())),flat_data/np.median(flat_data),rtol=1e-6)
                self.assertEqual(fits.getheader(next(iter(paths.values())))['FLATDCOR'],'NONE')
            config=PipelineConfig([dark],[flat],[light],root/'direct',StarPosition('TARGET',32,32),solve_wcs=False,align_frames=False,generate_diagnostics=False)
            run_pipeline(config,log=lambda _:None)
            np.testing.assert_allclose(fits.getdata(config.output_dir/'master_flat.fits'),flat_data/np.median(flat_data),rtol=1e-6)
            self.assertEqual(fits.getheader(config.output_dir/'master_flat.fits')['FLATDCOR'],'NONE')

    def test_legacy_master_requires_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);masters=root/'masters';masters.mkdir()
            fits.writeto(masters/'master_flat.fits',np.ones((16,16)))
            config=CalibrationConfig([], [root/'flat.fits'], [root/'light.fits'], root)
            with self.assertRaisesRegex(ValueError,'new output directory'):
                _check_calibration_inputs(config,masters)
            with fits.open(masters/'master_flat.fits',mode='update') as hd:hd[0].header['FLATVER']=FLAT_CALIBRATION_VERSION
            _check_calibration_inputs(config,masters)
