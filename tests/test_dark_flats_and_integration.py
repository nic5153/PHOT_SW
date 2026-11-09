import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from astropy.io import fits
from neon_photometry.calibration import create_master_flat
from neon_photometry.fitsio import discover_fits, infer_frame_type
from neon_photometry.integration import integration_summary
from neon_photometry.models import CalibrationConfig, PipelineConfig
from neon_photometry.preprocessing import _check_calibration_inputs, _build_master_flats


class DarkFlatsAndIntegrationTests(unittest.TestCase):
    def write(self, root, name, data, exposure, **extra):
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        header = fits.Header(dict(EXPTIME=exposure, GAIN=100, OFFSET=50, XBINNING=1, YBINNING=1, **extra))
        fits.writeto(path, np.asarray(data,dtype='f4'), header)
        return path

    def test_dedicated_groups_correct_flats_without_light_darks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); yy,xx=np.indices((16,16)); response=1+xx*.02
            df1=self.write(root,'DarkFlats/df1.fits',50+xx*3,1)
            df2=self.write(root,'DarkFlats/df2.fits',80+yy*4,2)
            f1=self.write(root,'Flats/L/flat1.fits',1000*response+50+xx*3,1,FILTER='L')
            f2=self.write(root,'Flats/L/flat2.fits',2200*response+80+yy*4,2,FILTER='L')
            meta={}; result=create_master_flat([f1,f2],np.zeros((16,16)),lambda _:None,dark_flat_paths=[df1,df2],masters_dir=root/'masters',provenance=meta)
            np.testing.assert_allclose(result,response/np.median(response),rtol=1e-6)
            self.assertEqual(meta['FLATDSRC'],'DARKFLAT');self.assertEqual(meta['FLATDCOR'],'MATCHED')
            self.assertEqual(len(list((root/'masters').glob('master_dark_flat_*.fits'))),2)
            for mode in ['variable_star','dso']:
                config=CalibrationConfig([], [f1,f2], [root/'light.fits'],root/mode,workflow_mode=mode,dark_flats=[df1,df2])
                arrays,_=_build_master_flats(config,np.zeros((16,16)),root/mode,lambda _:None)
                np.testing.assert_allclose(next(iter(arrays.values())),result)

    def test_explicit_mismatched_dark_flats_are_not_scaled_or_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            flat=self.write(root,'flat.fits',np.full((8,8),1000),2)
            wrong=self.write(root,'darkflat.fits',np.full((8,8),40),4)
            with self.assertRaisesRegex(ValueError,'No matching dark flat'):
                create_master_flat([flat],np.zeros((8,8)),lambda _:None,dark_flat_paths=[wrong])
            with fits.open(wrong,mode='update') as hd:
                hd[0].header['EXPTIME']=2;hd[0].header['OFFSET']=100
            with self.assertRaisesRegex(ValueError,'No matching dark flat'):
                create_master_flat([flat],np.zeros((8,8)),lambda _:None,dark_flat_paths=[wrong])

    def test_classification_config_and_cache(self):
        for name in ['DarkFlats/1.fit','Dark Flats/1.fit','FlatDarks/1.fit','flat_dark_1.fit']:
            self.assertEqual(infer_frame_type(Path(name),fits.Header({'IMAGETYP':'Dark Frame'})),'dark_flat')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'masters').mkdir()
            config=CalibrationConfig.from_dict(dict(lights=['light.fits'],output_dir=tmp))
            _check_calibration_inputs(config,root/'masters')
            config.dark_flats=[root/'df.fits']
            with self.assertRaisesRegex(ValueError,'new output directory'):
                _check_calibration_inputs(config,root/'masters')
            parsed=PipelineConfig.from_dict(dict(lights=['light.fits'],output_dir=tmp,target=dict(x=4,y=4),dark_flats=['df.fits']))
            self.assertEqual(parsed.dark_flats,[Path('df.fits')])
            (root/'calibration_inputs.json').unlink()
            self.write(root,'masters/master_flat.fits',np.ones((8,8)),2,FLATVER=2)
            with self.assertRaisesRegex(ValueError,'old checkpoint'):
                _check_calibration_inputs(config,root/'masters')

    def test_integration_mixed_exposures_filters_rejections_and_missing(self):
        frames=[dict(frame_type='light',filter_name='L',exposure=4),dict(frame_type='light',filter_name='L',exposure=6,included=False),dict(frame_type='light',filter_name='R',exposure=120),dict(frame_type='light',filter_name='R',exposure=None),dict(frame_type='dark_flat',exposure=1000)]
        summary=integration_summary(frames,reviewed=True)
        self.assertEqual(summary['total']['seconds'],130)
        self.assertEqual(summary['total']['accepted_seconds'],124)
        self.assertEqual(summary['total']['missing_exposures'],1)
        self.assertEqual([g['seconds'] for g in summary['filters']],[10,120])

    def test_scan_reads_light_headers_and_excludes_generated_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.write(root,'Lights/a.fits',np.ones((8,8)),4,FILTER='L',IMAGETYP='Light')
            self.write(root,'output/aligned/a.fits',np.ones((8,8)),4,FILTER='L',IMAGETYP='Light')
            (root/'output'/'calibration_manifest.json').write_text('{}')
            records=discover_fits(root,exclude_generated=True)
            self.assertEqual(len(records),1)
            self.assertEqual(records[0].exposure,4)
            self.assertEqual(records[0].filter_name,'L')


if __name__=='__main__': unittest.main()
