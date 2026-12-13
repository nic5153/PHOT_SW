import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from astropy.io import fits
from neon_photometry.calibration import create_master_dark, create_master_flat, calibrate_light
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import run_calibration_pipeline, _check_calibration_inputs, _frame_quality_flags_against_baseline, _scan_recovery_quality_metrics
from neon_photometry.stretch import preview_payload, render_artistic
from astropy.wcs import WCS
from neon_photometry.catalogs import star_position
from neon_photometry.fitsio import observation_jd
from neon_photometry.analysis import compute_periodogram
from neon_photometry.aavso import export_aavso
from neon_photometry.alignment import ALIGNMENT_VERSION
import json
from PIL import Image

def wcs_header():
    w=WCS(naxis=2); w.wcs.crpix=[6,5]; w.wcs.crval=[330,12]; w.wcs.cdelt=[-0.001,0.001]; w.wcs.ctype=["RA---TAN","DEC--TAN"]; return w.to_header()
from neon_photometry.variability import measure_frame_quality

class ImprovementsTest(unittest.TestCase):
    def test_optional_corrections_all_combinations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            light = np.arange(1024, dtype=np.float32).reshape(32,32) + 200
            dark = np.full_like(light, 10)
            flat = np.full_like(light, 1000)
            for name, data in [('light',light),('dark',dark),('flat',flat)]:
                fits.writeto(root / (name+'.fits'), data)
            for use_dark in [False, True]:
                for use_flat in [False, True]:
                    config = CalibrationConfig([root/'dark.fits'] if use_dark else [], [root/'flat.fits'] if use_flat else [], [root/'light.fits'], root/f'o{use_dark}{use_flat}', solve_wcs=False, align_frames=False)
                    with patch('neon_photometry.preprocessing._finalize_calibration_products', return_value={}):
                        run_calibration_pipeline(config, lambda _:None)
                    actual = fits.getdata(config.output_dir/'calibrated/light.fits', memmap=False)
                    np.testing.assert_allclose(actual, light-(10 if use_dark else 0))

    def test_changed_calibration_cannot_reuse_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'masters').mkdir()
            config = CalibrationConfig([], [], [root/'light.fits'], root)
            _check_calibration_inputs(config, root/'masters')
            config.darks = [root/'dark.fits']
            with self.assertRaisesRegex(ValueError, 'new output directory'):
                _check_calibration_inputs(config, root/'masters')

    def test_overbright_dark_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'light.fits';fits.writeto(p,np.full((32,32),900,dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'Master dark is much brighter'):
                calibrate_light(p,np.full((32,32),8000),np.ones((32,32)))

    def test_stretch_preserves_negative_data_orientation_and_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'aligned_stack.fits';data=np.arange(120,dtype=np.float32).reshape(10,12)-100
            fits.writeto(p,data,wcs_header());before=p.read_bytes()
            preview=str(root/'aligned_stack_preview.png');result=preview_payload(preview)
            decoded=np.frombuffer(base64.b64decode(result['pixels']),dtype='<f4').reshape(10,12)
            np.testing.assert_array_equal(decoded,np.flipud(data))
            self.assertEqual(p.read_bytes(),before)
            self.assertTrue(preview_payload(preview,result['version'])['unchanged'])
            self.assertLess(result['black'],0)
            fits.writeto(p,np.ones((10,12),dtype=np.float32),wcs_header(),overwrite=True)
            result=preview_payload(preview,result['version']);self.assertNotIn('unchanged',result)
            self.assertGreater(result['white'],result['black'])
            fits.writeto(p,np.full((10,12),np.nan,dtype=np.float32),wcs_header(),overwrite=True)
            with self.assertRaisesRegex(ValueError,'finite'):
                preview_payload(preview)

    def test_cloud_attenuation_is_flagged_without_background_change(self):
        rng=np.random.default_rng(23);yy,xx=np.indices((180,180));stars=np.zeros((180,180))
        for y in range(25,160,25):
            for x in range(25,160,25):
                stars += 700*np.exp(-((xx-x)**2+(yy-y)**2)/5)
        clear=measure_frame_quality(500+stars+rng.normal(0,2,stars.shape))
        cloudy=measure_frame_quality(500+0.35*stars+rng.normal(0,2,stars.shape))
        self.assertNotIn('cloud_suspected',_frame_quality_flags_against_baseline(clear,[clear]*12))
        self.assertIn('cloud_suspected',_frame_quality_flags_against_baseline(cloudy,[clear]*12))

    def test_legacy_metrics_are_remeasured(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory).resolve()/'a.fits';fits.writeto(p,np.ones((32,32),dtype=np.float32))   # Windows CI's temp path is an 8.3 short name
            results=_scan_recovery_quality_metrics([p],{str(p.resolve()):{'quality_metrics':{'detected_sources':250}}},lambda _:None,lambda _:None)
            self.assertEqual(results[str(p.resolve())]['quality_version'],2)


    def test_wcs_gate_and_catalog_position(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'aligned_stack.fits'; preview=str(p.with_name('aligned_stack_preview.png'))
            fits.writeto(p,np.ones((10,12)))
            with self.assertRaisesRegex(ValueError,'WCS required'):preview_payload(preview)
            fits.writeto(p,np.ones((10,12)),wcs_header(),overwrite=True)
            position=star_position({'path':preview,'x':5,'y':4})
            self.assertAlmostEqual(position['ra'],330);self.assertAlmostEqual(position['dec'],12)
            self.assertIn('AladinLite',position['aladin'])
            with self.assertRaises(ValueError):star_position({'path':preview,'x':12,'y':4})

    def test_rgb_and_mono_artistic_export_preserve_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); data=np.linspace(0,1,120,dtype=np.float32).reshape(10,12)
            for name,a in [('rgb_linear',np.stack([data,data*.5,data*.2])),('l_stack',data)]:
                p=root/(name+'.fits');fits.writeto(p,a,wcs_header());original=p.read_bytes()
                preview=str(root/('lrgb_preview.png' if name=='rgb_linear' else 'l_stack_preview.png'))
                payload=preview_payload(preview);self.assertEqual(payload['channels'],3 if a.ndim==3 else 1)
                result=render_artistic({'path':preview,'black':0,'white':1,'gamma':1,'gains':[1,1,1]})
                with Image.open(result['png']) as image:self.assertEqual(image.size,(12,10));self.assertEqual(image.mode,'RGB' if a.ndim==3 else 'L')
                self.assertEqual(original,p.read_bytes())

    def test_short_period_and_midpoint_time(self):
        x=2460000+np.linspace(0,.16,240);y=1+.05*np.sin(2*np.pi*(x-x[0])/.027)
        _,_,summary=compute_periodogram(x,y,'lomb_scargle')
        self.assertAlmostEqual(summary['peak_period'],.027,delta=.0005)
        h=fits.Header({'JD':2460000.,'EXPTIME':60})
        self.assertAlmostEqual(observation_jd(h),2460000+30/86400)
        h['JD-AVG']=2460000.5;self.assertEqual(observation_jd(h),2460000.5)
        self.assertIsNone(observation_jd(fits.Header({'BJD':2460000.})))

    def test_aavso_recovery_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);yy,xx=np.indices((120,120));frames=[]
            stars=[(30,30,12),(80,30,11),(30,80,12)]
            for i in range(6):
                image=np.full((120,120),500.)
                for x,y,mag in stars:image+=1000*10**(-.4*(mag-12))*np.exp(-((xx-x)**2+(yy-y)**2)/3)
                # AAVSO export reads the registration from the aligned header.
                p=root/f'f{i}.fits';fits.writeto(p,image,fits.Header({'JD':2460000+i/1000,'EXPTIME':30,'FILTER':'V','ALNVER':ALIGNMENT_VERSION,'ALNSDX':0.,'ALNSDY':0.}))
                frames.append(dict(source=str(p),calibrated=str(p),aligned=str(p),shift_x=0,shift_y=0,included=True,filter_name='V',alignment_version=ALIGNMENT_VERSION,meridian_flipped=False,rotation_deg=0,alignment_reliable=True))
            (root/'calibration_manifest.json').write_text(json.dumps(dict(workflow_mode='variable_star',flats=['verified-flat.fits'],frames=frames)))
            config=dict(observer_code='TEST',target_name='TEST STAR',chart='TEST-SEQUENCE',report_filter='V',bandpass_confirmed=True,gain=1.2,linearity_limit=50000,aperture_radius=5,annulus_inner=8,annulus_outer=12,output_dir=str(root),target=dict(x=30,y=30),comparisons=[dict(label='C',x=80,y=30,mag=11,mag_error=.01)],check_star=dict(label='K',x=30,y=80,mag=12,mag_error=.01))
            result=export_aavso(config,lambda _:None)
            self.assertEqual(result['status'],'review_required')
            lines=Path(result['aavso_report']).read_text().splitlines();rows=[l.split(',') for l in lines if not l.startswith('#')]
            self.assertIn('#SOFTWARE=Custom Python photometry pipeline',lines)   # a generic credit, not the workstation's name
            self.assertEqual(len(rows),6);self.assertEqual(len(rows[0]),15);self.assertAlmostEqual(float(rows[0][2]),12,places=3)
            self.assertGreater(float(rows[0][3]),0);self.assertEqual(rows[0][5:8],['NO','STD','C'])
            self.assertAlmostEqual(float(rows[0][1]),2460000+15/86400,places=7)
            config['check_star']['mag']=13
            blocked=export_aavso(config,lambda _:None);self.assertEqual(blocked['status'],'blocked');self.assertIsNone(blocked['aavso_report'])
            config['bandpass_confirmed']=False
            with self.assertRaisesRegex(ValueError,'Confirm'):export_aavso(config,lambda _:None)
