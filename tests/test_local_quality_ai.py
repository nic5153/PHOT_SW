import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from neon_photometry.quality_ai import train_quality_model, predict_quality, train_reviewed_quality, quality_predictions, _model_directory
from neon_photometry.noise_diagnostics import comparison_noise_report


class LocalQualityTests(unittest.TestCase):
    def frames(self):
        rng=np.random.default_rng(847)
        frames=[]
        for i in range(160):
            poor=i%8>=4
            frames.append(dict(aligned=f'light_{i}.fits',filter_name='L',exposure=4,
                review_decision='exclude' if poor else 'keep',alignment_score=40+10*rng.random(),
                quality_metrics=dict(median_fwhm=3+.2*rng.normal(),background_std=15+poor*20+rng.random(),
                    background_median=500+poor*150+10*rng.normal(),detected_sources=150-poor*100+rng.normal(),
                    stellar_flux=10000-poor*7000+100*rng.normal())))
        return frames

    def test_model_trains_and_predicts_with_network_forbidden(self):
        frames=self.frames()
        original=[f['review_decision'] for f in frames]
        with patch('socket.socket',side_effect=AssertionError('Model must never use network')):
            model,summary=train_quality_model(frames)
            predicted=predict_quality(frames,model)
        self.assertEqual(summary['status'],'trained')
        self.assertGreater(summary['validation']['balanced_accuracy'],.9)
        self.assertGreater(summary['validation']['held_out_count'],100)
        values=list(predicted.values())
        self.assertEqual(values[0]['suggestion'],'likely_usable')
        self.assertEqual(values[4]['suggestion'],'review')
        self.assertEqual(original,[f['review_decision'] for f in frames])

    def test_automatic_rejections_are_not_training_labels(self):
        frames=self.frames()
        for frame in frames:
            frame['included']=False
            frame['quality_flags']=['cloud_suspected']
            frame.pop('review_decision')
        model,summary=train_quality_model(frames)
        self.assertIsNone(model)
        self.assertEqual(summary['kept_labels']+summary['rejected_labels'],0)

    def test_model_and_labels_stay_outside_observing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observing = root/'OneDrive'/'observing'
            observing.mkdir(parents=True)
            manifest = observing/'calibration_manifest.json'
            frames = self.frames()
            manifest.write_text(json.dumps({'frames': frames}))
            with patch.dict('os.environ', {'LOCALAPPDATA': str(root/'LocalAppData')}), patch('socket.socket', side_effect=AssertionError('No network')):
                result = train_reviewed_quality(observing, log=lambda _: None)
                model_dir = _model_directory(observing)
                self.assertTrue((model_dir/'quality_model.json').is_file())
                self.assertTrue((model_dir/'quality_training_labels.json').is_file())
                self.assertEqual(len(quality_predictions(observing, frames)), len(frames))
            self.assertFalse((observing/'quality_model.json').exists())
            self.assertFalse((observing/'quality_training_labels.json').exists())
            self.assertEqual(result['quality_ai']['status'], 'trained')

    def test_target_variability_does_not_set_noise_floor(self):
        rng=np.random.default_rng(128)
        n=192
        transparency=1+.2*np.sin(np.arange(n)*.03)
        flux=10000*transparency[:,None]*(1+rng.normal(0,.003,(n,4)))
        measurements=[SimpleNamespace(filter_name='L',meridian_segment=0,
            target_aperture_flux=10000.,jd=2460000+i*4/86400) for i in range(n)]
        first=comparison_noise_report(measurements,flux,['A','B','C','D'])
        for i,m in enumerate(measurements):m.target_aperture_flux*=1+.4*np.sin(i*.3)
        original=[m.target_aperture_flux for m in measurements]
        second=comparison_noise_report(measurements,flux,['A','B','C','D'])
        a,b=first['groups'][0],second['groups'][0]
        self.assertEqual(a['fractional_floor'],b['fractional_floor'])
        self.assertGreater(a['fractional_floor'],.002)
        self.assertLess(a['fractional_floor'],.006)
        self.assertTrue(a['time_bins'])
        self.assertEqual(original,[m.target_aperture_flux for m in measurements])
        self.assertFalse(second['target_modified'])

    def test_missing_comparisons_and_flip_segments(self):
        self.assertEqual(comparison_noise_report([],[],['A'])['status'],'unavailable')
        rng=np.random.default_rng(6)
        flux=10000*(1+rng.normal(0,.005,(96,3)))
        measurements=[SimpleNamespace(filter_name='L',meridian_segment=i//48,
            target_aperture_flux=10000.,jd=2460000+i*4/86400) for i in range(96)]
        report=comparison_noise_report(measurements,flux,['A','B','C'])
        self.assertEqual([g['meridian_segment'] for g in report['groups']],[0,1])
        self.assertTrue(all(g['exposures']==48 for g in report['groups']))


if __name__=='__main__':unittest.main()
