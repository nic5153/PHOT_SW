import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from neon_photometry.analysis import write_aas_light_curve_plot, write_periodogram_product
from neon_photometry.plot_axes import time_axis_coordinates
from neon_photometry.plot_views import render_saved_plot
from neon_photometry.models import PhotometryMeasurement


class PlotAxesTests(unittest.TestCase):
    def test_origin_is_first_observation_even_if_its_flux_is_missing(self):
        jd=np.array([2460000.,2460000.01,2460000.02]); original=jd.copy()
        elapsed,label,origin=time_axis_coordinates(jd,'elapsed')
        np.testing.assert_allclose(elapsed,[0,.01,.02],atol=1e-9)
        np.testing.assert_array_equal(jd,original)
        np.testing.assert_array_equal(time_axis_coordinates(jd,'jd')[0],jd)
        self.assertIn('days',label);self.assertEqual(origin,2460000.)
        self.assertIn('timestamps unavailable',time_axis_coordinates([1,2],'jd',has_jd=False)[1])
        with self.assertRaises(ValueError): time_axis_coordinates(jd,'invalid')

    def test_plot_modes_preserve_analysis_and_saved_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'photometry.csv'
            rows=[PhotometryMeasurement(f'frame{i}.fit',i,'L',2460000+i*.001,0,0,100,100,1+.1*np.sin(i),100,100,1+.1*np.sin(i),3,500) for i in range(16)]
            with path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].to_dict());writer.writeheader();writer.writerows(r.to_dict() for r in rows)
            path.with_suffix('.json').write_text(json.dumps([r.to_dict() for r in rows]))
            before=path.read_bytes()
            results=[]
            for mode in ['elapsed','jd']:
                p=write_periodogram_product(path,'lomb_scargle',flux_method='aperture',time_axis=mode)
                a=write_aas_light_curve_plot(path,flux_method='aperture',time_axis=mode)
                s=render_saved_plot(path,time_axis=mode)
                results.append(p)
                self.assertEqual(a['time_axis'],mode)
                self.assertIn('days',a['time_label'])
                self.assertTrue(Path(a['pdf']).exists())
                with Image.open(s['plot']) as image:self.assertEqual(image.size,(1800,1420))
            np.testing.assert_array_equal(results[0]['power'],results[1]['power'])
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':unittest.main()
