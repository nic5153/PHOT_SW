import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from neon_photometry.analysis import _continuous_plot_runs
from neon_photometry.preprocessing import _load_scout_status, _write_json_atomic
from neon_photometry.server import _saved_photometry


class PlottingAndStatusTests(unittest.TestCase):
    def test_smoother_line_does_not_cross_gaps_or_missing_measurements(self):
        x = np.array([104., 1., 2., 3., 4., 5., 100., 101., 102., 103.])
        y = np.ones_like(x)
        y[3] = np.nan
        runs = _continuous_plot_runs(x, y)
        self.assertEqual([x[run].tolist() for run in runs], [[1., 2.], [4., 5.], [100., 101., 102., 103., 104.]])

    def test_temporary_windows_lock_preserves_complete_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            path.write_text('{"status":"old"}')
            original_replace = Path.replace
            calls = []
            def transient_lock(source, destination):
                calls.append(source)
                if len(calls) == 1:
                    self.assertEqual(json.loads(path.read_text()), {'status': 'old'})
                    raise PermissionError('Temporary Windows sharing lock')
                return original_replace(source, destination)
            with patch.object(Path, 'replace', transient_lock), patch('neon_photometry.preprocessing.time.sleep'):
                _write_json_atomic(path, {'status': 'complete'})
            self.assertEqual(json.loads(path.read_text()), {'status': 'complete'})
            self.assertEqual(len(calls), 2)

    def test_abandoned_scout_can_be_restarted_after_server_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'rms_scout_status.json').write_text(json.dumps({'status': 'running', 'scout_id': 'old-process'}))
            self.assertEqual(_load_scout_status(path)['status'], 'interrupted')

    def test_completed_light_curve_reopens_without_a_running_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()   # Windows CI's temp path is an 8.3 short name
            rows = [{'filter_name': 'L', 'relative_aperture_flux': 1.2}]
            (root/'photometry.json').write_text(json.dumps(rows))
            self.assertIsNone(_saved_photometry(root))
            (root/'photometry.csv').write_text('filter_name,relative_aperture_flux\nL,1.2\n')
            result = _saved_photometry(root)['target_results'][0]
            self.assertEqual(result['measurements'], rows)
            self.assertEqual(result['filter_names'], ['L'])
            self.assertEqual(Path(result['csv']), root/'photometry.csv')

    def test_reopened_folder_labels_each_run_and_lists_the_newest_first(self):
        # A single-target run at the top level, then a target + check-star run under targets/.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()   # Windows CI's temp path is an 8.3 short name
            rows = [{'filter_name': 'R', 'relative_aperture_flux': 1.0}]
            folders = [root, root/'targets'/'01_J211136_682407', root/'targets'/'02_J211028_682100']
            for age, folder in zip((3600, 60, 0), folders):
                folder.mkdir(parents=True, exist_ok=True)
                (folder/'photometry.json').write_text(json.dumps(rows))
                (folder/'photometry.csv').write_text('filter_name,relative_aperture_flux\nR,1.0\n')
                stamp = 1_800_000_000 - age
                os.utime(folder/'photometry.json', (stamp, stamp))
            (root/'finder_chart.json').write_text(json.dumps({'label': 'J211136+682407'}))
            labels = [item['target']['label'] for item in _saved_photometry(root)['target_results']]
            self.assertEqual([label.split(' · ')[0] for label in labels],
                             ['01_J211136_682407', '02_J211028_682100', 'J211136+682407'])
            self.assertIn('2-target run', labels[0])
            self.assertIn('single-target run', labels[2])


if __name__ == '__main__':
    unittest.main()
