import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from neon_photometry import server, preprocessing
from neon_photometry.alignment import FrameAlignment


class WorkflowJobsTests(unittest.TestCase):
    def setUp(self):
        self.app = server.Application()
        self.app_patch = patch.object(server, 'APP', self.app)
        self.app_patch.start()
        self.http = ThreadingHTTPServer(('127.0.0.1',0), server.RequestHandler)
        self.thread = threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.http.server_port}'

    def tearDown(self):
        self.http.shutdown(); self.http.server_close(); self.thread.join(3)
        self.app_patch.stop()

    def post(self, route, body):
        request = Request(self.base+route, data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            response = urlopen(request,timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def finish(self):
        deadline = time.monotonic()+10
        while self.app.snapshot()['status']=='running' and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertNotEqual(self.app.snapshot()['status'],'running')

    def test_busy_response_explains_the_conflict_and_preserves_job(self):
        release = threading.Event()
        try:
            self.app.start(None,runner=lambda *_: release.wait(5),label='Reference preparation')
            status, payload = self.post('/api/photometry',{})
            self.assertEqual(status,409)
            self.assertEqual(payload['code'],'job_busy')
            self.assertIn('Reference preparation',payload['error'])
            self.assertIn('retained',payload['error'])
        finally:
            release.set(); self.finish()

    def test_optional_scout_does_not_block_light_curve(self):
        started, release, ended = threading.Event(), threading.Event(), threading.Event()
        def slow_scout(*args,**kwargs):
            started.set(); release.wait(10)
            return [],dict(stack_sources=0,likely_variables=0,review_sources=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); aligned = root/'aligned'; aligned.mkdir()
            yy,xx=np.indices((128,160))
            rng=np.random.default_rng(4)
            frames=[]
            for index in range(8):
                path=aligned/f'light_{index}.fits'
                h=FrameAlignment().write_header(fits.Header())
                h['EXPTIME']=4.;h['FILTER']='L'
                fits.writeto(path, (500+rng.normal(0,3,xx.shape)+200*np.exp(-((xx-60)**2+(yy-60)**2)/8)).astype('f4'),h)
                frames.append(dict(aligned=str(path),included=index!=7,quality_flags=[]))
            preprocessing._write_calibration_manifest(root,dict(frames=frames,solve_wcs=False,
                master_dark=str(root/'dark.fits'),master_flat=str(root/'flat.fits'),workflow_mode='variable_star'))
            captured={}
            def photometry(config,*_):
                captured['lights']=config.lights
                return {'measurements':[{'relative_aperture_flux':1.,'target_psf_flux':float('nan')}]}
            try:
                with patch.object(preprocessing,'_vet_disk_backed_sources',side_effect=slow_scout), patch.object(server,'run_aligned_photometry',side_effect=photometry):
                    self.assertEqual(self.post('/api/review/finalize',dict(output_dir=tmp,stack_method='median'))[0],202)
                    self.assertTrue(started.wait(10))
                    self.finish()
                    self.assertEqual(self.app.snapshot()['status'],'complete',self.app.snapshot()['error'])
                    self.assertFalse(release.is_set())
                    status,_=self.post('/api/photometry',dict(output_dir=tmp,lights=['stale.fits'],targets=[dict(label='T',x=60,y=60)],comparisons=[dict(label='C',x=90,y=60)]))
                    self.assertEqual(status,202)
                    self.finish()
                    self.assertEqual(len(captured['lights']),7)
                    with urlopen(self.base+'/api/job') as response:
                        raw=response.read().decode()
                    self.assertNotIn('NaN',raw)
                    self.assertIsNone(json.loads(raw)['result']['measurements'][0]['target_psf_flux'])
            finally:
                preprocessing._cancel_background_scout(root)
                release.set()
                deadline=time.monotonic()+5
                while root.resolve() in preprocessing._ACTIVE_SCOUTS and time.monotonic()<deadline: time.sleep(.01)
                # Allow the just-released scout to observe cancellation before temp cleanup.
                time.sleep(.05)

    def test_old_background_logs_do_not_pollute_new_job(self):
        saved={}
        def previous(config,log,progress):
            saved['log']=log
            return {}
        self.app.start(None,runner=previous,label='Reference')
        self.finish()
        self.app.start(None,runner=lambda *_:{},label='Photometry')
        self.finish()
        saved['log']('Old scout progress')
        self.assertNotIn('Old scout progress',self.app.snapshot()['logs'])


if __name__=='__main__': unittest.main()
