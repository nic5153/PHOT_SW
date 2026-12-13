"""HTTP endpoints that back the web console (logs, diagnostics, frame review)."""
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from astropy.io import fits

from neon_photometry import preprocessing, server
from neon_photometry.alignment import FrameAlignment


def _star_field(shape=(256, 320), shift=(0.0, 0.0), seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    image = 400 + rng.normal(0, 2, shape)
    stars = np.random.default_rng(11).uniform([20, 20], [shape[1] - 20, shape[0] - 20], size=(40, 2))
    for x, y in stars:
        image += 3000 * np.exp(-((xx - x - shift[0]) ** 2 + (yy - y - shift[1]) ** 2) / (2 * 1.6 ** 2))
    return image.astype("f4")


class UiServerTests(unittest.TestCase):
    def setUp(self):
        self.app = server.Application()
        self.app_patch = patch.object(server, "APP", self.app)
        self.app_patch.start()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.RequestHandler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.http.server_port}"

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(3)
        self.app_patch.stop()

    def get(self, route):
        try:
            response = urlopen(self.base + route, timeout=20)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def post(self, route, body):
        request = Request(self.base + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=20)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def finish(self):
        deadline = time.monotonic() + 10
        while self.app.snapshot()["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.01)

    def run_job(self, lines, label="Calibration"):
        def runner(_config, log, _progress):
            for line in lines:
                log(line)
            return {"done": True}
        self.assertTrue(self.app.start(None, runner=runner, label=label))
        self.finish()

    # ---- incremental job log -------------------------------------------------
    def test_incremental_log_returns_only_new_lines(self):
        self.run_job(["one", "two", "three"])
        status, first = self.get("/api/job?since=0")
        self.assertEqual(status, 200)
        self.assertEqual(first["lines"], ["Calibration job queued", "one", "two", "three"])
        self.assertEqual(first["next"], 4)
        self.assertEqual(first["result"], {"done": True})
        _, again = self.get(f"/api/job?since={first['next']}&job={first['job_id']}")
        self.assertEqual(again["lines"], [])
        self.assertFalse(again["reset"])
        # Legacy full snapshot still works for older clients.
        _, legacy = self.get("/api/job")
        self.assertEqual(legacy["logs"][-1], "three")

    def test_new_job_resets_the_client_cursor(self):
        self.run_job(["first job"])
        _, old = self.get("/api/job?since=0")
        self.run_job(["second job"], label="Photometry")
        _, fresh = self.get(f"/api/job?since={old['next']}&job={old['job_id']}")
        self.assertTrue(fresh["reset"])
        self.assertEqual(fresh["lines"], ["Photometry job queued", "second job"])
        self.assertNotEqual(fresh["job_id"], old["job_id"])

    def test_trimmed_log_keeps_absolute_indices(self):
        with patch.object(server, "JOB_LOG_LIMIT", 5):
            self.run_job([f"line {index}" for index in range(10)])
        _, payload = self.get("/api/job?since=0&job=1")
        self.assertTrue(payload["reset"])  # index 0 was trimmed
        self.assertEqual(payload["start"], 6)
        self.assertEqual(payload["lines"], [f"line {index}" for index in range(5, 10)])
        _, tail = self.get(f"/api/job?since=10&job={payload['job_id']}")
        self.assertFalse(tail["reset"])
        self.assertEqual(tail["lines"], ["line 9"])

    def test_warning_lines_survive_trimming_and_dedupe(self):
        lines = ["WARNING: no Lum flats from night 2026-08-01; using flats from 2026-08-03.", *[f"n{i}" for i in range(20)],
                 "WARNING: no Lum flats from night 2026-08-01; using flats from 2026-08-03.",
                 "  [verbose] detail", "WARNING: no celestial WCS was solved for this run"]
        with patch.object(server, "JOB_LOG_LIMIT", 6):
            self.run_job(lines)
        _, payload = self.get("/api/job?since=0")
        self.assertEqual(len(payload["warnings"]), 2)
        self.assertTrue(all(item.startswith("WARNING:") for item in payload["warnings"]))

    def test_running_job_omits_large_result(self):
        release = threading.Event()
        self.app.start(None, runner=lambda *_: release.wait(5) and {}, label="Calibration")
        try:
            self.app.update_live(frames=[{"aligned": "x"}] * 3)
            _, payload = self.get("/api/job?since=0")
            self.assertEqual(payload["status"], "running")
            self.assertNotIn("result", payload)
        finally:
            release.set()
            self.finish()

    def test_log_download_is_plain_text_attachment(self):
        self.run_job(["alpha", "WARNING: beta"])
        with urlopen(self.base + "/api/job/log", timeout=10) as response:
            self.assertIn("attachment", response.headers["Content-Disposition"])
            self.assertIn("neon_calibration.log", response.headers["Content-Disposition"])
            text = response.read().decode()
        self.assertIn("alpha\nWARNING: beta", text)

    # ---- diagnostics -------------------------------------------------------
    def test_diagnostics_reports_runtime_and_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            astap = Path(tmp) / "astap.exe"
            astap.write_bytes(b"")
            (Path(tmp) / "d50_0101.1476").write_bytes(b"")
            with patch.object(server, "find_plate_solver", return_value=("astap", str(astap))):
                status, report = self.get(f"/api/diagnostics?refresh=1&output_dir={quote(tmp)}")
        self.assertEqual(status, 200)
        self.assertTrue(report["python"]["executable"])
        self.assertTrue(report["packages"]["numpy"])
        self.assertTrue(report["packages"]["astropy"])
        self.assertIn("accelerated", report["native"])
        self.assertIn("wsl", report["platform"])
        solver = report["plate_solver"]
        self.assertTrue(solver["found"])
        self.assertEqual(solver["kind"], "astap")
        self.assertTrue(solver["astap_database"]["found"])
        self.assertEqual(solver["astap_database"]["families"], ["d50"])
        self.assertIsNotNone(report["output"]["free_gb"])
        server._DIAGNOSTIC_CACHE.clear()

    def test_missing_solver_is_reported_not_raised(self):
        with patch.object(server, "find_plate_solver", return_value=None):
            _, report = self.get("/api/diagnostics?refresh=1")
        self.assertFalse(report["plate_solver"]["found"])
        self.assertNotIn("astap_database", report["plate_solver"])
        server._DIAGNOSTIC_CACHE.clear()

    def test_cloud_sync_folders_are_detected(self):
        # Windows and WSL spellings must both be recognized on every platform.
        self.assertEqual(server.cloud_sync_provider(r"C:\Users\me\OneDrive\Desktop\run\output"), "OneDrive")
        self.assertEqual(server.cloud_sync_provider("/mnt/c/Users/me/OneDrive/Desktop/run/output"), "OneDrive")
        self.assertEqual(server.cloud_sync_provider(r"C:\Users\me\OneDrive - Contoso\run"), "OneDrive")
        self.assertEqual(server.cloud_sync_provider("/home/me/Dropbox (Personal)/astro"), "Dropbox")
        self.assertEqual(server.cloud_sync_provider(r"G:\My Drive\astro"), "Google Drive")
        self.assertEqual(server.cloud_sync_provider("/Users/me/Library/Mobile Documents/com~apple~CloudDocs/x"), "iCloud Drive")
        with patch.dict(os.environ, {"OneDrive": "", "OneDriveConsumer": "", "OneDriveCommercial": ""}):
            self.assertIsNone(server.cloud_sync_provider(r"D:\Astro\IC5146\output"))
            self.assertIsNone(server.cloud_sync_provider("/mnt/d/Astro/IC5146/output"))
            self.assertIsNone(server.cloud_sync_provider(""))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"OneDrive": tmp}):
                self.assertEqual(server.cloud_sync_provider(Path(tmp) / "Pictures" / "out"), "OneDrive")
        _, report = self.get("/api/path-check?path=" + quote(r"C:\Users\me\OneDrive\out"))
        self.assertEqual(report["cloud_provider"], "OneDrive")

    # ---- frame review --------------------------------------------------------
    def _write_run(self, root: Path, reliable=(True, True, False)):
        aligned = root / "aligned"
        aligned.mkdir(parents=True)
        frames = []
        for index, ok in enumerate(reliable):
            path = aligned / f"light_{index}.fits"
            registration = FrameAlignment(meridian_flipped=index == 1, reliable=ok, rotation_deg=0.5 * index,
                                          matches=30 - index, residual_px=0.2 + index)
            header = registration.write_header(fits.Header())
            header["DATE-OBS"] = f"2026-08-0{index + 1}T03:00:00"
            header["EXPTIME"] = 120.0
            fits.writeto(path, _star_field(shift=(0, 0) if index != 2 else (5.4, -3.0)), header)
            frames.append(dict(aligned=str(path.resolve()), source=str((root / "raw" / path.name).resolve()),
                               included=ok, quality_flags=[] if ok else ["alignment_uncertain"],
                               alignment_reliable=ok, filter_name="Lum", observing_night=f"2026-08-0{index}"))
        preprocessing._write_calibration_manifest(root, dict(
            frames=frames, alignment_reference=frames[0]["source"], master_dark=str(root / "d.fits"),
            master_flat=str(root / "f.fits"), workflow_mode="variable_star"))
        return frames

    def test_frame_headers_expose_registration_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = self._write_run(Path(tmp))
            status, report = self.get("/api/frame-headers?output_dir=" + quote(tmp))
        self.assertEqual(status, 200)
        self.assertEqual(report["reference"], frames[0]["aligned"])
        second = report["frames"][frames[1]["aligned"]]
        self.assertEqual(second["matches"], 29)
        self.assertAlmostEqual(second["residual_px"], 1.2)
        self.assertTrue(second["meridian_flipped"])
        self.assertFalse(report["frames"][frames[2]["aligned"]]["reliable"])
        self.assertGreater(second["jd"], 2461000)

    def test_batch_review_applies_and_reports_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = self._write_run(Path(tmp))
            status, result = self.post("/api/frame-review/batch", dict(
                output_dir=tmp, decisions=[dict(aligned=frames[0]["aligned"], included=False),
                                           dict(aligned=frames[2]["aligned"], included=True)]))
            self.assertEqual(status, 200)
            self.assertEqual(result["batch"]["applied"], 1)
            self.assertEqual(len(result["batch"]["skipped"]), 1)
            self.assertIn("registration", result["batch"]["skipped"][0]["reason"])
            by_path = {frame["aligned"]: frame for frame in result["frames"]}
            self.assertFalse(by_path[frames[0]["aligned"]]["included"])
            self.assertFalse(by_path[frames[2]["aligned"]]["included"])
            status, result = self.post("/api/frame-review/batch", dict(
                output_dir=tmp, aligned=[frames[0]["aligned"], frames[1]["aligned"]], included=True))
            self.assertEqual(result["batch"]["applied"], 2)
            self.assertEqual(result["stacked_frame_count"], 2)

    def test_batch_review_refused_while_job_runs(self):
        release = threading.Event()
        self.app.start(None, runner=lambda *_: release.wait(5) and {}, label="Calibration")
        try:
            status, payload = self.post("/api/frame-review/batch", dict(output_dir=".", aligned=["x"], included=False))
            self.assertEqual(status, 400)
            self.assertIn("Wait", payload["error"])
        finally:
            release.set()
            self.finish()

    def test_frame_crop_shows_misregistration(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = self._write_run(Path(tmp))
            route = "/api/frame-crop?output_dir={}&aligned={}&cx=160&cy=128&size=200&locator=1"
            status, good = self.get(route.format(quote(tmp), quote(frames[1]["aligned"])))
            self.assertEqual(status, 200, good)
            _, bad = self.get(route.format(quote(tmp), quote(frames[2]["aligned"])))
            status, outside = self.get(route.format(quote(tmp), quote(str(Path(tmp) / "other.fits"))))
        self.assertTrue(good["frame"]["image"].startswith("data:image/png;base64,"))
        self.assertTrue(good["reference"]["stars"])
        self.assertEqual(good["region"]["size"], 200)
        self.assertLess(good["offsets"]["median_distance"], 0.5)
        self.assertGreater(bad["offsets"]["median_distance"], 4.5)
        # Centroids give sub-pixel offsets, not whole-pixel peak positions.
        self.assertAlmostEqual(bad["offsets"]["median_dx"], 5.4, delta=0.25)
        # Display coordinates put FITS +y upward.
        self.assertAlmostEqual(bad["offsets"]["median_dy"], 3.0, delta=0.25)
        self.assertEqual(good["locator"]["width"], 320)
        self.assertEqual(status, 400)
        self.assertIn("manifest", outside["error"])

    # ---- bias frames -----------------------------------------------------------
    def test_resume_passes_bias_frames(self):
        captured = []
        def fake_start(config, runner=None, label=""):
            captured.append(config)
            return True
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.app, "start", side_effect=fake_start):
            status, _ = self.post("/api/resume", dict(output_dir=tmp, lights=["a.fits"], biases=["b1.fits", "b2.fits"]))
            self.assertEqual(status, 202)
            self.assertEqual([path.name for path in captured[-1].biases], ["b1.fits", "b2.fits"])
            preprocessing._write_calibration_manifest(Path(tmp), dict(
                lights=["a.fits"], darks=[], flats=[], biases=["m.fits"], frames=[]))
            self.post("/api/resume", dict(output_dir=tmp))
            self.assertEqual([path.name for path in captured[-1].biases], ["m.fits"])

    def test_removed_survey_routes_are_gone(self):
        for route in ("/survey.js", "/epoch_survey.js", "/api/survey/status", "/api/epoch-survey/status?root=x"):
            with self.subTest(route=route):
                with self.assertRaises(HTTPError) as caught:
                    urlopen(self.base + route, timeout=10)
                caught.exception.close()
                self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
