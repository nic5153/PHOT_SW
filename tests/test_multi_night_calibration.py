"""Multi-night runs: per-night flats, temperature checks, failed registrations, solver discovery."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from neon_photometry import wcs_solver
from neon_photometry.calibration import observing_night, validate_calibration_metadata, verbose_logger
from neon_photometry.models import CalibrationConfig
from neon_photometry.preprocessing import (
    _apply_sequence_frame_quality_flags,
    _build_master_flats,
    _master_flat_nights,
    _select_master_flat,
    apply_frame_review,
)


def write(path, data, **cards):
    header = fits.Header({"EXPTIME": 4, "GAIN": 100, "OFFSET": 50, "FILTER": "L", **cards})
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, np.asarray(data, dtype=np.float32), header)
    return path


class ObservingNightTest(unittest.TestCase):
    def test_evening_and_morning_exposures_share_a_night(self):
        arizona = {"SITELONG": "-110 58 28.920"}
        evening = fits.Header({"DATE-OBS": "2026-09-26T01:07:39", **arizona})  # 18:07 local, 09-25
        morning = fits.Header({"DATE-OBS": "2026-09-26T11:30:00", **arizona})  # 04:30 local
        next_night = fits.Header({"DATE-OBS": "2026-09-27T03:00:00", **arizona})
        self.assertEqual(observing_night(evening), "2026-09-25")
        self.assertEqual(observing_night(morning), "2026-09-25")
        self.assertEqual(observing_night(next_night), "2026-09-26")
        self.assertIsNone(observing_night(fits.Header()))
        # Without a longitude, UTC-12h is used.
        self.assertEqual(observing_night(fits.Header({"DATE-OBS": "2026-09-26T04:00:00"})), "2026-09-25")


class PerNightFlatTest(unittest.TestCase):
    def test_lights_use_flats_from_their_own_night_and_warn_otherwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yy, xx = np.indices((16, 16))
            first = 1000 * (1 + xx / 100)
            second = 1000 * (1 + yy / 100)  # dust/vignetting moved between nights
            flats = [write(root / "flats" / f"a{i}.fits", first, **{"DATE-OBS": "2026-09-26T02:00:00"}) for i in range(2)]
            flats += [write(root / "flats" / f"b{i}.fits", second, **{"DATE-OBS": "2026-10-03T02:00:00"}) for i in range(2)]
            light = write(root / "light.fits", np.full((16, 16), 500.0))
            config = CalibrationConfig([], flats, [light], root / "out", solve_wcs=False)
            (root / "out").mkdir()
            arrays, paths = _build_master_flats(config, np.zeros((16, 16)), root / "out", lambda _: None)
            # One filter outside the color preset keeps the DEFAULT key, now split per night.
            self.assertEqual(sorted(arrays), ["DEFAULT@2026-09-25", "DEFAULT@2026-10-02"])
            self.assertEqual(sorted(path.name for path in paths.values()),
                             ["master_flat_2026-09-25.fits", "master_flat_2026-10-02.fits"])
            nights = _master_flat_nights(paths)
            logs, warned = [], set()
            chosen = _select_master_flat("L", arrays, logs.append, "2026-10-02", nights, warned)
            np.testing.assert_allclose(chosen, second / np.median(second), rtol=1e-6)
            self.assertEqual(logs, [])
            # A night without flats takes the nearest night's flats and warns once.
            chosen = _select_master_flat("L", arrays, logs.append, "2026-09-27", nights, warned)
            np.testing.assert_allclose(chosen, first / np.median(first), rtol=1e-6)
            _select_master_flat("L", arrays, logs.append, "2026-09-27", nights, warned)
            self.assertEqual(len(logs), 1)
            self.assertIn("no L flats from night 2026-09-27", logs[0])
            self.assertIn("dust donuts", logs[0].lower())

    def test_single_night_flats_warn_for_lights_from_other_nights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flat = write(root / "flat.fits", np.full((8, 8), 1000.0), **{"DATE-OBS": "2026-09-26T02:00:00"})
            config = CalibrationConfig([], [flat], [flat], root, solve_wcs=False)
            arrays, paths = _build_master_flats(config, np.zeros((8, 8)), root, lambda _: None)
            self.assertEqual(list(arrays), ["DEFAULT"])
            self.assertEqual(fits.getheader(paths["DEFAULT"])["FLATNITE"], "2026-09-25")
            logs = []
            _select_master_flat("L", arrays, logs.append, "2026-09-25", _master_flat_nights(paths), set())
            self.assertEqual(logs, [])
            _select_master_flat("L", arrays, logs.append, "2026-10-07", _master_flat_nights(paths), set())
            self.assertTrue(logs and logs[0].startswith("WARNING"))


class TemperatureWarningTest(unittest.TestCase):
    def test_lights_colder_than_darks_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dark = write(root / "dark.fits", np.zeros((4, 4)), **{"CCD-TEMP": -12.0})
            lights = [write(root / f"l{i}.fits", np.zeros((4, 4)), **{"CCD-TEMP": t}) for i, t in enumerate((-12.0, -15.0))]
            logs = []
            validate_calibration_metadata([dark], [], lights, logs.append)
            self.assertEqual(len(logs), 1)
            self.assertIn("1/2 light(s)", logs[0])


class DarkOffsetShiftTest(unittest.TestCase):
    """Darks at offset 50, lights/flats/dark flats at offset 100 (the MGAB-V233 case)."""

    def make_run(self, root, with_dark_flats=True):
        from neon_photometry.preprocessing import run_calibration_pipeline  # noqa: F401  (import check)
        shape = (40, 48)
        hot = np.zeros(shape, np.float32); hot[10, 12] = 900.0
        sky = np.full(shape, 500.0, np.float32)
        common = {"GAIN": 100, "XBINNING": 1, "YBINNING": 1, "FILTER": "L", "DATE-OBS": "2026-10-02T05:00:00"}
        darks = [write(root / "darks" / f"d{i}.fits", 16 + hot, **{**common, "OFFSET": 50, "EXPTIME": 120, "IMAGETYP": "Dark Frame"}) for i in range(3)]
        lights = [write(root / "lights" / f"l{i}.fits", 64 + hot + sky, **{**common, "OFFSET": 100, "EXPTIME": 120, "IMAGETYP": "Light Frame"}) for i in range(2)]
        flats = [write(root / "flats" / f"f{i}.fits", np.full(shape, 64 + 20000.0), **{**common, "OFFSET": 100, "EXPTIME": 0.002, "IMAGETYP": "Flat Frame"}) for i in range(2)]
        dark_flats = [write(root / "darkflats" / f"df{i}.fits", np.full(shape, 64.0), **{**common, "OFFSET": 100, "EXPTIME": 0.002, "IMAGETYP": "Flat Frame"}) for i in range(2)] if with_dark_flats else []
        return darks, flats, lights, dark_flats, hot, sky

    def test_offset_mismatch_is_rejected_by_default_and_corrected_on_request(self):
        from neon_photometry.preprocessing import run_calibration_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, flats, lights, dark_flats, hot, sky = self.make_run(root)
            strict = CalibrationConfig(darks, flats, lights, root / "strict", solve_wcs=False, align_frames=False, dark_flats=dark_flats)
            with self.assertRaisesRegex(ValueError, "OFFSET=100.*Shift darks to the light offset"):
                run_calibration_pipeline(strict, log=lambda _: None)
            shifted = CalibrationConfig(darks, flats, lights, root / "shifted", solve_wcs=False, align_frames=False,
                                        dark_flats=dark_flats, dark_offset_shift=True)
            logs = []
            manifest = run_calibration_pipeline(shifted, log=logs.append)
            self.assertTrue(any("darks shifted by +48.0 ADU" in line for line in logs), logs)
            calibrated = np.array(fits.getdata(manifest["frames"][0]["calibrated"], memmap=False))
            np.testing.assert_allclose(calibrated, sky, atol=1e-3)  # pedestal and hot pixel both removed
            header = fits.getheader(root / "shifted" / "masters" / "master_dark_offset_shifted.fits")
            self.assertAlmostEqual(header["DARKSHFT"], 48.0)
            self.assertEqual((header["DARKOFFS"], header["LIGHTOFF"]), (50, 100))

    def test_offset_shift_needs_a_pedestal_reference_at_the_light_offset(self):
        from neon_photometry.preprocessing import run_calibration_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            darks, flats, lights, _, _, _ = self.make_run(root, with_dark_flats=False)
            config = CalibrationConfig(darks, flats, lights, root / "out", solve_wcs=False, align_frames=False,
                                       dark_offset_shift=True)
            with self.assertRaisesRegex(ValueError, "pedestal reference"):
                run_calibration_pipeline(config, log=lambda _: None)


class DarkOptimizationAndFlatIsolationTest(unittest.TestCase):
    def run_case(self, root, name, **options):
        from neon_photometry.preprocessing import run_calibration_pipeline
        shape = (64, 80)
        rng = np.random.default_rng(5)
        hot = np.zeros(shape, np.float32)
        rows, columns = rng.integers(3, 61, 120), rng.integers(3, 77, 120)
        hot[rows, columns] = rng.uniform(400, 1500, 120)
        vignette = (1 - 0.2 * ((np.indices(shape)[1] - 40) / 40.0) ** 2).astype(np.float32)
        common = {"GAIN": 100, "XBINNING": 1, "YBINNING": 1, "FILTER": "L", "DATE-OBS": "2026-10-02T05:00:00"}
        base = root / "frames"
        if not base.exists():
            # Darks ~12% warmer than the lights: hot pixels 1.0x in darks, 0.88x in lights.
            for i in range(3):
                write(base / "darks" / f"d{i}.fits", 16 + hot, **{**common, "OFFSET": 50, "EXPTIME": 120})
            for i in range(2):
                write(base / "lights" / f"l{i}.fits", 16 + 0.88 * hot + 3000 * vignette,
                      **{**common, "OFFSET": 50, "EXPTIME": 120})
            # A 120 s flat at the darks' settings: it must reuse the UNMODIFIED light dark.
            for i in range(2):
                write(base / "flats" / f"f{i}.fits", 16 + hot + 20000 * vignette, **{**common, "OFFSET": 50, "EXPTIME": 120})
        files = lambda folder: sorted((base / folder).glob("*.fits"))
        config = CalibrationConfig(files("darks"), files("flats"), files("lights"), root / name, solve_wcs=False,
                                   align_frames=False, **options)
        manifest = run_calibration_pipeline(config, log=lambda _: None)
        calibrated = np.array(fits.getdata(manifest["frames"][0]["calibrated"], memmap=False))
        flat = np.array(fits.getdata(root / name / "masters" / "master_flat.fits", memmap=False))
        return calibrated, flat, hot, fits.getheader(manifest["frames"][0]["calibrated"])

    def test_dark_optimization_fixes_hot_pixels_and_flats_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, plain_flat, hot, _ = self.run_case(root, "plain")
            optimized, optimized_flat, _, header = self.run_case(root, "optimized", dark_optimization=True)
            sky = np.median(plain)
            mask = hot > 0
            self.assertLess(float(np.median(plain[mask] - sky)), -40)        # over-subtracted without the option
            self.assertLess(abs(float(np.median(optimized[mask] - sky))), 5)  # fixed with it
            self.assertAlmostEqual(header["DARKSCAL"], 0.88, delta=0.01)
            self.assertTrue(header["DARKOPT"])
            # Flat calibration is identical with or without the light-only option.
            np.testing.assert_array_equal(plain_flat, optimized_flat)

    def test_offset_shift_never_reaches_flats_that_reuse_the_light_dark(self):
        from neon_photometry.preprocessing import run_calibration_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (40, 48)
            hot = np.zeros(shape, np.float32); hot[5, 7] = 800.0
            vignette = (1 - 0.2 * ((np.indices(shape)[1] - 24) / 24.0) ** 2).astype(np.float32)
            common = {"GAIN": 100, "XBINNING": 1, "YBINNING": 1, "FILTER": "L", "DATE-OBS": "2026-10-02T05:00:00"}
            darks = [write(root / "darks" / f"d{i}.fits", 16 + hot, **{**common, "OFFSET": 50, "EXPTIME": 120}) for i in range(3)]
            lights = [write(root / "lights" / f"l{i}.fits", 64 + hot + 3000 * vignette, **{**common, "OFFSET": 100, "EXPTIME": 120}) for i in range(2)]
            # Flats at the DARKS' offset and exposure reuse the light master dark.
            flats = [write(root / "flats" / f"f{i}.fits", 16 + hot + 20000 * vignette, **{**common, "OFFSET": 50, "EXPTIME": 120}) for i in range(2)]
            bias = [write(root / "bias" / f"b{i}.fits", np.full(shape, 64.0), **{**common, "OFFSET": 100, "EXPTIME": 0.0}) for i in range(2)]
            config = CalibrationConfig(darks, flats, lights, root / "out", solve_wcs=False, align_frames=False,
                                       biases=bias, dark_offset_shift=True)
            manifest = run_calibration_pipeline(config, log=lambda _: None)
            master_flat = np.array(fits.getdata(root / "out" / "masters" / "master_flat.fits", memmap=False))
            # Unshifted dark: (flat - dark) = 20000 * vignette exactly. A shifted dark would leave -48 ADU.
            np.testing.assert_allclose(master_flat, vignette / np.median(vignette), rtol=1e-5)
            calibrated = np.array(fits.getdata(manifest["frames"][0]["calibrated"], memmap=False))
            np.testing.assert_allclose(calibrated, 3000 * np.median(vignette), rtol=1e-4)  # lights: pedestal + hot removed


class FailedRegistrationTest(unittest.TestCase):
    def test_manual_keep_cannot_stack_an_unregistered_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            aligned = write(output / "aligned" / "a.fits", np.zeros((4, 4)))
            frame = dict(aligned=str(aligned), calibrated=str(aligned), included=True, review_decision="keep",
                         alignment_reliable=False, quality_flags=["alignment_uncertain"],
                         review_preview="x.png", quality_metrics={"detected_sources": 10})
            products = _apply_sequence_frame_quality_flags(output, [dict(frame)])
            self.assertFalse(products[0]["included"])
            (output / "calibration_manifest.json").write_text(json.dumps({"frames": [frame]}))
            with self.assertRaisesRegex(ValueError, "failed star-pattern registration"):
                apply_frame_review(output, aligned, True)
            self.assertFalse(apply_frame_review(output, aligned, False)["frames"][0]["included"])


class SolverDiscoveryTest(unittest.TestCase):
    def test_windows_astap_is_found_and_called_with_a_windows_path_from_wsl(self):
        with tempfile.TemporaryDirectory() as tmp:
            astap = Path(tmp) / "astap.exe"
            astap.write_bytes(b"")
            with patch.object(wcs_solver, "running_under_wsl", return_value=True), \
                 patch.object(wcs_solver, "WSL_ASTAP_LOCATIONS", [astap]), \
                 patch.object(wcs_solver.shutil, "which", return_value=None):
                self.assertEqual(wcs_solver.find_plate_solver("auto"), ("astap", str(astap)))
                calls = []

                def run(command, **kwargs):
                    calls.append(command)
                    if command[0] == "wslpath":
                        return subprocess.CompletedProcess(command, 0, "C:\\data\\light.fit\n", "")
                    return subprocess.CompletedProcess(command, 1, "", "")

                with patch.object(wcs_solver.subprocess, "run", side_effect=run):
                    logs = []
                    self.assertIsNone(wcs_solver._solve_with_astap(Path(tmp) / "light.fit", fits.Header(), str(astap), logs.append))
            self.assertEqual(calls[1][:3], [str(astap), "-f", "C:\\data\\light.fit"])
            self.assertTrue(any("ASTAP solve failed" in line for line in logs))

    def test_wsl_solve_field_uses_the_default_distribution(self):
        seen = []

        def run(command, **kwargs):
            seen.append(command)
            return subprocess.CompletedProcess(command, 0, "/usr/bin/solve-field\n", "")

        with patch.object(wcs_solver.platform, "system", return_value="Windows"), \
             patch.object(wcs_solver, "running_under_wsl", return_value=False), \
             patch.object(wcs_solver.shutil, "which", side_effect=lambda name: "wsl.exe" if name.startswith("wsl") else None), \
             patch.object(wcs_solver, "ASTAP_LOCATIONS", []), \
             patch.object(wcs_solver, "WSL_ASTAP_LOCATIONS", []), \
             patch.dict(wcs_solver.os.environ, {"NEON_ASTRO_WSL_DISTRO": ""}), \
             patch.object(wcs_solver.subprocess, "run", side_effect=run):
            self.assertEqual(wcs_solver.find_plate_solver("auto"), ("wsl-solve-field", "wsl.exe"))
        self.assertNotIn("-d", seen[0])


class VerboseLoggerTest(unittest.TestCase):
    def test_detail_lines_are_silent_unless_enabled_and_never_look_like_stages(self):
        lines = []
        verbose_logger(lines.append, False)("hidden")
        verbose_logger(lines.append, True)("Stage 04/05: shown")
        self.assertEqual(len(lines), 1)
        self.assertFalse(lines[0].startswith("Stage "))
        self.assertTrue(lines[0].endswith("Stage 04/05: shown"))


if __name__ == "__main__":
    unittest.main()
