"""Raw-frame tarballs: packing, verifying, header discovery, extraction for runs and cleanup."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits

from neon_photometry import pipeline
from neon_photometry.archives import (
    RAW_EXTRACTION_DIR, archive_frame_headers, create_archive, extract_members, extracted_inputs, is_member_path,
    is_seekable_member, resolve, split_member, verify_archive, zstd_backend,
)
from neon_photometry.fitsio import discover_fits, read_fits, read_header
from neon_photometry.models import CalibrationConfig, PipelineConfig, StarPosition
from neon_photometry.preprocessing import run_calibration_pipeline

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (64, 80)
CARDS = {"GAIN": 100, "OFFSET": 50, "XBINNING": 1, "YBINNING": 1}


def write(path, data, **cards):
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header({**CARDS, **cards})).writeto(path)
    return path


def star_field(shift, rng):
    yy, xx = np.indices(SHAPE)
    image = np.full(SHAPE, 600.0)
    for x, y, flux in ((20, 18, 30000), (55, 22, 26000), (38, 44, 34000), (66, 50, 22000), (14, 52, 25000),
                       (48, 10, 20000), (30, 30, 18000), (70, 12, 21000)):
        image += flux / (2 * np.pi * 1.6 ** 2) * np.exp(-((xx - x - shift[0]) ** 2 + (yy - y - shift[1]) ** 2) / 5.12)
    return image + rng.normal(0, 5, SHAPE)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PackingTest(unittest.TestCase):
    def test_pack_verify_and_originals_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp).resolve() / "Lights"   # Windows CI's temp path is an 8.3 short name
            rng = np.random.default_rng(1)
            files = [write(lights / ("L" if i < 2 else "R") / f"light_{i:02d}.fits", star_field((0, 0), rng),
                           EXPTIME=60.0, FILTER="L" if i < 2 else "R") for i in range(4)]
            before = {path: sha(path) for path in files}
            for compression in ("gz", "none"):
                logs = []
                result = create_archive(lights, compression=compression, log=logs.append)
                archive = Path(result["archive"])
                self.assertEqual(archive.parent, lights.parent)
                self.assertTrue(result["verified"])
                self.assertEqual(result["files"], 4)
                self.assertTrue(any("not changed or deleted" in line for line in logs))
                names = [name for name, _ in archive_frame_headers(archive)]
                self.assertEqual(names, ["Lights/L/light_00.fits", "Lights/L/light_01.fits",
                                         "Lights/R/light_02.fits", "Lights/R/light_03.fits"])
                self.assertEqual(dict(archive_frame_headers(archive))["Lights/R/light_03.fits"]["FILTER"], "R")
                verify_archive(archive, log=lambda _: None)
                with self.assertRaises(FileExistsError):
                    create_archive(lights, compression=compression, log=lambda _: None)
            self.assertEqual(before, {path: sha(path) for path in files})   # originals unchanged
            self.assertFalse(list(Path(tmp).glob("*.partial")))

    def test_corrupt_member_fails_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp) / "Lights"
            write(lights / "a.fits", np.ones(SHAPE), EXPTIME=1.0)
            archive = Path(create_archive(lights, compression="none", log=lambda _: None)["archive"])
            entries = [{"name": "Lights/a.fits", "size": 0, "sha256": "0" * 64}]
            with self.assertRaisesRegex(ValueError, "Verification failed"):
                verify_archive(archive, entries, log=lambda _: None)

    def test_uncompressed_members_are_read_in_place(self):
        # Calibration inspection reads selected frames straight from a .tar without extracting them.
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp) / "Darks"
            data = np.arange(SHAPE[0] * SHAPE[1], dtype=np.float32).reshape(SHAPE)
            write(lights / "d.fits", data, EXPTIME=2.0, IMAGETYP="Dark")
            archive = Path(create_archive(lights, compression="none", log=lambda _: None)["archive"])
            address = f"{archive}::Darks/d.fits"
            self.assertTrue(is_seekable_member(address))
            self.assertFalse(is_seekable_member(f"{archive}.gz::Darks/d.fits"))
            self.assertFalse(is_seekable_member(archive))
            pixels, header = read_fits(address)
            np.testing.assert_array_equal(pixels, data)
            self.assertEqual(read_header(address)["EXPTIME"], 2.0)
            with self.assertRaises(FileNotFoundError):
                read_fits(f"{archive}::Darks/missing.fits")

    def test_zstd_round_trip_when_available(self):
        if not zstd_backend():
            self.skipTest("no Zstandard support in this Python (pip install zstandard)")
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp) / "Lights"
            write(lights / "a.fits", np.arange(SHAPE[0] * SHAPE[1]).reshape(SHAPE), EXPTIME=1.0)
            archive = Path(create_archive(lights, compression="zst", log=lambda _: None)["archive"])
            self.assertTrue(archive.name.endswith(".tar.zst"))
            out = extract_members(archive, None, Path(tmp) / "x")
            self.assertEqual(sha(out["Lights/a.fits"]), sha(lights / "a.fits"))

    def test_unsafe_members_are_never_written_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "evil.tar"
            with tarfile.open(archive, "w") as tar:
                for name in ("../escape.fits", "/abs.fits", "Lights/ok.fits"):
                    info = tarfile.TarInfo(name)
                    info.size = 4
                    tar.addfile(info, io.BytesIO(b"FITS"))
            out = extract_members(archive, None, Path(tmp) / "dest", log=lambda _: None)
            self.assertEqual(list(out), ["Lights/ok.fits"])
            self.assertFalse((Path(tmp) / "escape.fits").exists())

    def test_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp) / "Lights"
            write(lights / "a.fits", np.ones(SHAPE), EXPTIME=1.0)
            result = subprocess.run([sys.executable, str(ROOT / "scripts" / "tar_lights.py"), str(lights),
                                     "--compression", "gz"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((Path(tmp) / "Lights.tar.gz").exists())
            check = subprocess.run([sys.executable, str(ROOT / "scripts" / "tar_lights.py"), "--verify",
                                    str(Path(tmp) / "Lights.tar.gz")], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)


class WorkstationTest(unittest.TestCase):
    def test_tarball_lights_are_discovered_calibrated_and_cleaned_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            rng = np.random.default_rng(2)
            for i in range(4):
                write(root / "darks" / f"dark_{i}.fits", 100 + rng.normal(0, 3, SHAPE), EXPTIME=60.0)
                write(root / "flats" / f"flat_{i}.fits", 20000 + rng.normal(0, 30, SHAPE), EXPTIME=1.0, FILTER="L")
            staging = Path(tmp) / "to_pack" / "Lights"
            for i in range(5):
                write(staging / f"light_{i:02d}.fits", 100 + star_field((0.4 * i, -0.3 * i), rng), EXPTIME=60.0,
                      FILTER="L", **{"DATE-OBS": f"2026-11-01T0{i}:00:00"})
            create_archive(staging, root / "Lights.tar.gz", compression="gz", log=lambda _: None)

            records = discover_fits(root)
            lights = [record for record in records if record.frame_type == "light"]
            self.assertEqual(len(lights), 5)
            self.assertTrue(all(is_member_path(record.path) for record in lights))
            self.assertEqual(lights[0].exposure, 60.0)
            self.assertEqual(split_member(lights[0].path)[1], "Lights/light_00.fits")

            out = Path(tmp) / "out"
            logs = []
            config = CalibrationConfig.from_dict({
                "darks": [r.path for r in records if r.frame_type == "dark"],
                "flats": [r.path for r in records if r.frame_type == "flat"],
                "lights": [r.path for r in lights], "output_dir": str(out), "solve_wcs": False})
            manifest = run_calibration_pipeline(config, log=logs.append)
            self.assertEqual(len(manifest["frames"]), 5)
            self.assertTrue(all(is_member_path(frame["source"]) for frame in manifest["frames"]))
            self.assertTrue(all(Path(frame["calibrated"]).exists() for frame in manifest["frames"]))
            self.assertFalse((out / RAW_EXTRACTION_DIR).exists())          # extracted copies removed
            self.assertTrue(any("tarball(s) are unchanged" in line for line in logs))
            saved = json.loads((out / "calibration_manifest.json").read_text())
            self.assertTrue(all(is_member_path(path) for path in saved["lights"]))
            self.assertEqual(len(saved["raw_archives"]), 1)

            # Photometry re-extracts the raw lights for its saturation guard, then removes them again.
            seen = {}

            def fake(config, log, progress, raw_files=None):
                seen["files"] = {key: path for key, path in (raw_files or {}).items()}
                seen["existed"] = all(path.exists() for path in seen["files"].values())
                return {"ok": True}

            aligned = [Path(frame["aligned"]) for frame in manifest["frames"]]
            photometry = PipelineConfig([], [], aligned, out, StarPosition("T", 38, 44), solve_wcs=False)
            with mock.patch.object(pipeline, "_run_aligned_photometry", side_effect=fake):
                self.assertEqual(pipeline.run_aligned_photometry(photometry, log=lambda _: None), {"ok": True})
            self.assertEqual(len(seen["files"]), 5)
            self.assertTrue(seen["existed"])
            self.assertFalse((out / RAW_EXTRACTION_DIR).exists())
            source = manifest["frames"][0]["source"]
            self.assertEqual(resolve(source, {}), Path(source))

    def test_extraction_is_removed_after_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            lights = Path(tmp) / "Lights"
            write(lights / "a.fits", np.ones(SHAPE), EXPTIME=1.0)
            archive = Path(create_archive(lights, compression="none", log=lambda _: None)["archive"])
            root = Path(tmp) / "out" / RAW_EXTRACTION_DIR
            with self.assertRaises(RuntimeError):
                with extracted_inputs([f"{archive}::Lights/a.fits"], root, log=lambda _: None) as mapping:
                    self.assertTrue(next(iter(mapping.values())).exists())
                    raise RuntimeError("calibration failed")
            self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
