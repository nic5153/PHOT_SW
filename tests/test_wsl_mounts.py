"""Windows drives mounted in WSL (/mnt/c, /mnt/d) refuse chmod with EPERM."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from neon_photometry.archive import sync_tree_to_archive
from neon_photometry.fitsio import header_has_wcs
from neon_photometry.wcs_solver import update_fits_celestial_wcs


def refuse_chmod(*args, **kwargs):
    raise PermissionError(1, "Operation not permitted")


class ChmodRefusingMountTest(unittest.TestCase):
    def test_wcs_update_grows_header_without_chmod(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aligned.fit"
            data = np.arange(60 * 80, dtype=np.float32).reshape(60, 80)
            header = fits.Header({"EXPTIME": 120, "FILTER": "L", "ALNVER": 3})
            fits.writeto(path, data, header)
            solved = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 40.5, "CRPIX2": 30.5,
                                  "CRVAL1": 328.35, "CRVAL2": 47.27, "CD1_1": -2.9e-4, "CD1_2": 3.5e-5,
                                  "CD2_1": -3.5e-5, "CD2_2": -2.9e-4})
            for i in range(40):  # force the header past its 2880-byte block
                solved[f"COMMENT"] = "x" * 60
            with patch("os.chmod", side_effect=refuse_chmod):
                update_fits_celestial_wcs(path, solved)
            updated = fits.getheader(path)
            self.assertTrue(header_has_wcs(updated))
            self.assertEqual(updated["FILTER"], "L")
            np.testing.assert_array_equal(fits.getdata(path), data)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["aligned.fit"])  # no temp left behind

    def test_archive_sync_keeps_mtime_when_chmod_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, archive = Path(tmp) / "staging", Path(tmp) / "archive"
            (source / "aligned").mkdir(parents=True)
            frame = source / "aligned" / "a.fit"
            frame.write_bytes(b"x" * 2880)
            os.utime(frame, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            with patch.object(shutil, "copystat", side_effect=refuse_chmod):
                first = sync_tree_to_archive(source, archive, log=lambda _: None)
                second = sync_tree_to_archive(source, archive, log=lambda _: None)
            self.assertEqual(first["copied_files"], 1)
            self.assertEqual(second["copied_files"], 0)  # mtime preserved, so incremental sync skips it
            self.assertEqual((archive / "aligned" / "a.fit").read_bytes(), frame.read_bytes())


class ReviewPathLookupTest(unittest.TestCase):
    def test_review_decisions_never_resolve_every_manifest_path(self):
        # Path.resolve() costs ~11 ms per call on /mnt/d; resolving all 619
        # frames made each Keep/Reject take over 7 s.
        import json
        from neon_photometry.preprocessing import apply_frame_review, apply_frame_reviews
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            frames = [dict(aligned=str(output / "aligned" / f"f{i}.fit"), included=True, alignment_reliable=i != 3,
                           quality_flags=[], quality_metrics={}) for i in range(50)]
            (output / "calibration_manifest.json").write_text(json.dumps({"frames": frames}))
            original = Path.resolve
            with patch.object(Path, "resolve", autospec=True, side_effect=original) as resolve:
                manifest = apply_frame_review(output, frames[7]["aligned"], False)
                self.assertFalse(manifest["frames"][7]["included"])
                manifest, skipped = apply_frame_reviews(output, [(f["aligned"], f["aligned"].endswith("f3.fit")) for f in frames[:10]])
            # The output folder and manifest path may be resolved; never one call per frame.
            self.assertLess(resolve.call_count, 10)
            self.assertEqual([item["aligned"] for item in skipped], [frames[3]["aligned"]])  # failed registration can't be kept
            self.assertEqual(sum(not f["included"] for f in manifest["frames"]), 9)


if __name__ == "__main__":
    unittest.main()
