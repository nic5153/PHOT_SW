import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from neon_photometry.fitsio import read_fits
from neon_photometry.survey_archive import (archive_epochs, archive_frames, group_visits, is_archive_member, load_index,
                                            open_member, scan_sources, split_member)


def _frame(path: Path, date: str, *, seed: int, ra: str = "00 42 44", dec: str = "+41 16 09", exposure: float = 30.0):
    rng = np.random.default_rng(seed)
    data = (rng.integers(100, 4000, size=(40, 60)) * 16).astype(np.uint16)
    data[3, 7] = 65535
    header = fits.Header({"OBJECT": "M31", "IMAGETYP": "Light Frame", "FILTER": "Lum", "EXPTIME": exposure,
                          "GAIN": 100, "OFFSET": 50, "XBINNING": 1, "DATE-OBS": date, "OBJCTRA": ra, "OBJCTDEC": dec,
                          "SITELONG": "-110 58 28.920", "SITELAT": "+32 13 33.600"})
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data, header).writeto(path)  # astropy stores uint16 as int16 + BZERO 32768, like the camera
    return data


class SurveyArchiveTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.source = self.root / "camera"
        self.archive = self.root / "survey"
        self.originals = {}
        # Night 1 (local 2026-10-01): two visits an hour apart; night 2: one visit.
        times = ["2026-10-02T04:00:00", "2026-10-02T04:01:00", "2026-10-02T04:02:00",
                 "2026-10-02T05:00:00", "2026-10-02T05:01:00", "2026-10-02T05:02:00",
                 "2026-10-03T04:00:00", "2026-10-03T04:01:00", "2026-10-03T04:02:00"]
        for index, stamp in enumerate(times):
            path = self.source / stamp[:10] / "M31" / f"L_Lum_M31_{index:04d}_Bin1x1_30s.fit"
            self.originals[path.name] = _frame(path, stamp, seed=index)
        # An exact duplicate (cloud mirror) and an unrelated target are ignored.
        mirror = self.root / "mirror" / "L_Lum_M31_0000_Bin1x1_30s.fit"
        mirror.parent.mkdir(parents=True)
        mirror.write_bytes((self.source / "2026-10-02" / "M31" / "L_Lum_M31_0000_Bin1x1_30s.fit").read_bytes())
        other = self.source / "2026-10-02" / "CY Aqr" / "L_Lum_CY_0001.fit"
        _frame(other, "2026-10-02T03:00:00", seed=99)
        with fits.open(other, mode="update") as hdul:
            hdul[0].header["OBJECT"] = "CY Aqr"

    def tearDown(self):
        self.directory.cleanup()

    def sources(self):
        return [self.source, self.root / "mirror"]

    def test_dry_run_writes_nothing(self):
        result = archive_epochs(self.sources(), self.archive, ["M31"], log=lambda _: None)
        self.assertFalse(result["written"])
        self.assertEqual([e["id"] for e in result["epochs"]], ["e001", "e002"])
        self.assertFalse((self.archive / "epochs").exists())

    def test_archive_is_lossless_and_addressable(self):
        archive_epochs(self.sources(), self.archive, ["M31"], write=True, log=lambda _: None)
        index = load_index(self.archive)
        self.assertEqual([(e["id"], e["frame_count"], e["visit_count"]) for e in index["epochs"]], [("e001", 6, 2), ("e002", 3, 1)])
        self.assertFalse(Path(index["epochs"][0]["archive"]).is_absolute())  # portable between Windows and WSL
        addresses = archive_frames(self.archive)
        self.assertEqual(len(addresses), 9)
        for address in addresses:
            self.assertTrue(is_archive_member(address))
            name = Path(split_member(address)[1]).name.replace(".fits.fz", ".fit")
            with open_member(address) as hdul:
                restored = np.asarray(hdul[1].data)
                self.assertEqual(hdul[1].header["OBJECT"], "M31")
            np.testing.assert_array_equal(restored, self.originals[name])
            data, header = read_fits(address)   # the general FITS reader understands archive members
            np.testing.assert_array_equal(data, self.originals[name].astype(np.float32))
        # Running again changes nothing.
        before = (self.archive / "epochs" / "index.json").read_text()
        archive_epochs(self.sources(), self.archive, ["M31"], write=True, log=lambda _: None)
        self.assertEqual(json.loads(before)["epochs"], json.loads((self.archive / "epochs" / "index.json").read_text())["epochs"])

    def test_new_frame_after_originals_deleted_keeps_archived_frames(self):
        archive_epochs(self.sources(), self.archive, ["M31"], write=True, log=lambda _: None)
        for path in list(self.source.rglob("*.fit")) + list((self.root / "mirror").rglob("*.fit")):
            path.unlink()                    # the observer deletes the originals ...
        late = self.source / "2026-10-02" / "M31" / "L_Lum_M31_0100_Bin1x1_30s.fit"
        self.originals[late.name] = _frame(late, "2026-10-02T06:00:00", seed=100)   # ... then adds a frame to night 1
        archive_epochs(self.sources(), self.archive, ["M31"], write=True, log=lambda _: None)
        epochs = {e["id"]: e for e in load_index(self.archive)["epochs"]}
        self.assertEqual(epochs["e001"]["frame_count"], 7)
        self.assertEqual(epochs["e002"]["frame_count"], 3)
        for address in archive_frames(self.archive):
            name = Path(split_member(address)[1]).name.replace(".fits.fz", ".fit")
            np.testing.assert_array_equal(read_fits(address)[0], self.originals[name].astype(np.float32))

    def test_scan_cache_and_visit_split_on_pointing(self):
        cache = {}
        frames, _ = scan_sources(self.sources(), ["M31"], cache=cache)
        self.assertEqual(len(frames), 9)
        again, _ = scan_sources(self.sources(), ["M31"], cache=cache)
        self.assertEqual([f.sha256 for f in again], [f.sha256 for f in frames])
        jumped = self.source / "2026-10-02" / "M31" / "L_Lum_M31_0050_Bin1x1_30s.fit"
        _frame(jumped, "2026-10-02T04:03:00", seed=50, ra="00 35 00")   # alternate field right after visit 1
        frames, _ = scan_sources(self.sources(), ["M31"], cache=cache)
        night = [f for f in frames if f.night == frames[0].night]
        self.assertEqual([len(v) for v in group_visits(night)], [3, 1, 3])


if __name__ == "__main__":
    unittest.main()
