import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits

from neon_photometry.alignment import FrameAlignment
from neon_photometry.calibration import (
    bad_pixels_in_aperture, build_bad_pixel_mask, combine_frames, cosmetic_correct, create_master_flat,
)
from neon_photometry.imaging import compute_stack_normalization
from neon_photometry.preprocessing import _blockwise_stack_and_rms, cloud_sync_folder
from neon_photometry.variability_noise import UnsupportedResampling, normalize_rms

SHAPE = (200, 260)
STARS = [(x, y, 4000.0 + 900.0 * ((i * 7) % 11)) for i, (x, y) in enumerate(
    (x, y) for y in range(34, 170, 36) for x in range(34, 230, 36))]


def star_field():
    yy, xx = np.indices(SHAPE)
    field = np.zeros(SHAPE)
    for x, y, flux in STARS:
        field += flux / (2 * np.pi * 1.5 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    return field


def write(path, data, **cards):
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), fits.Header(cards)).writeto(path)
    return path


class StackingCoreTest(unittest.TestCase):
    def test_quantized_darks_give_lower_master_noise_than_median(self):
        rng = np.random.default_rng(5)
        truth = 800 + rng.normal(0, 6, (64, 64))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(21):
                frame = np.round((truth + rng.normal(0, 18, truth.shape)) / 16) * 16
                if i == 3:
                    frame[10, 10] += 4000  # cosmic ray
                paths.append(write(Path(tmp) / f"d{i}.fits", frame))
            master = combine_frames(paths, "dark", lambda _: None, target_memory_mb=1)
            median = np.median(np.stack([fits.getdata(p) for p in paths]), axis=0)
        self.assertLess(np.std(master - truth), 0.85 * np.std(median - truth))
        self.assertLess(abs(master[10, 10] - truth[10, 10]), 30)
        self.assertGreater(len(np.unique(master)), 10 * len(np.unique(median)) // 10)

    def test_offsets_and_transparency_are_normalized_and_weights_favor_low_noise(self):
        rng = np.random.default_rng(9)
        stars = star_field()
        specs = [(1000, 1.0, 5.0), (1600, 0.6, 5.0), (700, 1.25, 5.0), (1200, 0.9, 20.0), (900, 0.8, 5.0)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(Path(tmp) / f"a{i}.fits", sky + t * stars + rng.normal(0, s, SHAPE))
                     for i, (sky, t, s) in enumerate(specs)]
            norm = compute_stack_normalization(paths)
            for (sky, t, s), entry in zip(specs, norm):
                self.assertAlmostEqual(entry["scale"], 1.0 / t, delta=0.02 / t)
                # The normalized sky lands on the reference's sky level.
                self.assertAlmostEqual(entry["scale"] * sky + entry["background_offset"], 1000, delta=3.0)
            self.assertLess(norm[3]["stack_weight"], 0.15 * norm[0]["stack_weight"])
            stack, rms = _blockwise_stack_and_rms(paths, lambda _: None, target_memory_mb=1,
                                                  stack_method="winsorized", normalization=norm)
            raw_stack, raw_rms = _blockwise_stack_and_rms(paths, lambda _: None, target_memory_mb=1)
            # Over the open-file limit, frames are reopened per block: same result.
            messages = []
            with mock.patch("neon_photometry.preprocessing._open_file_limit", return_value=4):
                reopened, reopened_rms = _blockwise_stack_and_rms(paths, messages.append, target_memory_mb=1)
            np.testing.assert_array_equal(reopened, raw_stack)
            np.testing.assert_array_equal(reopened_rms, raw_rms)
            self.assertTrue(any("open-file limit" in m for m in messages))
        truth = 1000 + stars
        x, y = 34 + 36, 34 + 36
        self.assertLess(np.abs(stack - truth)[y - 3:y + 4, x - 3:x + 4].max(), 0.03 * stars[y, x] + 15)
        self.assertLess(rms[y, x], 0.5 * raw_rms[y, x])

    def test_bias_corrected_flats_remove_pedestal(self):
        rng = np.random.default_rng(2)
        yy, xx = np.indices((48, 64))
        response = 1 + 0.2 * xx / 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards = dict(EXPTIME=0.01, GAIN=100, OFFSET=50)
            flats = [write(root / f"f{i}.fits", 6000 + 8000 * response + rng.normal(0, 5, response.shape), **cards)
                     for i in range(5)]
            bias = np.full(response.shape, 6000.0, dtype=np.float32)
            meta, raw_meta = {}, {}
            flat = create_master_flat(flats, np.zeros_like(bias), lambda _: None, provenance=meta,
                                      master_bias=bias, bias_header=fits.Header(dict(GAIN=100, OFFSET=50)))
            raw = create_master_flat(flats, np.zeros_like(bias), lambda _: None, provenance=raw_meta)
        expected = response / np.median(response)
        self.assertLess(np.abs(flat - expected).max(), 0.01)
        self.assertGreater(np.abs(raw - expected).max(), 0.03)
        self.assertEqual(meta["FLATDSRC"], "BIAS")
        self.assertEqual(raw_meta["FLATDSRC"], "NONE")

    def test_bad_pixel_mask_and_cosmetic_correction(self):
        rng = np.random.default_rng(3)
        yy, xx = np.indices((96, 128))
        dark = 100 + rng.normal(0, 3, xx.shape)
        dark[20, 30] += 2000
        flat = (1 - 0.3 * ((xx - 64) ** 2 + (yy - 48) ** 2) / 8000).astype(np.float32)
        flat[(xx - 90) ** 2 + (yy - 60) ** 2 < 64] *= 0.85  # dust donut: not bad
        flat[70, 40] = 0.1
        mask = build_bad_pixel_mask(dark, [flat])
        self.assertTrue(mask[20, 30] & 1 and mask[70, 40] & 2)
        self.assertEqual(int(np.count_nonzero(mask)), 2)
        image = np.full(xx.shape, 500.0, dtype=np.float32)
        image[20, 30] = 9000
        fixed, count = cosmetic_correct(image, mask)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(float(fixed[20, 30]), 500.0)
        shifted = FrameAlignment(shift_x=10, shift_y=5)
        self.assertGreater(bad_pixels_in_aperture(mask, 40, 25, 3, alignment=shifted), 0)
        self.assertEqual(bad_pixels_in_aperture(mask, 100, 25, 3, alignment=shifted), 0)

    def test_noise_model_skips_cubic_and_cloud_folders_are_detected(self):
        data = np.ones((64, 64), dtype=np.float32)
        with self.assertRaises(UnsupportedResampling):
            normalize_rms(data, data, [fits.Header({"ALNVER": 3, "ALNINTP": "cubic"})] * 4)
        self.assertEqual(cloud_sync_folder(Path("C:/Users/x/Dropbox (Personal)/out")), "Dropbox")


if __name__ == "__main__":
    unittest.main()
