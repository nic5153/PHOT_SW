"""Progress color previews when the R channel has not been captured yet."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from neon_photometry.imaging import color_mode, complete_rgb_channels, flatten_background, write_lrgb_preview


def field(shape=(256, 384), seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    red_nebula = 400.0 * np.exp(-(((xx - 190) / 40.0) ** 2 + ((yy - 128) / 30.0) ** 2))
    gradient = 30.0 * xx / shape[1] + 10.0 * yy / shape[0]
    noise = lambda: rng.normal(0, 2.0, shape)
    r = 1000 + red_nebula + 2 * gradient + noise()
    g = 1500 + 0.15 * red_nebula + 5 * gradient + noise()
    b = 800 + 0.10 * red_nebula + 1 * gradient + noise()
    # Luminance passes roughly R + G + B; sky levels are not additive in practice.
    l = 5000 + (r - 1000) + (g - 1500) + (b - 800) + noise()
    return {"L": l, "R": r, "G": g, "B": b}, red_nebula


class ColorFallbackTest(unittest.TestCase):
    def test_flatten_background_removes_gradient_but_keeps_nebula(self):
        channels, nebula = field()
        flat = flatten_background(channels["G"])
        sky = flat[:, :60]
        self.assertLess(abs(float(np.median(sky))), 2.0)
        self.assertLess(abs(float(np.median(flat[:, -60:]) - np.median(sky))), 2.0)  # gradient gone
        self.assertGreater(float(flat[128, 190]), 0.1 * 400 * 0.5)  # nebula survives

    def test_synthetic_red_recovers_red_emission(self):
        channels, nebula = field()
        lgb = {key: channels[key] for key in ("L", "G", "B")}
        completed, note = complete_rgb_channels(lgb, "synthetic")
        self.assertIn("SYNTHETIC", note)
        self.assertNotIn("R", lgb)  # input untouched
        synthetic = completed["R"]
        self.assertGreater(float(synthetic[128, 190]), 0.6 * 400)  # nebula is red
        self.assertLess(float(np.median(synthetic[:, :40])), 12.0)  # sky within ~3 sigma of zero (noise clipped at 0)
        self.assertGreaterEqual(float(np.min(synthetic)), 0.0)

    def test_synthetic_green_when_g_is_missing(self):
        # Frames recorded as "G" that were really red, swapped to R: L, R and B but no G.
        channels, nebula = field()
        lrb = {key: channels[key] for key in ("L", "R", "B")}
        completed, note = complete_rgb_channels(lrb, "synthetic")
        self.assertTrue(note.startswith("SYNTHETIC green = L - R - B"))
        self.assertEqual(color_mode(note), "synthetic_g")
        self.assertIs(completed["R"], lrb["R"])  # the real channels pass through
        green = completed["G"]
        self.assertGreater(float(green[128, 190]), 0.6 * 0.15 * 400)  # the nebula's green share
        self.assertLess(float(green[128, 190]), 2.0 * 0.15 * 400)  # ... not its red
        self.assertLess(float(np.median(green[:, :40])), 12.0)
        self.assertGreaterEqual(float(np.min(green)), 0.0)
        # Two channels missing cannot come from L alone.
        _, note = complete_rgb_channels({"L": channels["L"], "R": channels["R"]}, "synthetic")
        self.assertIsNone(note)

    def test_bicolor_without_luminance_and_true_color_passthrough(self):
        channels, _ = field()
        completed, note = complete_rgb_channels({"G": channels["G"], "B": channels["B"]}, "synthetic")
        self.assertIn("BICOLOR", note)
        self.assertEqual(set(completed), {"R", "G", "B"})
        same, note = complete_rgb_channels(channels)
        self.assertIs(same, channels)
        self.assertIn("true color", note)
        untouched, note = complete_rgb_channels({"G": channels["G"], "B": channels["B"]}, "none")
        self.assertIsNone(note)
        with self.assertRaises(ValueError):
            complete_rgb_channels(channels, "made-up")

    def test_preview_sky_is_neutral_and_partial_coverage_is_black(self):
        channels, _ = field()
        channels = {key: value.astype(np.float32) for key, value in channels.items()}
        channels["B"][:, :20] = np.nan  # another night's footprint
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = write_lrgb_preview(channels, Path(tmp) / "p.png")
            image = np.asarray(Image.open(path), dtype=float)
        sky = image[10:60, 40:120].reshape(-1, 3).mean(axis=0)
        self.assertLess(float(np.ptp(sky)), 25.0)  # near grey; the old per-channel percentile stretch tinted it strongly
        self.assertEqual(float(image[:, :20].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
