"""Hα in the DSO workflow: filter names, continuum-subtracted line, HaRGB combine and the colour viewer."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from neon_photometry.imaging import (
    HA_FILTER,
    color_mode,
    complete_rgb_channels,
    hydrogen_alpha_line,
    infer_filter_name,
    normalize_filter_name,
    write_lrgb_preview,
)
from neon_photometry.preprocessing import resolve_stack_options
from neon_photometry.stretch import preview_payload, render_artistic

SHAPE = (256, 384)
T_R, T_HA = 60.0, 180.0           # Hα exposed 3x longer
STAR_RATIO = 0.2                  # Hα / R star flux (bandwidth x exposure)
LINE_R = 40.0                     # filament line ADU per R exposure


def field(seed=11):
    """R, G, B, L and Hα stacks: a star grid plus an Hα filament seen in R, L and Hα."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    stars = np.zeros(SHAPE)
    positions = [(x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)) for x in range(30, 360, 40) for y in range(30, 230, 40)]
    for x, y in positions:
        flux = rng.uniform(20000, 60000)
        stars += flux / (2 * np.pi * 1.5 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    filament = np.exp(-(((yy - 128) - 0.3 * (xx - 192)) / 4.0) ** 2)
    gradient = 15.0 * xx / SHAPE[1]
    noise = lambda: rng.normal(0, 2.0, SHAPE)
    r = 900 + gradient + 0.9 * stars + LINE_R * filament + noise()
    g = 1200 + 2 * gradient + 1.0 * stars + noise()
    b = 700 + gradient + 0.8 * stars + noise()
    l = 3000 + 3 * gradient + 2.7 * stars + LINE_R * filament + noise()
    ha = 150 + 0.3 * gradient + STAR_RATIO * 0.9 * stars + (T_HA / T_R) * LINE_R * filament + noise()
    channels = {"R": r, "G": g, "B": b, "L": l, HA_FILTER: ha}
    return {key: value.astype(np.float32) for key, value in channels.items()}, filament, positions


def wcs_header(shape=SHAPE):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [330, 12]
    w.wcs.cdelt = [-0.0005, 0.0005]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class FilterNameTest(unittest.TestCase):
    def test_halpha_spellings_map_to_one_filter(self):
        for value in ("Ha", "HA", "H-alpha", "Halpha", "H_Alpha", "Ha 7nm", "Ha6.5nm", "H-Alpha 3nm", "Hα",
                      "Hydrogen Alpha"):
            self.assertEqual(normalize_filter_name(value), HA_FILTER, value)
        self.assertEqual(normalize_filter_name("H"), "H")  # infrared H band, not Hα
        self.assertEqual(normalize_filter_name("Red"), "R")
        self.assertEqual(infer_filter_name(Path("lights") / "Ha" / "light_001.fits"), HA_FILTER)
        self.assertEqual(infer_filter_name(Path("x.fits"), fits.Header({"FILTER": "Ha 7nm"})), HA_FILTER)

    def test_strength_option(self):
        self.assertEqual(resolve_stack_options({}, "dso")["ha_strength"], 1.0)
        self.assertEqual(resolve_stack_options({"ha_strength": "2.5"}, "dso")["ha_strength"], 2.5)
        for bad in (-1, 9, "lots"):
            with self.assertRaises(ValueError):
                resolve_stack_options({"ha_strength": bad}, "dso")


class HalphaCombineTest(unittest.TestCase):
    def setUp(self):
        self.channels, self.filament, self.positions = field()
        self.exposures = {"R": T_R, "G": T_R, "B": T_R, "L": T_R, HA_FILTER: T_HA}

    def test_line_is_continuum_subtracted_and_in_red_units(self):
        blend = hydrogen_alpha_line(self.channels, self.exposures, "R")
        self.assertEqual(blend["continuum"], "R")
        self.assertGreaterEqual(blend["matched_stars"], 20)
        self.assertAlmostEqual(blend["continuum_ratio"], STAR_RATIO, delta=0.02)
        self.assertAlmostEqual(blend["red_scale"], T_R / T_HA)
        self.assertAlmostEqual(blend["luminance_scale"], 1.0)
        line = blend["line"]
        on = self.filament > 0.95
        self.assertAlmostEqual(float(np.median(line[on])), LINE_R, delta=0.15 * LINE_R)
        # Stars are continuum: almost nothing of them is left in the line image.
        peaks = [float(np.max(np.abs(line[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3])))
                 for x, y in self.positions if not np.any(self.filament[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7] > 0.05)]
        star_peak_r = 0.9 * 20000 / (2 * np.pi * 1.5 ** 2)
        self.assertLess(float(np.median(peaks)), 0.05 * star_peak_r)
        sky = line[self.filament < 1e-3]
        self.assertLess(abs(float(np.median(sky))), 1.0)

    def test_hargb_preview_brightens_red_on_the_filament_only(self):
        blend = hydrogen_alpha_line(self.channels, self.exposures, "R")
        rgb_only = {key: self.channels[key] for key in ("R", "G", "B")}
        with tempfile.TemporaryDirectory() as tmp:
            plain, _ = write_lrgb_preview(rgb_only, Path(tmp) / "plain.png")
            boosted, cube = write_lrgb_preview({**rgb_only, HA_FILTER: self.channels[HA_FILTER]}, Path(tmp) / "ha.png",
                                               ha=blend, ha_strength=2.0)
            plain, boosted = (np.asarray(Image.open(path), dtype=float) for path in (plain, boosted))
        on = self.filament > 0.95
        self.assertGreater(boosted[..., 0][on].mean(), plain[..., 0][on].mean() + 20)
        self.assertLess(abs(boosted[..., 1][on].mean() - plain[..., 1][on].mean()), 1.0)
        sky = self.filament < 1e-3
        self.assertLess(abs(boosted[..., 0][sky].mean() - plain[..., 0][sky].mean()), 2.0)  # background stays neutral
        self.assertEqual(cube.shape[0], 3)

    def test_halpha_becomes_red_without_r_or_l(self):
        channels = {key: self.channels[key] for key in ("G", "B", HA_FILTER)}
        completed, note = complete_rgb_channels(channels, "synthetic")
        self.assertEqual(color_mode(note), "ha_red")
        red = completed["R"]
        sky = red[self.filament < 1e-3]
        sky_noise = 1.4826 * float(np.median(np.abs(sky - np.median(sky))))
        self.assertGreater(float(np.median(red[self.filament > 0.95])), 10 * sky_noise)
        # With L present the synthetic red is used and Hα is blended into it instead.
        _, note = complete_rgb_channels({key: self.channels[key] for key in ("L", "G", "B", HA_FILTER)}, "synthetic")
        self.assertEqual(color_mode(note), "synthetic_r")
        self.assertEqual(color_mode(complete_rgb_channels(self.channels)[1]), "true")

    def test_viewer_payload_and_export_apply_the_strength(self):
        blend = hydrogen_alpha_line(self.channels, self.exposures, "R")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cube = np.stack([self.channels[c] for c in ("R", "G", "B")])
            fits.writeto(root / "rgb_linear.fits", cube, wcs_header())
            fits.writeto(root / "l_stack.fits", self.channels["L"], wcs_header())
            header = wcs_header()
            header["HASTREN"] = 1.5
            header["HALSCAL"] = 1.0
            fits.writeto(root / "ha_line.fits", blend["line"], header)
            preview = str(root / "lrgb_preview.png")
            payload = preview_payload(preview)
            self.assertIn("ha", payload)
            self.assertEqual(payload["ha_strength"], 1.5)
            settings = {"path": preview, "black": 850.0, "white": 1100.0, "gamma": 1.0, "gains": [1, 1, 1]}
            reds = []
            for strength in (0, 3):
                result = render_artistic({**settings, "ha": strength})
                with Image.open(result["png"]) as image:
                    reds.append(np.flipud(np.asarray(image, dtype=float)[..., 0]))
            on = self.filament > 0.95
            self.assertGreater(reds[1][on].mean(), reds[0][on].mean() + 50)
            with self.assertRaises(ValueError):
                render_artistic({**settings, "ha": 9})
            # A rebuilt line image changes the payload version so the browser reloads it.
            (root / "ha_line.fits").unlink()
            reloaded = preview_payload(preview, payload["version"])
            self.assertNotIn("unchanged", reloaded)
            self.assertNotIn("ha", reloaded)


if __name__ == "__main__":
    unittest.main()
