"""Signature watermark: artwork, placement, raster exports, SVG export and the viewer preview."""
import base64
import io
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from neon_photometry import watermark as wm
from neon_photometry.stretch import render_artistic
from neon_photometry.watermark import (
    apply_watermark, placement, watermark_artwork, watermark_layer, watermark_options, watermark_preview, write_svg,
)

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}href"


def solved_header(shape):
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [35.0, 57.1]
    w.wcs.cdelt = [-0.0003, 0.0003]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w.to_header()


class OptionsTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertIsNone(watermark_options(None))
        self.assertIsNone(watermark_options(False))
        options = watermark_options(True)
        self.assertEqual(options["emblem"], "coyote")
        self.assertEqual(options["corner"], "bottom-right")
        self.assertEqual(watermark_options({"name": "  Coyote   Sky  "})["name"], "Coyote Sky")
        year = wm.date.today().year
        self.assertEqual(watermark_options({"credit": "A. Observer"})["credit_line"], f"© {year} A. Observer")
        self.assertEqual(watermark_options({"credit": "A. Observer", "show_credit": False})["credit_line"], "")
        self.assertEqual(watermark_options({"credit": ""})["credit_line"], "")
        for bad in ({"corner": "middle"}, {"font": "comic"}, {"emblem": "wolf"}, {"size": 20}, {"size": "big"},
                    {"opacity": 0}, {"name": "x" * 41}, {"show_credit": "yes"},
                    {"name": "", "subtitle": "", "credit": "", "emblem": "none"}, "on"):
            with self.assertRaises(ValueError, msg=bad):
                watermark_options(bad)

    def test_missing_typeface_falls_back_to_stix(self):
        wm.font_file.cache_clear()
        wm.watermark_artwork.cache_clear()
        try:
            with mock.patch.dict(wm.FONTS, {"perpetua": ("Perpetua Titling Light", ("NoSuchFont.ttf",))}):
                path, label = wm.font_file("perpetua")
                self.assertTrue(path.endswith("STIXGeneral.ttf"))
                self.assertIn("instead of Perpetua Titling Light", label)
        finally:
            wm.font_file.cache_clear()
            wm.watermark_artwork.cache_clear()

    def test_characters_missing_from_the_typeface_come_from_stix(self):
        wm.font_file.cache_clear()
        try:
            with mock.patch.dict(wm.FONTS, {"garamond": ("Computer Modern", ("cmr10.ttf",))}):
                path, _ = wm.font_file("garamond")
                self.assertTrue(path.endswith("cmr10.ttf"))
                self.assertFalse(wm._has_glyph(path, "·"))
                with warnings.catch_warnings():
                    warnings.simplefilter("error")          # no "glyph missing" warning from matplotlib
                    shapes, _ = wm._set_line("N·M", path, 1.0, 0.3, 0.0, 0.0)
                self.assertEqual(len(shapes), 3)
                dot = wm._flatten(shapes[1][1][0])[0]
                self.assertLess(float(np.ptp(dot[:, 0])), 0.3)   # a small dot, not a placeholder box
        finally:
            wm.font_file.cache_clear()


class ArtworkTest(unittest.TestCase):
    def test_coyote_lockup_is_vector_artwork(self):
        art = watermark_artwork("COYOTE SKY", "ASTROPHOTOGRAPHY", "coyote", "classic")
        kinds = [shape[0] for shape in art["shapes"]]
        self.assertEqual(kinds.count("stroke"), 1)              # the coyote's outline
        self.assertGreater(kinds.count("fill"), 20)             # pen strokes, stars, nose, glyphs, rule
        self.assertGreater(art["width"], art["height"])         # a horizontal lockup
        text_only = watermark_artwork("COYOTE SKY", "ASTROPHOTOGRAPHY", "none", "classic")
        self.assertLess(text_only["width"], art["width"])
        self.assertLess(text_only["height"], art["height"])     # the coyote is taller than the text
        credited = watermark_artwork("COYOTE SKY", "ASTROPHOTOGRAPHY", "none", "classic", "© 2026 A. Observer")
        self.assertGreater(credited["height"], text_only["height"] + 0.4)   # a third, smaller line below
        self.assertAlmostEqual(credited["width"], text_only["width"], delta=0.05)   # centred within the block
        self.assertEqual(len(credited["shapes"]) - len(text_only["shapes"]), len("©2026A.Observer"))

    def test_letter_counters_are_holes(self):
        options = watermark_options({"name": "O", "subtitle": "", "credit": "", "emblem": "none", "font": "classic"})
        _, alpha = watermark_layer(options, 120)
        art = wm.watermark_artwork("O", "", "none", "classic")
        x0, y0, x1, y1 = wm._bounds(art["shapes"])
        row, column = int((y0 + y1) / 2 * 120), int((x0 + x1) / 2 * 120)
        coverage = wm._draw_mask(art, 120)
        self.assertLess(coverage[row, column], 0.05)                       # inside the O is empty
        self.assertGreater(coverage[row, :column].max(), 0.9)               # its left stroke is drawn
        self.assertGreater(coverage[row, column:].max(), 0.9)               # and its right one
        centre = (row, column)
        self.assertGreater(alpha[centre], 0.0)                  # the halo still reaches in


class RasterTest(unittest.TestCase):
    def test_watermark_lands_in_the_chosen_corner_only(self):
        for corner in ("bottom-right", "top-left"):
            image = np.zeros((600, 900, 3), np.float32)
            options = watermark_options({"corner": corner, "font": "classic"})
            place = apply_watermark(image, options)
            touched = np.argwhere(image.max(axis=-1) > 0.5)
            self.assertGreater(len(touched), 200)
            (top, left), (bottom, right) = touched.min(axis=0), touched.max(axis=0)
            if corner == "bottom-right":
                self.assertGreater(left, 450)
                self.assertGreater(top, 400)
                self.assertGreaterEqual(900 - right, 0.9 * place["cap"] * (wm.MARGIN - 0.1))
            else:
                self.assertLess(right, 450)
                self.assertLess(bottom, 200)
            self.assertEqual(float(np.ptp(image[..., 0] - image[..., 2])), 0.0)    # white, not tinted

    def test_halo_darkens_bright_backgrounds_and_mono_images_work(self):
        image = np.full((400, 700), 0.9, np.float32)
        apply_watermark(image, watermark_options({"font": "classic", "emblem": "star"}))
        self.assertLess(float(image.min()), 0.7)                # dark halo around the white letters
        self.assertAlmostEqual(float(image[:50, :50].mean()), 0.9, places=6)

    def test_too_large_watermark_is_shrunk_to_fit(self):
        options = watermark_options({"size": 8, "font": "classic"})
        place = placement(options, 300, 300)
        self.assertLess(place["width"], 300)
        self.assertGreaterEqual(place["left"], 0)
        apply_watermark(np.zeros((300, 300, 3), np.float32), options)

    def test_preview_matches_the_export_artwork(self):
        options = watermark_options({"font": "classic"})
        preview = watermark_preview({"watermark": options})
        art = watermark_artwork(options["name"], options["subtitle"], options["emblem"], options["font"])
        self.assertAlmostEqual(preview["width"], art["width"])
        self.assertAlmostEqual(preview["inset"], wm.MARGIN - wm.PAD)
        rgba = np.asarray(Image.open(io.BytesIO(base64.b64decode(preview["image"].split(",", 1)[1]))))
        self.assertEqual(rgba.shape[-1], 4)
        self.assertEqual(rgba.shape[1], int(np.ceil(art["width"] * preview["cap"])))
        _, alpha = watermark_layer(options, preview["cap"])
        np.testing.assert_allclose(rgba[..., 3] / 255, alpha, atol=1 / 255 + 1e-6)


class ExportTest(unittest.TestCase):
    def test_png_tiff_and_svg_exports_carry_the_watermark(self):
        shape = (160, 240)
        rng = np.random.default_rng(5)
        cube = (np.stack([np.full(shape, 100.0)] * 3) + rng.normal(0, 1, (3, *shape))).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            fits.writeto(Path(tmp) / "rgb_linear.fits", cube, solved_header(shape))
            settings = {"path": str(Path(tmp) / "lrgb_preview.png"), "function": "linear", "black": 0, "white": 1000}
            plain = render_artistic(settings)
            self.assertIsNone(plain["watermark"])
            self.assertIsNone(plain["copyright"])
            with Image.open(plain["file"]) as image:
                self.assertNotIn("Copyright", image.info)
            marked = render_artistic({**settings, "watermark": {"font": "classic", "size": 5}})
            self.assertIn("STIX", marked["watermark"]["font"])
            with Image.open(plain["file"]) as a, Image.open(marked["file"]) as b:
                before, after = np.asarray(a, float), np.asarray(b, float)
            changed = np.argwhere(np.abs(after - before).max(axis=-1) > 30)
            self.assertGreater(len(changed), 50)
            self.assertGreater(changed[:, 0].min(), shape[0] / 2)        # bottom half
            self.assertGreater(changed[:, 1].min(), shape[1] / 4)
            year = wm.date.today().year
            self.assertEqual(marked["copyright"], f"© {year} Nicholas M.")   # the default credit
            with Image.open(marked["file"]) as image:
                self.assertEqual(image.info["Author"], "Nicholas M.")
                self.assertEqual(image.info["Copyright"], f"© {year} Nicholas M.")
            details_only = render_artistic({**settings, "copyright": "A. Observer"})   # no visible watermark
            with Image.open(details_only["file"]) as image:
                self.assertEqual(image.info["Author"], "A. Observer")
                np.testing.assert_array_equal(np.asarray(image, float), before)
            tiff = render_artistic({**settings, "format": "tiff16", "watermark": {"font": "classic", "size": 5},
                                    "copyright": "Jörg Åström"})
            self.assertTrue(tiff["file"].endswith(".tif"))
            with Image.open(tiff["file"]) as image:
                self.assertEqual(image.tag_v2[315], "Jorg Astrom")                         # Artist, 7-bit ASCII
                self.assertEqual(image.tag_v2[33432], f"Copyright {year} Jorg Astrom")
                self.assertEqual(image.size, (shape[1], shape[0]))
            svg = render_artistic({**settings, "format": "svg", "watermark": {"font": "classic", "size": 5}})
            self.assertTrue(svg["file"].endswith(".svg"))
            root = ElementTree.parse(svg["file"]).getroot()
            dc = "{http://purl.org/dc/elements/1.1/}"
            self.assertEqual(root.find(f".//{dc}creator//{dc}title").text, "Nicholas M.")
            self.assertEqual(root.find(f".//{dc}rights//{dc}title").text, f"© {year} Nicholas M.")
            self.assertEqual((root.get("width"), root.get("height")), ("240", "160"))
            photo = root.find(f"{SVG}image")
            embedded = Image.open(io.BytesIO(base64.b64decode(photo.get(XLINK).split(",", 1)[1])))
            np.testing.assert_allclose(np.asarray(embedded, float), before, atol=1)   # photo untouched (PNG truncates)
            paths = root.findall(f".//{SVG}path")
            self.assertGreater(len(paths), 20)
            self.assertTrue(any(p.get("stroke") for p in paths))         # coyote outline stays a vector stroke
            self.assertIsNotNone(root.find(f".//{SVG}filter"))
            self.assertEqual(root.find(f"{SVG}title").text, "COYOTE SKY ASTROPHOTOGRAPHY")
            with self.assertRaises(ValueError):
                render_artistic({**settings, "format": "jpeg"})
            with self.assertRaises(ValueError):
                render_artistic({**settings, "watermark": {"corner": "centre"}})

    def test_svg_without_watermark_is_just_the_photo(self):
        image = np.linspace(0, 1, 30 * 40 * 3, dtype=np.float32).reshape(30, 40, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_svg(Path(tmp) / "plain.svg", image, None)
            root = ElementTree.parse(path).getroot()
            self.assertEqual(root.findall(f".//{SVG}path"), [])
            embedded = np.asarray(Image.open(io.BytesIO(base64.b64decode(
                root.find(f"{SVG}image").get(XLINK).split(",", 1)[1]))))
            np.testing.assert_array_equal(embedded, np.uint8(np.round(image * 255)))


if __name__ == "__main__":
    unittest.main()
