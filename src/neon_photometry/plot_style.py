"""Readable raster plot typography using locally installed fonts only."""
from functools import lru_cache
from pathlib import Path
import os
from PIL import ImageDraw, ImageFont


@lru_cache(maxsize=12)
def plot_font(size=24, bold=False):
    windows = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for name in (str(windows / ('segoeuib.ttf' if bold else 'segoeui.ttf')),
                 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def plot_draw(canvas, size=24):
    draw = ImageDraw.Draw(canvas)
    draw.font = plot_font(size)
    return draw
