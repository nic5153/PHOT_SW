"""Signature watermark for finished DSO images: a line-art coyote howling at a star, with a name.

The mark is drawn only into exported images (PNG, 16-bit TIFF, SVG), never
into FITS data. It is built once as vector artwork in units of the name's
letter height:

- the coyote is an original line drawing (a smooth outline stroke plus a few
  tapered pen strokes), sitting on a faint desert horizon and howling at a
  four-point star;
- the name and an optional second line are set in letter-spaced capitals from
  a classic typeface, with a hairline rule between them; their glyph outlines
  come from the font file itself, so they are vector shapes too.

PNG and TIFF exports rasterise that artwork at the image's resolution, so it
is sharp at 100%. The SVG export embeds the full-resolution photo losslessly
and keeps the artwork as vector paths, so the watermark stays sharp at any
zoom. A soft dark halo keeps it readable over bright nebulosity as well as
dark sky. The browser preview draws the same artwork (watermark_preview), so
what the viewer shows is what is saved.
"""
from __future__ import annotations

import base64
import io
import math
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

WATERMARK_DEFAULTS = {
    "name": "COYOTE SKY", "subtitle": "ASTROPHOTOGRAPHY", "credit": "Nicholas M.", "show_credit": True,
    "emblem": "coyote", "font": "perpetua", "corner": "bottom-right", "size": 2.2, "opacity": 0.85,
}
SOFTWARE = "NEON Photometry"
EMBLEMS = ("coyote", "star", "none")
CORNERS = ("bottom-right", "bottom-left", "top-right", "top-left")
# key: (label, font files tried in order). Every typeface falls back to STIX
# (shipped with matplotlib), so a watermark can always be drawn.
FONTS = {
    "perpetua": ("Perpetua Titling Light", ("PERTILI.TTF",)),
    "castellar": ("Castellar", ("CASTELAR.TTF",)),
    "copperplate": ("Copperplate Gothic Light", ("COPRGTL.TTF",)),
    "garamond": ("Garamond", ("GARA.TTF",)),
    "classic": ("Classic serif (STIX)", ("STIXGeneral.ttf",)),
}
FALLBACK_FONT = "STIXGeneral.ttf"
SIZE_RANGE = (0.5, 8.0)        # name letter height, % of the image's short side
OPACITY_RANGE = (0.1, 1.0)
MAX_LINE = 40

# Layout, in name letter heights.
EMBLEM_HEIGHT = 3.3            # coyote drawing incl. its star
COYOTE_BOX = 106.0             # the coyote is drawn in a 100-unit box (stars reach above it)
EMBLEM_GAP = 0.55              # emblem to text
NAME_TRACKING = 0.28
SUBTITLE_SIZE = 0.42
SUBTITLE_TRACKING = 0.62
RULE_BELOW = 0.42              # hairline rule below the name baseline
RULE_WEIGHT = 0.035
SUBTITLE_BELOW_RULE = 0.95
CREDIT_SIZE = 0.30             # copyright line
CREDIT_TRACKING = 0.30
CREDIT_BELOW = 0.80            # its baseline below the second line's
CREDIT_BELOW_RULE = 0.75       # ... or below the rule when there is no second line
OUTLINE_WEIGHT = 0.055         # coyote outline stroke
DETAIL_WEIGHT = 0.065          # tapered pen strokes (widest point)
PAD = 0.6                      # room around the artwork for the halo
MARGIN = 1.0                   # artwork to image edge
HALO_SIGMA = 0.12
HALO_GAIN = 2.0
HALO_STRENGTH = 0.55
SUPERSAMPLE = 4
MIN_STROKE_PX = 1.0
PREVIEW_CAP = 40               # letter height of the browser preview artwork, pixels
CURVE_STEPS = 16

# ---------------------------------------------------------------- the coyote
# Points (x, y, sharp) in a 100-unit box, y down, ground at y = 100. Runs
# between sharp points are smooth Catmull-Rom curves. The head is laid out in
# its own frame: a along the muzzle (raised 58 degrees), b across it toward
# the throat.
_HEAD_CENTRE = (57.0, 23.0)
_HEAD_ANGLE = math.radians(58.0)
_ALONG = (math.cos(_HEAD_ANGLE), -math.sin(_HEAD_ANGLE))
_ACROSS = (math.sin(_HEAD_ANGLE), math.cos(_HEAD_ANGLE))


def _head(a: float, b: float, sharp: int = 0) -> tuple[float, float, int]:
    return (_HEAD_CENTRE[0] + a * _ALONG[0] + b * _ACROSS[0],
            _HEAD_CENTRE[1] + a * _ALONG[1] + b * _ACROSS[1], sharp)


COYOTE_OUTLINE = (
    _head(20.0, -2.2, 1), _head(21.0, 0.6), _head(8.0, 2.6, 1),          # nose, upper jaw, mouth corner
    _head(16.0, 6.0, 1), _head(14.5, 7.8), _head(7.0, 8.6), _head(0.0, 9.0),   # lower jaw, chin, throat
    (66.0, 34.0, 0), (68.2, 42.0, 0), (68.5, 51.0, 0), (66.0, 59.0, 0),   # neck ruff, chest
    (63.6, 68.0, 0), (63.0, 85.0, 0), (63.3, 95.5, 0), (67.8, 98.3, 0), (67.8, 100.0, 1),   # front leg, paw
    (58.0, 100.0, 1), (57.4, 95.0, 1), (56.0, 97.6, 0), (54.5, 100.0, 1),  # between the paws, hind paw
    (36.0, 100.0, 1), (24.0, 100.0, 0), (12.0, 99.2, 0), (3.5, 95.8, 1),  # tail on the ground
    (10.0, 92.6, 0), (20.0, 91.0, 0), (26.0, 87.5, 0),
    (24.5, 79.0, 0), (26.5, 69.0, 0), (32.0, 60.5, 0), (39.5, 51.0, 0), (45.5, 42.0, 0),   # haunch, back
    (48.6, 35.0, 0), _head(-8.0, 0.0), _head(-6.8, -4.6, 1), _head(5.0, -20.0, 1),   # nape, ear
    _head(5.8, -6.4, 1), _head(8.2, -5.8), _head(13.4, -4.5), _head(20.0, -2.2, 1),  # forehead, muzzle
)
COYOTE_DETAILS = (
    (_head(6.4, -2.9), _head(8.2, -3.2), _head(10.0, -2.7)),                       # closed eye
    (_head(0.8, -7.0), _head(2.4, -11.6), _head(3.7, -16.0)),                      # inner ear
    ((61.4, 69.0, 0), (60.7, 84.0, 0), (60.9, 96.0, 0)),                           # far front leg
    ((56.5, 62.0, 0), (51.8, 69.0, 0), (49.4, 79.0, 0), (49.4, 89.0, 0), (51.0, 96.5, 0)),   # haunch
    ((29.0, 95.6, 0), (18.0, 95.7, 0), (8.5, 95.4, 0)),                            # tail
)
COYOTE_NOSE = (_head(20.4, -0.7)[:2], 1.1)
COYOTE_STARS = (((101.0, 4.0), 9.0), ((88.0, 21.0), 2.4), ((110.0, 27.0), 1.5))   # (centre, radius)
COYOTE_GROUND = (-6.0, 96.0, 100.8, 2.2)    # x from, x to, y, sag at the ends
COYOTE_WIDTH = 112.0


# ------------------------------------------------------------- vector shapes
# A shape is ("fill", contours) painted with the even-odd rule, or
# ("stroke", segments, width, closed) with round caps and joins. Contours and
# segments are lists of path commands: ("M", p) ("L", p) ("Q", c, p)
# ("C", c1, c2, p) ("Z",), points in letter heights, y down.

def _catmull_bezier(points: list[tuple[float, float]]) -> list[tuple]:
    """Cubic Bezier commands through ``points`` (uniform Catmull-Rom, ends clamped)."""
    p = [points[0], *points, points[-1]]
    commands = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = (np.asarray(q, float) for q in p[i - 1:i + 3])
        commands.append(("C", tuple(p1 + (p2 - p0) / 6), tuple(p2 - (p3 - p1) / 6), tuple(p2)))
    return commands


def _smooth_path(spec, transform) -> list[tuple]:
    """Path commands for (x, y, sharp) points: smooth runs broken at sharp points."""
    points = [transform(x, y) for x, y, _ in spec]
    commands, run = [("M", points[0])], [points[0]]
    for point, (_, _, sharp) in zip(points[1:], spec[1:]):
        run.append(point)
        if sharp:
            commands += _catmull_bezier(run)
            run = [point]
    if len(run) > 1:
        commands += _catmull_bezier(run)
    return commands


def _flatten(commands, steps: int = CURVE_STEPS) -> list[np.ndarray]:
    """Polylines (one per subpath) approximating path commands."""
    lines, current = [], []
    for command in commands:
        kind = command[0]
        if kind == "M":
            if len(current) > 1:
                lines.append(np.asarray(current))
            current = [command[1]]
        elif kind == "L":
            current.append(command[1])
        elif kind == "Z":
            if current:
                current.append(current[0])
        else:
            start = np.asarray(current[-1], float)
            controls = [np.asarray(q, float) for q in command[1:]]
            t = np.linspace(0, 1, steps + 1)[1:, None]
            if kind == "Q":
                c, end = controls
                curve = (1 - t) ** 2 * start + 2 * (1 - t) * t * c + t ** 2 * end
            else:
                c1, c2, end = controls
                curve = (1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * end
            current.extend(map(tuple, curve))
    if len(current) > 1:
        lines.append(np.asarray(current))
    return lines


def _polygon(points) -> list[tuple]:
    points = [tuple(map(float, p)) for p in points]
    return [("M", points[0]), *[("L", p) for p in points[1:]], ("Z",)]


def _tapered(centre: np.ndarray, width: float) -> tuple:
    """Pen stroke along ``centre``: full width in the middle, tapering to points."""
    steps = np.hypot(*np.diff(centre, axis=0).T)
    position = np.r_[0.0, np.cumsum(steps)] / max(float(steps.sum()), 1e-9)
    half = 0.5 * width * np.clip(np.sin(np.pi * position), 0, 1) ** 0.55
    tangent = np.gradient(centre, axis=0)
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    outline = np.r_[centre + normal * half[:, None], (centre - normal * half[:, None])[::-1]]
    return ("fill", [_polygon(outline)])


def _sparkle(cx: float, cy: float, radius: float) -> tuple:
    w = 0.10 * radius
    return ("fill", [_polygon([(cx, cy - radius), (cx + w, cy - w), (cx + radius, cy), (cx + w, cy + w),
                               (cx, cy + radius), (cx - w, cy + w), (cx - radius, cy), (cx - w, cy - w)])])


def _circle(cx: float, cy: float, radius: float) -> tuple:
    k = 0.5522847498 * radius   # cubic Bezier quarter circle
    return ("fill", [[("M", (cx + radius, cy)),
                      ("C", (cx + radius, cy + k), (cx + k, cy + radius), (cx, cy + radius)),
                      ("C", (cx - k, cy + radius), (cx - radius, cy + k), (cx - radius, cy)),
                      ("C", (cx - radius, cy - k), (cx - k, cy - radius), (cx, cy - radius)),
                      ("C", (cx + k, cy - radius), (cx + radius, cy - k), (cx + radius, cy)), ("Z",)]])


def _coyote_shapes(left: float, top: float) -> list[tuple]:
    scale = EMBLEM_HEIGHT / COYOTE_BOX
    to = lambda x, y: (left + x * scale, top + y * scale)  # noqa: E731
    shapes = [("stroke", _smooth_path(COYOTE_OUTLINE, to), OUTLINE_WEIGHT, True)]
    for detail in COYOTE_DETAILS:
        shapes.append(_tapered(_flatten(_smooth_path(detail, to))[0], DETAIL_WEIGHT))
    x0, x1, y, sag = COYOTE_GROUND
    xs = np.linspace(x0, x1, 61)
    ground = np.c_[xs, y + sag * ((xs - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2]
    shapes.append(_tapered(np.asarray([to(x, y) for x, y in ground]), OUTLINE_WEIGHT))
    (nx, ny), nose_radius = COYOTE_NOSE
    shapes.append(_circle(*to(nx, ny), nose_radius * scale))
    for (sx, sy), radius in COYOTE_STARS:
        shapes.append(_sparkle(*to(sx, sy), radius * scale))
    return shapes


# -------------------------------------------------------------------- fonts
def _font_dirs() -> list[Path]:
    import matplotlib
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    home = Path.home()
    # Linux has no Windows/Office typefaces; copy their .ttf files to
    # ~/.local/share/fonts to use them there.
    linux = [home / ".local" / "share" / "fonts", home / ".fonts", Path("/usr/local/share/fonts"), Path("/usr/share/fonts")]
    return [windows, Path("/mnt/c/Windows/Fonts"), *linux, Path(matplotlib.get_data_path()) / "fonts" / "ttf"]


@lru_cache(maxsize=1)
def _font_index() -> dict[str, Path]:
    """Font files by lower-case name, searching subfolders (as Linux font trees use).

    Case is ignored because a Windows font copied to Linux may be renamed
    PERTILI.TTF or pertili.ttf. Earlier folders win.
    """
    index: dict[str, Path] = {}
    for folder in _font_dirs():
        if not folder.is_dir():
            continue
        try:
            paths = sorted(folder.rglob("*"))
        except OSError:  # an unreadable subfolder must not hide every font
            continue
        for path in paths:
            if path.suffix.lower() in {".ttf", ".otf"} and path.is_file():
                index.setdefault(path.name.lower(), path)
    return index


def _find_font(name: str) -> Path | None:
    return _font_index().get(name.lower())


@lru_cache(maxsize=None)
def font_file(key: str) -> tuple[str, str]:
    """(path, label) of a watermark typeface, falling back to STIX when it is not installed."""
    label, names = FONTS[key]
    for name in names:
        found = _find_font(name)
        if found is not None:
            return str(found), label
    fallback = _fallback_path()
    if fallback:
        return fallback, f"{FONTS['classic'][0]} (instead of {label}, which is not installed)"
    raise ValueError("No watermark font found; matplotlib's STIX font is missing")


def _glyph_commands(path, x0: float, baseline: float, scale: float) -> list[list[tuple]]:
    """Contours of a matplotlib text path, placed at (x0, baseline) and flipped to y down."""
    from matplotlib.path import Path as MplPath
    to = lambda v: (x0 + float(v[0]) * scale, baseline - float(v[1]) * scale)  # noqa: E731
    contours, current = [], []
    for vertices, code in path.iter_segments(curves=True, simplify=False):
        pts = vertices.reshape(-1, 2)
        if code == MplPath.MOVETO:
            if current:
                contours.append(current)
            current = [("M", to(pts[0]))]
        elif code == MplPath.LINETO:
            current.append(("L", to(pts[0])))
        elif code == MplPath.CURVE3:
            current.append(("Q", to(pts[0]), to(pts[1])))
        elif code == MplPath.CURVE4:
            current.append(("C", to(pts[0]), to(pts[1]), to(pts[2])))
        elif code == MplPath.CLOSEPOLY:
            current.append(("Z",))
    if current:
        contours.append(current)
    return contours


_EM = 100.0


@lru_cache(maxsize=None)
def _cap_units(font_path: str) -> float:
    """Height of a capital H in a font set at _EM points."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), "H", size=_EM, prop=FontProperties(fname=font_path)).get_extents().height


def _has_glyph(font_path: str, character: str) -> bool:
    from matplotlib.font_manager import get_font
    return get_font(font_path).get_char_index(ord(character)) != 0


@lru_cache(maxsize=None)
def _fallback_path() -> str | None:
    found = _find_font(FALLBACK_FONT)
    return str(found) if found is not None else None


def _set_line(text: str, font_path: str, cap: float, tracking: float, x0: float, baseline: float):
    """Glyph shapes of a letter-spaced line with letter height ``cap``; returns (shapes, width).
    A character the typeface lacks is taken from STIX (matched to the same letter height)
    rather than drawn as the font's empty-box placeholder."""
    from matplotlib.font_manager import FontProperties, get_font
    from matplotlib.ft2font import LoadFlags
    from matplotlib.textpath import TextPath
    fallback = _fallback_path()
    shapes, x = [], x0
    for index, character in enumerate(text):
        path = font_path
        if character.strip() and not _has_glyph(font_path, character):
            path = fallback if fallback and _has_glyph(fallback, character) else None
        if path is None:   # in no font we have: leave a gap
            x += 0.5 * cap + (tracking * cap if index < len(text) - 1 else 0.0)
            continue
        scale = cap / _cap_units(path)
        if character.strip():
            glyph = TextPath((0, 0), character, size=_EM, prop=FontProperties(fname=path))
            contours = _glyph_commands(glyph, x, baseline, scale)
            if contours:
                shapes.append(("fill", contours))
        font = get_font(path)   # matplotlib's shared FT2Font: set its size right before each use
        font.set_size(_EM, 72)
        advance = font.load_char(ord(character), flags=LoadFlags.NO_HINTING).linearHoriAdvance / 65536
        x += advance * scale + (tracking * cap if index < len(text) - 1 else 0.0)
    return shapes, x - x0


# ------------------------------------------------------------------- layout
def watermark_options(raw) -> dict | None:
    """Validated watermark settings, or None when no watermark was asked for."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Watermark settings must be an object")
    options = dict(WATERMARK_DEFAULTS)
    options.update({key: raw[key] for key in WATERMARK_DEFAULTS if raw.get(key) is not None})
    for key in ("name", "subtitle", "credit"):
        text = " ".join(str(options[key]).split())
        if len(text) > MAX_LINE or not text.isprintable():
            raise ValueError(f"Watermark {key} must be at most {MAX_LINE} printable characters")
        options[key] = text
    if not isinstance(options["show_credit"], bool):
        raise ValueError("Watermark show_credit must be true or false")
    options["credit_line"] = copyright_text(options["credit"]) if options["show_credit"] else ""
    for key, allowed in (("emblem", EMBLEMS), ("font", tuple(FONTS)), ("corner", CORNERS)):
        if options[key] not in allowed:
            raise ValueError(f"Watermark {key} must be one of {', '.join(allowed)}")
    if not (options["name"] or options["subtitle"] or options["credit_line"]) and options["emblem"] == "none":
        raise ValueError("The watermark is empty: enter a name or choose an emblem")
    for key, (low, high) in (("size", SIZE_RANGE), ("opacity", OPACITY_RANGE)):
        try:
            value = float(options[key])
        except (TypeError, ValueError):
            raise ValueError(f"Watermark {key} must be a number") from None
        if not (math.isfinite(value) and low <= value <= high):
            raise ValueError(f"Watermark {key} must be from {low:g} to {high:g}")
        options[key] = value
    return options


def _bounds(shapes) -> tuple[float, float, float, float]:
    boxes = []
    for shape in shapes:
        grow = shape[2] / 2 if shape[0] == "stroke" else 0.0
        for line in _flatten([command for contour in (shape[1] if shape[0] == "fill" else [shape[1]])
                              for command in contour]):
            boxes.append((*(line.min(axis=0) - grow), *(line.max(axis=0) + grow)))
    box = np.asarray(boxes)
    return float(box[:, 0].min()), float(box[:, 1].min()), float(box[:, 2].max()), float(box[:, 3].max())


def _translate(commands, dx: float, dy: float) -> list[tuple]:
    return [(c[0], *[(p[0] + dx, p[1] + dy) for p in c[1:]]) for c in commands]


@lru_cache(maxsize=16)
def watermark_artwork(name: str, subtitle: str, emblem: str, font: str, credit: str = "") -> dict:
    """The watermark as vector shapes in letter heights, its box padded by PAD on every side.
    ``credit`` is the finished copyright line (see copyright_text), or empty for none."""
    font_path, font_label = font_file(font)
    shapes: list[tuple] = []
    text_x, centre = 0.0, 0.5
    if emblem == "coyote":
        shapes += _coyote_shapes(0.0, 0.0)
        text_x, centre = COYOTE_WIDTH * EMBLEM_HEIGHT / COYOTE_BOX + EMBLEM_GAP, 0.55 * EMBLEM_HEIGHT
    elif emblem == "star":
        shapes += [_sparkle(0.7, 0.55, 0.75), _sparkle(1.45, 1.3, 0.2)]
        text_x, centre = 1.65 + EMBLEM_GAP, 0.9
    # Text block, baselines relative to the first line's: the name (letter height 1), a
    # hairline rule, the smaller second line, then the smallest copyright line.
    rows = []   # (kind, shapes, width, baseline)
    if name:
        rows.append(("name", *_set_line(name, font_path, 1.0, NAME_TRACKING, 0.0, 0.0), 0.0))
    if subtitle:
        below = RULE_BELOW + SUBTITLE_BELOW_RULE if rows else 0.0
        rows.append(("subtitle", *_set_line(subtitle, font_path, SUBTITLE_SIZE, SUBTITLE_TRACKING, 0.0, 0.0), below))
    if credit:
        below = (0.0 if not rows else rows[-1][3] + CREDIT_BELOW if subtitle
                 else RULE_BELOW + CREDIT_BELOW_RULE)
        rows.append(("credit", *_set_line(credit, font_path, CREDIT_SIZE, CREDIT_TRACKING, 0.0, 0.0), below))
    first_cap = 1.0 if name else SUBTITLE_SIZE if subtitle else CREDIT_SIZE
    baseline = centre - (-first_cap + (rows[-1][3] if rows else 0.0)) / 2
    block = max((row[2] for row in rows), default=0.0)       # every row is centred on the block
    move = lambda shape, dx, dy: ("fill", [_translate(c, dx, dy) for c in shape[1]])  # noqa: E731
    for _, row_shapes, row_width, below in rows:
        shapes += [move(s, text_x + (block - row_width) / 2, baseline + below) for s in row_shapes]
    if name and len(rows) > 1:   # hairline rule under the name, as wide as the name and second line
        span = max(row[2] for row in rows if row[0] != "credit")
        x, y = text_x + (block - span) / 2, baseline + RULE_BELOW
        shapes.append(("fill", [_polygon([(x, y), (x + span, y), (x + span, y + RULE_WEIGHT), (x, y + RULE_WEIGHT)])]))
    x0, y0, x1, y1 = _bounds(shapes)
    dx, dy = PAD - x0, PAD - y0
    placed = []
    for shape in shapes:
        if shape[0] == "fill":
            placed.append(("fill", [_translate(c, dx, dy) for c in shape[1]]))
        else:
            placed.append(("stroke", _translate(shape[1], dx, dy), shape[2], shape[3]))
    return {"shapes": tuple(placed), "width": x1 - x0 + 2 * PAD, "height": y1 - y0 + 2 * PAD, "font": font_label}


def _artwork(options: dict) -> dict:
    return watermark_artwork(options["name"], options["subtitle"], options["emblem"], options["font"],
                             options["credit_line"])


def copyright_text(holder: str, year: int | None = None) -> str:
    """'© 2026 Nicholas M.': the copyright line, dated the year the image is saved."""
    return f"© {year or date.today().year} {holder}" if holder else ""


def file_metadata(holder: str, title: str = "") -> dict:
    """Author and copyright written into a saved file's own details (PNG text, TIFF tags, SVG RDF)."""
    if not holder:
        return {}
    return {"author": holder, "copyright": copyright_text(holder), "title": title, "software": SOFTWARE}


def watermark_font_label(options: dict) -> str:
    """The typeface actually used (it says so when a fallback replaced a missing font)."""
    return _artwork(options)["font"]


def placement(options: dict, width: int, height: int) -> dict:
    """Letter height and top-left of the artwork box on a width x height image (shrunk to fit)."""
    art = _artwork(options)
    inset = MARGIN - PAD
    cap = max(4.0, options["size"] / 100 * min(width, height))
    cap = min(cap, 0.98 * width / (art["width"] + 2 * inset), 0.98 * height / (art["height"] + 2 * inset))
    box_w, box_h = art["width"] * cap, art["height"] * cap
    left = inset * cap if options["corner"].endswith("left") else width - inset * cap - box_w
    top = inset * cap if options["corner"].startswith("top") else height - inset * cap - box_h
    return {"cap": cap, "left": left, "top": top, "width": box_w, "height": box_h}


# ----------------------------------------------------------------- raster
def _draw_mask(art: dict, cap: float) -> np.ndarray:
    """Coverage 0..1 of the artwork drawn at ``cap`` pixels per letter height."""
    scale = cap * SUPERSAMPLE
    cols, rows = math.ceil(art["width"] * cap), math.ceil(art["height"] * cap)
    canvas = np.zeros((rows * SUPERSAMPLE, cols * SUPERSAMPLE), bool)
    stroke_image = Image.new("1", (canvas.shape[1], canvas.shape[0]), 0)
    stroke_draw = ImageDraw.Draw(stroke_image)
    for shape in art["shapes"]:
        if shape[0] == "stroke":
            width = max(shape[2] * cap, MIN_STROKE_PX) * SUPERSAMPLE
            for line in _flatten(shape[1]):
                points = [tuple(p) for p in line * scale]
                stroke_draw.line(points, fill=1, width=max(1, round(width)), joint="curve")
                for x, y in (points[0], points[-1]):
                    r = width / 2
                    stroke_draw.ellipse([x - r, y - r, x + r, y + r], fill=1)
            continue
        lines = [line * scale for contour in shape[1] for line in _flatten(contour)]
        x0, y0 = (np.floor(np.min([line.min(axis=0) for line in lines], axis=0)) - 1).astype(int)
        x1, y1 = (np.ceil(np.max([line.max(axis=0) for line in lines], axis=0)) + 2).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, canvas.shape[1]), min(y1, canvas.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        region = np.zeros((y1 - y0, x1 - x0), bool)
        for line in lines:   # even-odd: each contour toggles coverage (letter counters are holes)
            if len(line) < 3:
                continue
            image = Image.new("1", (x1 - x0, y1 - y0), 0)
            ImageDraw.Draw(image).polygon([(x - x0, y - y0) for x, y in line], fill=1)
            region ^= np.asarray(image, bool)
        canvas[y0:y1, x0:x1] |= region
    canvas |= np.asarray(stroke_image, bool)
    coverage = canvas.reshape(rows, SUPERSAMPLE, cols, SUPERSAMPLE).mean(axis=(1, 3))
    return coverage.astype(np.float32)


def watermark_layer(options: dict, cap: float) -> tuple[np.ndarray, np.ndarray]:
    """(value, alpha) of the artwork with its dark halo: white letters over a soft shadow."""
    coverage = _draw_mask(_artwork(options), cap)
    halo = np.clip(gaussian_filter(coverage, HALO_SIGMA * cap) * HALO_GAIN, 0, 1) * HALO_STRENGTH
    alpha = coverage + halo * (1 - coverage)
    value = np.divide(coverage, alpha, out=np.zeros_like(alpha), where=alpha > 0)
    return value, alpha


def apply_watermark(image: np.ndarray, options: dict) -> dict:
    """Draw the watermark into ``image`` (in place): display orientation, row 0 at the top,
    values 0..1, grey (H, W) or colour (H, W, 3). Returns where it went."""
    height, width = image.shape[:2]
    place = placement(options, width, height)
    value, alpha = watermark_layer(options, place["cap"])
    left, top = int(round(place["left"])), int(round(place["top"]))
    rows = min(alpha.shape[0], height - top)
    cols = min(alpha.shape[1], width - left)
    weight = alpha[:rows, :cols] * np.float32(options["opacity"])
    value = value[:rows, :cols]
    if image.ndim == 3:
        weight, value = weight[..., None], value[..., None]
    region = image[top:top + rows, left:left + cols]
    image[top:top + rows, left:left + cols] = region * (1 - weight) + value * weight
    return {**place, "font": _artwork(options)["font"]}


def watermark_preview(body: dict) -> dict:
    """The artwork for the browser viewer: an RGBA image at PREVIEW_CAP pixels per letter height
    plus its size in letter heights, so the viewer can place it exactly as the export does."""
    options = watermark_options(body.get("watermark", body) or {})
    if options is None:
        raise ValueError("No watermark settings")
    art = _artwork(options)
    value, alpha = watermark_layer(options, PREVIEW_CAP)
    rgba = np.dstack([value, value, value, alpha])
    buffer = io.BytesIO()
    Image.fromarray(np.uint8(np.round(rgba * 255)), "RGBA").save(buffer, format="PNG")
    return {"image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            "cap": PREVIEW_CAP, "width": art["width"], "height": art["height"],
            "inset": MARGIN - PAD, "font": art["font"]}


# ------------------------------------------------------------------- SVG
def _svg_path(commands) -> str:
    parts = []
    for command in commands:
        kind = command[0]
        parts.append(kind + (" " + " ".join(f"{x:.4f},{y:.4f}" for x, y in command[1:]) if len(command) > 1 else ""))
    return " ".join(parts)


def watermark_svg_group(options: dict, width: int, height: int) -> str:
    """SVG markup of the watermark, placed on a width x height image."""
    art, place = _artwork(options), placement(options, width, height)
    body = []
    for shape in art["shapes"]:
        if shape[0] == "fill":
            d = " ".join(_svg_path(contour) for contour in shape[1])
            body.append(f'<path d="{d}" fill="#ffffff" fill-rule="evenodd"/>')
        else:
            body.append(f'<path d="{_svg_path(shape[1])}" fill="none" stroke="#ffffff" stroke-width="{shape[2]:.4f}" '
                        'stroke-linecap="round" stroke-linejoin="round"/>')
    halo = (f'<filter id="watermark-halo" filterUnits="userSpaceOnUse" x="0" y="0" width="{art["width"]:.4f}" '
            f'height="{art["height"]:.4f}" color-interpolation-filters="sRGB">'
            f'<feGaussianBlur in="SourceAlpha" stdDeviation="{HALO_SIGMA}" result="blur"/>'
            f'<feComponentTransfer in="blur" result="spread"><feFuncA type="linear" slope="{HALO_GAIN}"/></feComponentTransfer>'
            f'<feComponentTransfer in="spread" result="halo"><feFuncA type="linear" slope="{HALO_STRENGTH}"/></feComponentTransfer>'
            '<feMerge><feMergeNode in="halo"/><feMergeNode in="SourceGraphic"/></feMerge></filter>')
    return (f'<defs>{halo}</defs><g opacity="{options["opacity"]:.3f}" '
            f'transform="translate({place["left"]:.3f},{place["top"]:.3f}) scale({place["cap"]:.5f})">'
            f'<g filter="url(#watermark-halo)">{"".join(body)}</g></g>')


def _svg_metadata(metadata: dict) -> str:
    """Creator and rights as Dublin Core RDF (the form Inkscape reads and writes)."""
    agent = lambda text: f"<cc:Agent><dc:title>{escape(text)}</dc:title></cc:Agent>"  # noqa: E731
    return ('<metadata><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:cc="http://creativecommons.org/ns#">'
            '<cc:Work rdf:about="">'
            + (f"<dc:title>{escape(metadata['title'])}</dc:title>" if metadata.get("title") else "")
            + f"<dc:creator>{agent(metadata['author'])}</dc:creator>"
            + f"<dc:rights>{agent(metadata['copyright'])}</dc:rights>"
            + "</cc:Work></rdf:RDF></metadata>")


def write_svg(path: Path, image: np.ndarray, options: dict | None, title: str = "",
              metadata: dict | None = None) -> Path:
    """SVG of a display image (row 0 at the top, values 0..1): the photo embedded losslessly as
    PNG at full resolution, the watermark (if any) as vector shapes on top, and the author and
    copyright (``metadata``, see file_metadata) in the file's own details."""
    height, width = image.shape[:2]
    pixels = np.uint8(np.round(np.clip(np.nan_to_num(image), 0, 1) * 255))
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", optimize=False, compress_level=6)
    photo = base64.b64encode(buffer.getvalue()).decode("ascii")
    mark = watermark_svg_group(options, width, height) if options else ""
    name = title or (" ".join(filter(None, (options["name"], options["subtitle"]))) if options else "")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                     f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                     f'version="1.1" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
        if name:
            handle.write(f"<title>{escape(name)}</title>")
        if metadata:
            handle.write(f"<desc>{escape(metadata['copyright'])}</desc>{_svg_metadata(metadata)}")
        handle.write(f'<image x="0" y="0" width="{width}" height="{height}" preserveAspectRatio="none" '
                     'xlink:href="data:image/png;base64,')
        handle.write(photo)
        handle.write(f'"/>{mark}</svg>\n')
    return Path(path)
