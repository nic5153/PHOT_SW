"""Read-only FITS preview and full-resolution artistic rendering."""
from __future__ import annotations

import base64
import io
import math
import warnings
from functools import lru_cache
from pathlib import Path
from datetime import datetime
import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from PIL import Image
from scipy.ndimage import gaussian_filter
from .fitsio import header_has_wcs
from .watermark import apply_watermark, file_metadata, watermark_font_label, watermark_options, write_svg


def preview_source(preview_path: str) -> Path:
    path = Path(preview_path)
    names = {"aligned_stack_preview.png": "aligned_stack.fits",
             "variability_rms_preview.png": "variability_rms.fits",
             "variability_noise_ratio_preview.png": "variability_noise_ratio.fits",
             "lrgb_preview.png": "rgb_linear.fits",
             "processed_preview.png": "processed.fits"}
    if path.name in names:
        source = path.with_name(names[path.name])
        if path.name == "lrgb_preview.png" and not source.exists():
            # Progress preview without an R stack (synthetic red / bicolor).
            source = path.with_name("rgb_linear_synthetic.fits")
    elif path.name.endswith('_stack_preview.png'):
        source = path.with_name(path.name.replace('_preview.png', '.fits'))
    else:
        raise ValueError("Unsupported FITS preview")
    if not header_has_wcs(fits.getheader(source)):
        raise ValueError("WCS required: plate solving must succeed before previews and star selection. Retry Apply Review & Build after checking the solver.")
    return source.resolve()


def _data(path: Path) -> np.ndarray:
    a = np.asarray(fits.getdata(path, memmap=False), dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 3:
        a = np.moveaxis(a, 0, -1)
    if a.ndim != 2 and not (a.ndim == 3 and a.shape[-1] == 3):
        raise ValueError('Preview requires a 2D image or RGB cube')
    return a


def _small(a: np.ndarray) -> np.ndarray:
    height, width = a.shape[:2]
    scale = min(1.0, 960 / max(width, height))
    shape = (max(1, round(width * scale)), max(1, round(height * scale)))
    if a.ndim == 3:
        return np.stack([np.asarray(Image.fromarray(a[:,:,i]).resize(shape, Image.Resampling.BILINEAR)) for i in range(3)], axis=-1)
    return np.asarray(Image.fromarray(a).resize(shape, Image.Resampling.BILINEAR))


def _encode(a: np.ndarray) -> str:
    return base64.b64encode(np.flipud(a).astype('<f4').tobytes()).decode('ascii')


HA_LINE_NAME = 'ha_line.fits'
HA_MAX_STRENGTH = 5.0

# Display transfer functions y = f(x) of x = (value - black) / (white - black)
# clipped to 0..1. The browser viewer (web/stretch.js) implements the same
# formulas; full-resolution export uses these. Parameter ranges per function:
#   power: gamma, y = x^(1/gamma)
#   log:   s = log10(a), y = ln(1 + a x) / ln(1 + a)
#   asinh: s = log10(a), y = asinh(a x) / asinh(a)
#   mtf:   midtones balance m, y = (m - 1) x / ((2m - 1) x - m)  (PixInsight STF)
#   histeq: y = cumulative histogram of the displayed pixels
# HDR stacks keep star cores tens of thousands of times brighter than the sky
# noise, so the strong ends of the ranges are wide.
STRETCH_PARAMS = {'linear': None, 'power': (0.1, 10.0), 'sqrt': None, 'log': (0.0, 7.0),
                  'asinh': (0.0, 6.0), 'mtf': (1e-6, 0.999999), 'histeq': None}
STRETCH_FUNCTIONS = tuple(STRETCH_PARAMS)
# Wide-range functions keep star cores: their auto white point is the 99.995th
# percentile instead of the 99.9th.
WIDE_STRETCHES = ('log', 'asinh', 'mtf', 'histeq')
TARGET_BACKGROUND = 0.25
SHADOW_CLIP_SIGMA = 2.8
HISTEQ_BINS = 1024


def transfer(x: np.ndarray, function: str, param: float | None = None, cdf: np.ndarray | None = None) -> np.ndarray:
    """Apply a display transfer function to normalized values (clipped to 0..1)."""
    x = np.clip(x, 0.0, 1.0)
    if function == 'linear':
        return x
    if function == 'power':
        return x ** (1.0 / float(param))
    if function == 'sqrt':
        return np.sqrt(x)
    if function == 'log':
        a = 10.0 ** float(param)
        return np.log1p(a * x) / np.log1p(a)
    if function == 'asinh':
        a = 10.0 ** float(param)
        return np.arcsinh(a * x) / np.arcsinh(a)
    if function == 'mtf':
        m = float(param)
        return (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    if function == 'histeq':
        if cdf is None:
            raise ValueError('Histogram equalization needs the cumulative histogram')
        return np.interp(x, np.linspace(0.0, 1.0, len(cdf)), cdf)
    raise ValueError(f'Unsupported stretch function: {function}')


def histogram_cdf(x: np.ndarray, bins: int = HISTEQ_BINS) -> np.ndarray:
    """Cumulative histogram at bin edges 0..1 (bins + 1 values), for histogram equalization."""
    values = np.clip(np.asarray(x, dtype=np.float64)[np.isfinite(x)], 0.0, 1.0)
    counts, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    total = counts.sum()
    cumulative = np.cumsum(counts) / total if total else np.linspace(0.0, 1.0, bins + 1)[1:]
    return np.concatenate([[0.0], cumulative])


def _solve_param(function: str, x: float, target: float) -> float:
    """Parameter that maps normalized level x to the target display level (bisection; f grows with it)."""
    low, high = STRETCH_PARAMS[function]
    level = lambda p: float(transfer(np.asarray(x), function, p))
    if level(high) <= target:
        return high
    if level(low) >= target:
        return low
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if level(middle) < target else (low, middle)
    return 0.5 * (low + high)


def auto_stretch(values: np.ndarray, function: str) -> dict[str, float | None]:
    """Black, white and parameter that put the sky at TARGET_BACKGROUND.

    Black clips the shadows at median - 2.8 x the normalized MAD (as
    PixInsight's screen transfer function does); white is the 99.9th
    percentile, or the 99.995th for functions that compress highlights, so
    star cores are not clipped.
    """
    return auto_stretches(values, (function,))[function]


def auto_stretches(values: np.ndarray, functions: tuple[str, ...] = STRETCH_FUNCTIONS) -> dict[str, dict]:
    """auto_stretch for several functions from one pass of image statistics."""
    for function in functions:
        if function not in STRETCH_PARAMS:
            raise ValueError(f'Unsupported stretch function: {function}')
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        raise ValueError('Image has no finite pixels')
    median, mad = _sky_statistics(finite)
    low, p999, top = (float(value) for value in np.percentile(finite, [0.5, 99.9, 99.995]))
    minimum = float(finite.min())
    return {function: _auto_levels(function, median, mad, low, p999, top, minimum) for function in functions}


def channel_sky_offsets(small: np.ndarray) -> np.ndarray:
    """Each colour channel's sky level minus green's (from the preview-size cube, H x W x 3).

    Subtracting them before one shared stretch puts every channel's sky at the
    same level: a neutral background. Viewer and export use the same values.
    """
    skies = []
    for channel in range(small.shape[-1]):
        values = np.asarray(small[..., channel], dtype=np.float64)
        values = values[np.isfinite(values)]
        skies.append(_sky_statistics(values)[0] if values.size else 0.0)
    skies = np.asarray(skies)
    return skies - skies[1 if len(skies) > 1 else 0]


def _sky_statistics(values: np.ndarray) -> tuple[float, float]:
    """Sky level and noise (normalized MAD) with bright signal clipped iteratively.

    A plain median sits above the sky when a nebula or galaxy fills much of
    the frame, and a black point derived from it crushes the real sky's noise
    into black speckles.
    """
    sample = values[:: max(1, values.size // 2_000_000)]
    sky = float(np.median(sample))
    noise = 1.4826 * float(np.median(np.abs(sample - sky)))
    for _ in range(10):
        if noise <= 0:
            break
        kept = sample[sample < sky + 2.5 * noise]
        if kept.size < 0.2 * sample.size:
            break
        updated = float(np.median(kept))
        noise = 1.4826 * float(np.median(np.abs(kept - updated)))
        if abs(updated - sky) <= 1e-3 * max(noise, 1e-12):
            sky = updated
            break
        sky = updated
    return sky, noise


def _auto_levels(function: str, median: float, mad: float, low: float, p999: float, top: float,
                 minimum: float) -> dict[str, float | None]:
    black = median - SHADOW_CLIP_SIGMA * mad if mad > 0 else low
    black = max(black, minimum)
    white = float(top if function in WIDE_STRETCHES else p999)
    if white <= black:
        white = black + max(1.0, abs(black) * 1e-6)
    x = float(np.clip((median - black) / (white - black), 1e-6, 0.999))
    param = None
    if function == 'power':
        param = float(np.clip(np.log(x) / np.log(TARGET_BACKGROUND), *STRETCH_PARAMS['power']))
    elif function in ('log', 'asinh'):
        param = _solve_param(function, x, TARGET_BACKGROUND)
    elif function == 'mtf':
        b = TARGET_BACKGROUND
        param = float(np.clip(x * (1.0 - b) / (x - 2.0 * b * x + b), *STRETCH_PARAMS['mtf']))
    return {'black': float(black), 'white': float(white), 'param': param}


def _stretch_settings(body: dict) -> tuple[str, float | None]:
    """Stretch function and parameter of an export request (legacy requests send only gamma)."""
    function = str(body.get('function') or 'power').lower()
    if function not in STRETCH_PARAMS:
        raise ValueError(f'Unsupported stretch function: {function}')
    limits = STRETCH_PARAMS[function]
    if limits is None:
        return function, None
    value = body.get('param', body.get('gamma') if function == 'power' else None)
    try:
        param = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{function} stretch needs a parameter') from None
    if not (np.isfinite(param) and limits[0] <= param <= limits[1]):
        raise ValueError(f'{function} stretch parameter must be from {limits[0]:g} to {limits[1]:g}')
    return function, param


def _ha_line(source: Path, shape: tuple[int, ...]) -> tuple[np.ndarray, fits.Header] | None:
    """Continuum-subtracted Hα line written next to a colour cube (red-channel ADU)."""
    path = Path(source).with_name(HA_LINE_NAME)
    if len(shape) != 3 or not path.exists():
        return None
    line = _data(path)
    return (line, fits.getheader(path)) if line.shape == tuple(shape[:2]) else None


STARS_LAYER_NAME = 'processed_stars.fits'
STAR_MODES = ('together', 'separate', 'starless', 'stars')
STAR_STRETCH_RANGE = (0.0, 4.0)      # log10(a) of the stars' own asinh stretch
STAR_BRIGHTNESS_RANGE = (0.0, 2.0)


def _stars_layer(source: Path, shape: tuple[int, ...]) -> np.ndarray | None:
    """Star layer written beside a processed image (processed = starless + stars)."""
    path = Path(source).with_name(STARS_LAYER_NAME)
    if Path(source).name != 'processed.fits' or not path.exists():
        return None
    stars = _data(path)
    return stars if stars.shape == tuple(shape) else None


def _stars_white(small_stars: np.ndarray) -> float:
    """Star-layer level shown as full white by the stars' own stretch (from the preview-size layer)."""
    values = small_stars[np.isfinite(small_stars) & (small_stars > 0)]
    return float(np.percentile(values, 99.99)) if values.size else 1.0


def _companion_version(source: Path) -> str:
    parts = []
    for name in ('l_stack.fits', HA_LINE_NAME, STARS_LAYER_NAME):
        path = Path(source).with_name(name)
        parts.append(str(path.stat().st_mtime_ns) if path.exists() else '0')
    return '-'.join(parts)


@lru_cache(maxsize=4)
def _preview(path: str, modified: int, created: int, size: int, lum_version: str) -> dict:
    a = _data(Path(path)); small = _small(a)
    finite = small[np.isfinite(small)]
    if not finite.size:
        raise ValueError("Image has no finite pixels")
    low, high = np.percentile(finite, [0.5, 99.9])
    if high <= low:
        high = low + max(1.0, abs(float(low)) * 1e-6)
    mid = np.clip((np.median(finite) - low) / (high - low), 1e-6, 0.999999)
    gamma = float(np.clip(np.log(mid) / np.log(0.25), 0.1, 10))
    minimum, maximum = float(finite.min()), float(finite.max())
    if maximum <= minimum:
        maximum = minimum + max(1.0, abs(minimum) * 1e-6)
    counts, _ = np.histogram(finite, bins=256, range=(minimum, maximum))
    result = dict(width=small.shape[1], height=small.shape[0], channels=3 if a.ndim == 3 else 1,
                  frameWidth=a.shape[1], frameHeight=a.shape[0], minimum=minimum, maximum=maximum,
                  black=float(low), white=float(high), gamma=gamma, histogram=counts.tolist(), pixels=_encode(small),
                  functions=list(STRETCH_FUNCTIONS), auto=auto_stretches(finite),
                  stretch_params={name: list(limits) if limits else None for name, limits in STRETCH_PARAMS.items()})
    unit = str(fits.getheader(path).get('BUNIT', 'ADU')).strip()
    result['units'] = 'dimensionless' if unit.lower() in {'ratio', 'normalized', 'dimensionless'} else unit
    if a.ndim == 3:
        # Light pollution lifts each channel's sky by a different amount; one
        # shared black point turns that into a colour cast no gain removes.
        offsets = channel_sky_offsets(small)
        neutral = small - offsets
        result.update(sky_offsets=[float(v) for v in offsets],
                      auto_neutral=auto_stretches(neutral[np.isfinite(neutral)]))
    lum_path = Path(path).with_name('l_stack.fits')
    if a.ndim == 3 and lum_path.exists():
        lum = _data(lum_path)
        if lum.shape == a.shape[:2]:
            lum = _small(lum); valid = lum[np.isfinite(lum)]
            if valid.size:
                lo, hi = np.percentile(valid, [0.5,99.9]); hi = max(hi, lo + 1e-6)
                result.update(luminance=_encode(lum), lum_black=float(lo), lum_white=float(hi),
                              lum_auto=auto_stretches(valid))
    stars = _stars_layer(Path(path), a.shape)
    if stars is not None:
        small_stars = _small(stars)
        starless = small - small_stars
        result.update(stars=_encode(small_stars), stars_white=_stars_white(small_stars),
                      auto_starless=auto_stretches(starless[np.isfinite(starless)]), star_modes=list(STAR_MODES))
    ha = _ha_line(Path(path), a.shape)
    if ha is not None:
        line, header = ha
        # The viewer adds strength x line to red (and x HALSCAL to luminance).
        result.update(ha=_encode(_small(line)), ha_strength=float(header.get('HASTREN', 1.0)),
                      ha_lum_scale=float(header['HALSCAL']) if 'HALSCAL' in header else None,
                      ha_blue_scale=float(header.get('HABSCAL', 0.0)),
                      ha_continuum=str(header.get('HACONT', '')), ha_max=HA_MAX_STRENGTH)
    return result


def preview_payload(preview_path: str, version: str = "") -> dict:
    source = preview_source(preview_path); stat = source.stat()
    lum_version = _companion_version(source)
    current = f"{stat.st_mtime_ns}-{stat.st_ctime_ns}-{stat.st_size}-{lum_version}"
    if current == version:
        return {"unchanged": True, "version": current}
    return dict(_preview(str(source), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, lum_version), version=current)


def _image_hdu(hdul: fits.HDUList):
    for hdu in hdul:
        if hdu.header.get("NAXIS") == 2 and hdu.data is not None:
            return hdu
    raise ValueError("No 2D image HDU found")


def _read_region(path: Path, x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Read only the requested rows/columns; aligned lights are ~33 MB each."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=True) as hdul:
            hdu = _image_hdu(hdul)
            shape = (int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"]))
            x0, x1 = max(0, x0), min(shape[1], x1)
            y0, y1 = max(0, y0), min(shape[0], y1)
            try:
                region = np.asarray(hdu.section[y0:y1, x0:x1], dtype=np.float32)
            except Exception:
                region = np.asarray(hdu.data[y0:y1, x0:x1], dtype=np.float32)
    return region, shape


def _frame_shape(path: Path) -> tuple[int, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=True) as hdul:
            hdu = _image_hdu(hdul)
            return int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"])


def _png_data_uri(display: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(display).save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _display_stretch(region: np.ndarray) -> np.ndarray:
    """Per-image asinh stretch so frames from different filters/nights blink alike."""
    finite = region[np.isfinite(region)]
    if not finite.size:
        return np.zeros(region.shape, dtype=np.uint8)
    low, high = np.percentile(finite, [20.0, 99.8])
    if high <= low:
        high = low + 1.0
    scaled = np.clip((np.nan_to_num(region, nan=low) - low) / (high - low), 0, 1)
    scaled = np.arcsinh(scaled * 10.0) / np.arcsinh(10.0)
    return np.uint8(np.flipud(scaled) * 255)


def _crop_stars(region: np.ndarray, limit: int = 60) -> list[tuple[float, float]]:
    """Bright, well-separated star centroids in crop pixel coordinates (x, y)."""
    from .variability import detect_stack_sources
    finite = np.isfinite(region)
    if finite.sum() < 64:
        return []
    fill = float(np.median(region[finite]))
    flat = np.where(finite, region, fill)
    flat = flat - gaussian_filter(flat, sigma=10.0)
    sources = detect_stack_sources(flat, limit=limit, threshold_sigma=6.0, minimum_separation=7)
    return [_centroid(flat, float(item["x"]), float(item["y"])) for item in sources]


def _centroid(image: np.ndarray, x: float, y: float, radius: int = 3) -> tuple[float, float]:
    """Flux-weighted centre around a peak pixel, so offsets are sub-pixel."""
    cx, cy = int(round(x)), int(round(y))
    y0, y1 = max(0, cy - radius), min(image.shape[0], cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(image.shape[1], cx + radius + 1)
    patch = image[y0:y1, x0:x1]
    weights = np.clip(patch - np.min(patch), 0, None)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        return x, y
    rows, columns = np.mgrid[y0:y1, x0:x1]
    return float((weights * columns).sum() / total), float((weights * rows).sum() / total)


def _star_offsets(reference: list[tuple[float, float]], frame: list[tuple[float, float]],
                  search_px: float) -> dict:
    """Nearest-neighbour offsets of frame stars from reference stars."""
    if not reference or not frame:
        return {"compared": len(reference), "matched": 0, "within_2px": 0,
                "median_dx": None, "median_dy": None, "median_distance": None}
    candidates = np.asarray(frame)
    deltas = []
    for x, y in reference:
        distance = np.hypot(candidates[:, 0] - x, candidates[:, 1] - y)
        index = int(np.argmin(distance))
        if distance[index] <= search_px:
            deltas.append((candidates[index, 0] - x, candidates[index, 1] - y, float(distance[index])))
    if not deltas:
        return {"compared": len(reference), "matched": 0, "within_2px": 0,
                "median_dx": None, "median_dy": None, "median_distance": None}
    values = np.asarray(deltas)
    return {"compared": len(reference), "matched": len(deltas),
            "within_2px": int(np.sum(values[:, 2] <= 2.0)),
            "median_dx": float(np.median(values[:, 0])), "median_dy": float(np.median(values[:, 1])),
            "median_distance": float(np.median(values[:, 2]))}


@lru_cache(maxsize=4)
def _locator(path: str, modified: int, size: int) -> dict:
    """Small full-frame view of the reference for choosing a crop region."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=True) as hdul:
            hdu = _image_hdu(hdul)
            shape = (int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"]))
            step = max(1, int(math.ceil(max(shape) / 480)))
            small = np.array(hdu.data[::step, ::step], dtype=np.float32)
    return {"image": _png_data_uri(_display_stretch(small)), "width": shape[1], "height": shape[0]}


def registration_crops(frame_path: Path, reference_path: Path, cx: float, cy: float,
                       size: int = 384, locator: bool = False) -> dict:
    """Same-region display crops of an aligned frame and the alignment reference.

    Both crops come from the common aligned pixel grid, so a well-registered
    frame shows its stars at the reference positions. Coordinates returned for
    stars are display coordinates (row 0 at the top, FITS y increasing upward).
    """
    frame_path, reference_path = Path(frame_path), Path(reference_path)
    height, width = _frame_shape(reference_path)
    size = int(max(64, min(1024, size, width, height)))
    if not math.isfinite(cx):
        cx = (width - 1) / 2
    if not math.isfinite(cy):
        cy = (height - 1) / 2
    x0 = int(round(min(max(cx - size / 2, 0), width - size)))
    y0 = int(round(min(max(cy - size / 2, 0), height - size)))
    reference, _ = _read_region(reference_path, x0, y0, x0 + size, y0 + size)
    frame, frame_shape = _read_region(frame_path, x0, y0, x0 + size, y0 + size)
    if frame_shape != (height, width) or frame.shape != reference.shape:
        raise ValueError(f"{frame_path.name} is not on the reference pixel grid "
                         f"({frame_shape[1]}x{frame_shape[0]} vs {width}x{height})")
    reference_stars = _crop_stars(reference)
    frame_stars = _crop_stars(frame)
    flip = lambda stars: [[round(x, 2), round(size - 1 - y, 2)] for x, y in stars]
    result = {
        "region": {"x0": x0, "y0": y0, "size": size, "frame_width": width, "frame_height": height},
        "frame": {"name": frame_path.name, "image": _png_data_uri(_display_stretch(frame)), "stars": flip(frame_stars)},
        "reference": {"name": reference_path.name, "image": _png_data_uri(_display_stretch(reference)),
                      "stars": flip(reference_stars)},
        "offsets": _star_offsets(reference_stars, frame_stars, search_px=max(6.0, size / 8)),
        "same_frame": frame_path.resolve() == reference_path.resolve(),
    }
    if result["offsets"]["median_dy"] is not None:
        # Report the offset in display orientation, matching the star lists.
        result["offsets"]["median_dy"] = -result["offsets"]["median_dy"]
    if locator:
        stat = reference_path.stat()
        result["locator"] = _locator(str(reference_path.resolve()), stat.st_mtime_ns, stat.st_size)
    return result


ZOOM_SIZES = (24, 48, 96, 192, 384)


def zoom_crop(preview_path: str, x: float, y: float, size: int = 96, contrast: str = "auto") -> dict:
    """Full-resolution cut-out of the solved reference stack around (x, y) for precise selection.

    The stretch is computed from the cut-out alone, so faint stars stay
    visible next to bright ones; ``contrast`` 'faint' digs deeper, 'bright'
    shows cores. Pixel coordinates follow the selection convention (FITS
    0-based x, y with y up); the image rows are flipped for display. The
    local sky mapping lets the browser show RA/Dec under the cursor.
    """
    source = preview_source(preview_path)
    size = int(min(ZOOM_SIZES, key=lambda s: abs(s - int(size))))
    height, width = _frame_shape(source)
    if not (np.isfinite([x, y]).all() and 0 <= x < width and 0 <= y < height):
        raise ValueError("Zoom position is outside the image")
    x0, y0 = int(round(x)) - size // 2, int(round(y)) - size // 2
    region = np.full((size, size), np.nan, dtype=np.float32)
    data, _ = _read_region(source, x0, y0, x0 + size, y0 + size)
    ry, rx = max(0, y0), max(0, x0)
    region[ry - y0:ry - y0 + data.shape[0], rx - x0:rx - x0 + data.shape[1]] = data
    finite = region[np.isfinite(region)]
    if not finite.size:
        raise ValueError("No image data at this position")
    low_percentile, high_percentile, softening = {"faint": (10.0, 97.0, 30.0), "bright": (20.0, 99.95, 3.0)}.get(
        contrast, (15.0, 99.5, 10.0))
    low, high = np.percentile(finite, [low_percentile, high_percentile])
    high = high if high > low else low + 1.0
    scaled = np.clip((np.nan_to_num(region, nan=low) - low) / (high - low), 0, 1)
    scaled = np.arcsinh(scaled * softening) / np.arcsinh(softening)
    display = np.uint8(np.flipud(scaled) * 255)
    from astropy.wcs import WCS, FITSFixedWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(fits.getheader(source)).celestial
    centre = wcs.pixel_to_world_values(float(x), float(y))
    east = wcs.pixel_to_world_values(float(x) + 1.0, float(y))
    north = wcs.pixel_to_world_values(float(x), float(y) + 1.0)
    cos_dec = math.cos(math.radians(float(centre[1])))
    # d(RA cos Dec, Dec)/d(x, y) in arcsec per pixel: a local linear sky map.
    jacobian = [[(float(east[0]) - float(centre[0])) * cos_dec * 3600, (float(north[0]) - float(centre[0])) * cos_dec * 3600],
                [(float(east[1]) - float(centre[1])) * 3600, (float(north[1]) - float(centre[1])) * 3600]]
    stars = [[round(sx + x0, 2), round(sy + y0, 2)] for sx, sy in _crop_stars(np.where(np.isfinite(region), region, np.nanmedian(region)), limit=80)]
    return {"image": _png_data_uri(display), "x0": x0, "y0": y0, "size": size, "frame_width": width, "frame_height": height,
            "centre": {"x": float(x), "y": float(y), "ra": float(centre[0]), "dec": float(centre[1])},
            "sky_per_pixel_arcsec": jacobian, "stars": stars, "contrast": contrast,
            "level_low": float(low), "level_high": float(high)}


EXPORT_FORMATS = ('png', 'tiff16', 'svg')


def render_artistic(body: dict) -> dict:
    source = preview_source(str(body['path'])); a = _data(source)
    black, white = (float(body[k]) for k in ('black','white'))
    function, param = _stretch_settings(body)
    gains = np.asarray(body.get('gains',[1,1,1]), dtype=float)
    saturation = float(body.get('saturation',1)); blend = float(body.get('luminance',0))
    ha_strength = float(body.get('ha') or 0)
    if not all(np.isfinite([black,white,saturation,blend])) or white <= black:
        raise ValueError('Invalid image stretch')
    output_format = str(body.get('format') or 'png').lower()
    if output_format not in EXPORT_FORMATS:
        raise ValueError(f'Export format must be one of {", ".join(EXPORT_FORMATS)}')
    watermark = watermark_options(body.get('watermark'))
    # Author and copyright go into every saved file's own details, with or without a visible watermark.
    holder = ' '.join(str(body.get('copyright') if 'copyright' in body else
                          (watermark or {}).get('credit', '') or '').split())
    if len(holder) > 40 or not holder.isprintable():
        raise ValueError('Copyright holder must be at most 40 printable characters')
    star_mode = str(body.get('star_mode') or 'together')
    if star_mode not in STAR_MODES:
        raise ValueError(f'Star mode must be one of {", ".join(STAR_MODES)}')
    star_stretch = float(body.get('star_stretch', 2.0))
    star_brightness = float(body.get('star_brightness', 1.0))
    if not (STAR_STRETCH_RANGE[0] <= star_stretch <= STAR_STRETCH_RANGE[1]
            and STAR_BRIGHTNESS_RANGE[0] <= star_brightness <= STAR_BRIGHTNESS_RANGE[1]):
        raise ValueError('Star stretch must be from 0 to 4 and star brightness from 0 to 2')
    # Neutral sky: each channel's sky lifted to green's level, from the
    # preview-size image exactly as the viewer computes it.
    offsets = channel_sky_offsets(_small(a)) if body.get('neutral') and a.ndim == 3 else None
    stars = _stars_layer(source, a.shape) if star_mode != 'together' else None
    stars_white = 1.0
    if stars is not None:
        # The viewer works on the starless image (processed - stars) in these modes.
        stars_white = _stars_white(_small(stars))
        a = a - stars
    if offsets is not None:
        a = a - offsets.astype(np.float32)
    # Histogram equalization uses the cumulative histogram of the displayed
    # (preview-size) pixels, exactly as the viewer computes it.
    cdf = histogram_cdf((_small(a) - black) / (white - black)) if function == 'histeq' else None
    if gains.shape != (3,) or not np.all(np.isfinite(gains)) or np.any((gains < 0.1) | (gains > 3)) or not 0 <= saturation <= 2 or not 0 <= blend <= 1:
        raise ValueError('Invalid color settings')
    if not (np.isfinite(ha_strength) and 0 <= ha_strength <= HA_MAX_STRENGTH):
        raise ValueError(f'Hα strength must be from 0 to {HA_MAX_STRENGTH:g}')
    ha = _ha_line(source, a.shape) if ha_strength > 0 else None
    ha_luminance = None
    if ha is not None:
        line, header = ha
        a = a.copy()
        a[..., 0] += np.float32(ha_strength) * line
        a[..., 2] += np.float32(ha_strength * float(header.get('HABSCAL', 0.0))) * line  # Hβ share in blue
        ha_luminance = np.float32(ha_strength * float(header.get('HALSCAL', 1.0))) * line
    partial = ~np.all(np.isfinite(a), axis=-1) if a.ndim == 3 else None
    a = transfer(np.nan_to_num((a-black)/(white-black), nan=0), function, param, cdf)
    if a.ndim == 3:
        a *= gains
        gray = np.mean(a, axis=-1)
        a = gray[...,None] + saturation*(a-gray[...,None])
        lum_path = source.with_name('l_stack.fits')
        if blend and lum_path.exists():
            lum = _data(lum_path)
            lo, hi = float(body['lum_black']),float(body['lum_white'])
            if not np.isfinite([lo,hi]).all() or hi <= lo or lum.shape != a.shape[:2]:
                raise ValueError('Invalid luminance settings')
            lum_cdf = histogram_cdf((_small(lum) - lo) / (hi - lo)) if function == 'histeq' else None
            if ha_luminance is not None:
                lum = lum + ha_luminance
            lum = transfer(np.nan_to_num((lum-lo)/(hi-lo), nan=0), function, param, lum_cdf)
            a *= ((1-blend)+blend*lum/np.maximum(gray,1e-6))[...,None]
    if stars is not None and star_mode in ('separate', 'stars'):
        # Stars get their own gentle asinh stretch and are screen-blended over
        # the starless image, so the nebula can be stretched hard without
        # bloating them.
        shown = transfer(np.nan_to_num(stars / stars_white, nan=0), 'asinh', star_stretch) * star_brightness
        if shown.ndim == 3:
            shown = shown * gains
        a = 1.0 - (1.0 - np.clip(a, 0, 1)) * (1.0 - np.clip(shown, 0, 1)) if star_mode == 'separate' else shown
    a = np.clip(a,0,1)
    if partial is not None:
        a[partial] = 0  # areas missing a filter would otherwise export as false colour
    display = np.flipud(a)   # row 0 at the top, as image files store it
    name = 'artistic_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    metadata = file_metadata(holder, str(fits.getheader(source).get('OBJECT') or '').strip())
    # The watermark goes into the exported file only, never into the FITS data.
    if output_format == 'svg':
        # Full-resolution photo embedded losslessly; the watermark stays vector (sharp at any zoom).
        image_path = source.parent / (name + '.svg')
        write_svg(image_path, display, watermark, metadata=metadata)
    else:
        if watermark:
            apply_watermark(display, watermark)
        if output_format == 'tiff16':
            image_path = source.parent / (name + '.tif')
            write_tiff16(image_path, display, metadata)
        else:
            image_path = source.parent/(name+'.png')
            Image.fromarray(np.uint8(display*255)).save(image_path, pnginfo=_png_info(metadata))
    mark = ({'name': watermark['name'], 'subtitle': watermark['subtitle'], 'credit': watermark['credit_line'],
             'font': watermark_font_label(watermark)} if watermark else None)
    return {'png':str(image_path), 'file': str(image_path), 'format': output_format,
            'width':a.shape[1], 'height':a.shape[0], 'display_only':True, 'watermark': mark,
            'copyright': metadata.get('copyright')}


def _png_info(metadata: dict):
    """PNG text chunks for the file's details (Author, Copyright, Title, Software)."""
    from PIL.PngImagePlugin import PngInfo
    if not metadata:
        return None
    info = PngInfo()
    for key in ('title', 'author', 'copyright', 'software'):
        if metadata.get(key):
            info.add_text(key.capitalize(), metadata[key])   # falls back to UTF-8 iTXt when needed
    return info


def _tiff_ascii(text: str) -> bytes:
    """TIFF ASCII value: 7-bit text, NUL-terminated ('©' spelled out, accents dropped)."""
    import unicodedata
    text = text.replace('©', 'Copyright')
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore') + b'\x00'


def write_tiff16(path: Path, image: np.ndarray, metadata: dict | None = None) -> Path:
    """Uncompressed 16-bit baseline TIFF (grey or RGB) of values 0..1, for editing in other programs.
    ``metadata`` (see watermark.file_metadata) adds the Artist, Copyright and Software tags."""
    import struct
    data = np.ascontiguousarray(np.round(np.clip(np.nan_to_num(image), 0, 1) * 65535).astype('<u2'))
    height, width = data.shape[:2]
    samples = 3 if data.ndim == 3 else 1
    pixels = data.tobytes()
    image_offset = 8
    bits_offset = image_offset + len(pixels)
    bits = struct.pack('<' + 'H' * samples, *([16] * samples)) if samples > 1 else b''
    offset = bits_offset + len(bits)
    offset += offset % 2  # word-aligned
    texts = []   # (tag, bytes, offset): values longer than 4 bytes live outside the IFD
    for tag, key in ((270, 'title'), (305, 'software'), (315, 'author'), (33432, 'copyright')):
        if (metadata or {}).get(key):
            raw = _tiff_ascii(metadata[key])
            texts.append((tag, raw, offset))
            if len(raw) > 4:
                offset += len(raw) + len(raw) % 2
    ifd_offset = offset
    short, long_, ascii_ = 3, 4, 2
    entries = [
        (256, long_, 1, width), (257, long_, 1, height),
        (258, short, samples, bits_offset if samples > 1 else 16),
        (259, short, 1, 1), (262, short, 1, 2 if samples == 3 else 1),
        (273, long_, 1, image_offset), (277, short, 1, samples), (278, long_, 1, height),
        (279, long_, 1, len(pixels)), (284, short, 1, 1),
    ] + [(tag, ascii_, len(raw), raw if len(raw) <= 4 else at) for tag, raw, at in texts]
    entries.sort(key=lambda entry: entry[0])   # the IFD must list tags in ascending order
    with open(path, 'wb') as handle:
        handle.write(b'II*\x00' + struct.pack('<I', ifd_offset))
        handle.write(pixels)
        handle.write(bits)
        handle.write(b'\x00' * ((bits_offset + len(bits)) % 2))
        for _, raw, _ in texts:
            if len(raw) > 4:
                handle.write(raw + b'\x00' * (len(raw) % 2))
        handle.write(struct.pack('<H', len(entries)))
        for tag, kind, count, value in entries:
            if isinstance(value, bytes):
                packed = value.ljust(4, b'\x00')
            elif kind == short and count == 1:
                packed = struct.pack('<H', value) + b'\x00\x00'
            else:
                packed = struct.pack('<I', value)
            handle.write(struct.pack('<HHI', tag, kind, count) + packed)
        handle.write(struct.pack('<I', 0))
    return Path(path)
