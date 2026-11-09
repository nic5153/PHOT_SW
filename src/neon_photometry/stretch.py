"""Read-only FITS preview and full-resolution artistic rendering."""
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


def preview_source(preview_path: str) -> Path:
    path = Path(preview_path)
    names = {"aligned_stack_preview.png": "aligned_stack.fits",
             "variability_rms_preview.png": "variability_rms.fits",
             "variability_noise_ratio_preview.png": "variability_noise_ratio.fits",
             "lrgb_preview.png": "rgb_linear.fits"}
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


@lru_cache(maxsize=4)
def _preview(path: str, modified: int, created: int, size: int, lum_version: int) -> dict:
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
                  black=float(low), white=float(high), gamma=gamma, histogram=counts.tolist(), pixels=_encode(small))
    unit = str(fits.getheader(path).get('BUNIT', 'ADU')).strip()
    result['units'] = 'dimensionless' if unit.lower() in {'ratio', 'normalized', 'dimensionless'} else unit
    lum_path = Path(path).with_name('l_stack.fits')
    if a.ndim == 3 and lum_path.exists():
        lum = _data(lum_path)
        if lum.shape == a.shape[:2]:
            lum = _small(lum); valid = lum[np.isfinite(lum)]
            if valid.size:
                lo, hi = np.percentile(valid, [0.5,99.9]); hi = max(hi, lo + 1e-6)
                result.update(luminance=_encode(lum), lum_black=float(lo), lum_white=float(hi))
    return result


def preview_payload(preview_path: str, version: str = "") -> dict:
    source = preview_source(preview_path); stat = source.stat()
    lum_path = source.with_name('l_stack.fits')
    lum_version = lum_path.stat().st_mtime_ns if lum_path.exists() else 0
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


def render_artistic(body: dict) -> dict:
    source = preview_source(str(body['path'])); a = _data(source)
    black, white, gamma = (float(body[k]) for k in ('black','white','gamma'))
    gains = np.asarray(body.get('gains',[1,1,1]), dtype=float)
    saturation = float(body.get('saturation',1)); blend = float(body.get('luminance',0))
    if not all(np.isfinite([black,white,gamma,saturation,blend])) or white <= black or not 0.1 <= gamma <= 10:
        raise ValueError('Invalid image stretch')
    if gains.shape != (3,) or not np.all(np.isfinite(gains)) or np.any((gains < 0.1) | (gains > 3)) or not 0 <= saturation <= 2 or not 0 <= blend <= 1:
        raise ValueError('Invalid color settings')
    partial = ~np.all(np.isfinite(a), axis=-1) if a.ndim == 3 else None
    a = np.nan_to_num(np.clip((a-black)/(white-black),0,1), nan=0)**(1/gamma)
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
            lum = np.nan_to_num(np.clip((lum-lo)/(hi-lo),0,1),nan=0)**(1/gamma)
            a *= ((1-blend)+blend*lum/np.maximum(gray,1e-6))[...,None]
    a = np.clip(a,0,1)
    if partial is not None:
        a[partial] = 0  # areas missing a filter would otherwise export as false colour
    name = 'artistic_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    image_path = source.parent/(name+'.png')
    Image.fromarray(np.uint8(np.flipud(a)*255)).save(image_path)
    return {'png':str(image_path), 'width':a.shape[1], 'height':a.shape[0], 'display_only':True}
