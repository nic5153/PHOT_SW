"""WCS-backed links to external star identification and catalog services."""
import math
import re
import warnings
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from .stretch import _read_region, preview_source


def parse_sky_coordinates(ra_text: str, dec_text: str) -> SkyCoord:
    """RA/Dec typed by a person: sexagesimal (hours for RA) or decimal degrees.

    Accepts '00:42:44.3', '00 42 44.3', '0h42m44.3s' or '10.6846' for RA and
    '+41:16:09', '41 16 09', '+41d16m09s' or '41.269' for Dec (ICRS/J2000).
    """
    ra_text, dec_text = str(ra_text).strip(), str(dec_text).strip()
    if not ra_text or not dec_text:
        raise ValueError('Enter both RA and Dec')
    decimal = re.compile(r'^[+-]?\d+(\.\d*)?$')
    try:
        if decimal.match(ra_text) and decimal.match(dec_text):
            coordinate = SkyCoord(float(ra_text) * u.deg, float(dec_text) * u.deg, frame='icrs')
        else:
            ra_unit = u.deg if decimal.match(ra_text) else u.hourangle
            coordinate = SkyCoord(ra_text, dec_text, unit=(ra_unit, u.deg), frame='icrs')
    except (ValueError, u.UnitsError) as exc:
        raise ValueError(f'Could not read the coordinates ({exc}). Use e.g. 00:42:44.3 +41:16:09 or 10.6846 41.2692') from exc
    if not (0 <= coordinate.ra.deg < 360 and -90 <= coordinate.dec.deg <= 90):
        raise ValueError('RA must be 0-360 deg (0-24 h) and Dec -90 to +90 deg')
    return coordinate


def _snap(path: Path, x: float, y: float, radius: float) -> dict:
    """Nearest significant peak within radius, centroided; the exact position if none stands out."""
    half = int(math.ceil(radius)) + 8
    x0, y0 = int(round(x)) - half, int(round(y)) - half
    region, _ = _read_region(path, x0, y0, x0 + 2 * half + 1, y0 + 2 * half + 1)
    x0, y0 = max(0, x0), max(0, y0)
    finite = np.isfinite(region)
    if finite.sum() < 25:
        return {'snapped': False, 'reason': 'no data around the position'}
    level = float(np.median(region[finite]))
    noise = float(1.4826 * np.median(np.abs(region[finite] - level))) or 1.0
    image = np.where(finite, region - level, 0.0)
    yy, xx = np.mgrid[y0:y0 + region.shape[0], x0:x0 + region.shape[1]]
    near = np.hypot(xx - x, yy - y) <= radius
    if not near.any():
        return {'snapped': False, 'reason': 'position is off the image'}
    candidates = np.where(near, image, -np.inf)
    iy, ix = np.unravel_index(np.argmax(candidates), image.shape)
    peak = float(image[iy, ix])
    if peak < 5 * noise:
        return {'snapped': False, 'peak_sigma': peak / noise,
                'reason': f'no star brighter than 5 sigma within {radius:g} px; kept the exact coordinate (forced position)'}
    r = 2
    patch = np.clip(image[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1], 0, None)
    py, px = np.mgrid[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1]
    total = float(patch.sum())
    cx = float((patch * px).sum() / total) + x0 if total > 0 else float(ix + x0)
    cy = float((patch * py).sum() / total) + y0 if total > 0 else float(iy + y0)
    return {'snapped': True, 'x': cx, 'y': cy, 'peak_sigma': peak / noise, 'offset_px': math.hypot(cx - x, cy - y)}


def sky_position(body: dict) -> dict:
    """Pixel position of typed RA/Dec on the solved reference stack, optionally snapped to a star."""
    source = preview_source(str(body['path']))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        header = fits.getheader(source)
        wcs = WCS(header).celestial
    coordinate = parse_sky_coordinates(body.get('ra', ''), body.get('dec', ''))
    x, y = (float(v) for v in wcs.world_to_pixel(coordinate))
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    if not (np.isfinite([x, y]).all() and 0 <= x < width and 0 <= y < height):
        raise ValueError(f'RA {coordinate.ra.deg:.5f}, Dec {coordinate.dec.deg:+.5f} is outside this field '
                         f'(pixel {x:.0f}, {y:.0f} of {width}x{height})')
    result = {'requested_ra': float(coordinate.ra.deg), 'requested_dec': float(coordinate.dec.deg),
              'requested_x': x, 'requested_y': y, 'x': x, 'y': y, 'snapped': False}
    if body.get('snap'):
        snap = _snap(source, x, y, float(body.get('snap_radius', 4.0)))
        result['snap'] = snap
        if snap.get('snapped'):
            result.update(x=snap['x'], y=snap['y'], snapped=True)
    final = star_position({'path': body['path'], 'x': result['x'], 'y': result['y']})
    scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600
    offset = SkyCoord(final['ra'] * u.deg, final['dec'] * u.deg).separation(coordinate).arcsec
    return dict(final, **{k: v for k, v in result.items() if k not in ('x', 'y')}, x=result['x'], y=result['y'],
                pixel_scale_arcsec=scale, offset_arcsec=float(offset),
                ra_hms=coordinate.ra.to_string(unit=u.hourangle, sep=':', precision=2, pad=True),
                dec_dms=coordinate.dec.to_string(unit=u.deg, sep=':', precision=1, alwayssign=True, pad=True))


def star_position(body: dict) -> dict:
    source = preview_source(str(body['path']))
    header = fits.getheader(source)
    x,y=float(body['x']),float(body['y'])
    if not np.isfinite([x,y]).all() or not 0 <= x < header['NAXIS1'] or not 0 <= y < header['NAXIS2']:
        raise ValueError('Selected pixel is outside the image')
    sky=WCS(header).celestial.pixel_to_world(x,y).icrs
    ra,dec=float(sky.ra.deg),float(sky.dec.deg)
    if not np.isfinite([ra,dec]).all():
        raise ValueError('WCS did not return a valid sky position')
    position=f'{ra:.8f} {dec:+.8f}'
    def vizier(catalog):
        return 'https://vizier.cds.unistra.fr/viz-bin/VizieR?' + urlencode({'-source':catalog,'-c':position,'-c.rs':10})
    return {'ra':ra,'dec':dec,'x':x,'y':y,
            'aladin':'https://aladin.cds.unistra.fr/AladinLite/?'+urlencode({'target':position,'fov':0.05,'survey':'P/DSS2/color'}),
            'apass':vizier('II/336/apass9'),'vsx':vizier('B/vsx/vsx'),
            'vsp':'https://apps.aavso.org/vsp/photometry/?'+urlencode({'ra':ra,'dec':dec,'fov':60,'maglimit':16}),
            'note':'Inspect the positional match and catalog epoch. No VSX match does not establish that a star is non-variable. Use VSP reference magnitudes and an independent check star.'}
