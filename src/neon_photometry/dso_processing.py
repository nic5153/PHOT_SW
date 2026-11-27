"""DSO image processing after stacking: from calibrated channel stacks to a finished image.

Every step works on linear data and is recorded in ``processing.json`` beside
the result, so the image can be reproduced. In order:

1. crop to the area every filter covers (dither and rotation edges);
2. background extraction: a smooth surface fitted to star- and nebula-free
   sky is subtracted from each channel, so gradients go and the sky is neutral;
3. colour calibration: channel scales that make stars of solar colour white,
   from Gaia DR3 BP-RP colours of the field's isolated stars ("gaia", needs a
   plate solution and, once per field, the network) or the average star
   ("stars"). The Gaia colours also check the channel order (swapped filters
   reverse the colour trends, which no scale can fix), and every star's
   calibrated colour is plotted against its BP-RP in star_colours.png;
4. Hα added to red (with its Balmer Hβ share in blue, and to luminance);
5. deconvolution: Richardson-Lucy with the field's own PSF (measured from its
   stars) on L or each channel, kept to where there is signal and kept from
   digging dark rings;
6. LRGB: detail and signal-to-noise from L, colour from RGB;
7. SCNR: green cast removal (average-neutral);
8. star separation (for a starless image or star edits): each star is
   modelled and subtracted into a star layer, so starless + stars = image;
9. noise reduction and sharpening in a wavelet (à trous) decomposition, on
   the starless image when stars were separated;
10. star edits: on the star layer, smaller stars, weaker halos and more star
    colour; without separation, star reduction scales down the compact part
    of stars so nebulae stand out.

The stack FITS are never changed; the result goes to imaging/processed/.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import convolve1d, gaussian_filter, grey_opening, maximum_filter

from .fitsio import header_has_wcs, read_fits, write_fits
from .imaging import (
    _aperture_fluxes, _clipped_sky, _median_fwhm, _robust_sigma, flatten_background, star_flux_ratio,
)
from .stretch import auto_stretches, transfer
from .variability import detect_stack_sources

PROCESS_DEFAULTS = {
    "crop": True,
    "background": "order2",       # off | plane | order2 | order3
    "color": "gaia",              # off | stars | gaia (falls back to stars)
    "channel_check": True,        # gaia: reorder R/G/B when star colours show swapped filters
    "ha_strength": None,          # None: the strength the colour build used; 0: no Hα
    "deconvolution": 0.0,         # 0..1 blend of Richardson-Lucy deconvolution
    "deconv_iterations": 15,      # Richardson-Lucy iterations (5..60)
    "lrgb_weight": 1.0,           # 0..1: how much detail comes from L
    "scnr": 0.0,                  # 0..1 green removal
    "noise_reduction": 0.5,       # 0..1
    "colour_noise": 0.5,          # 0..1 colour (chroma) noise reduction in the sky
    "sharpen": 0.0,               # 0..1
    "starless": False,            # separate a star layer from a starless image
    "star_reduction": 0.0,        # 0..1 smaller stars
    "halo_reduction": 0.0,        # 0..1 weaker star wings and halos (star layer)
    "star_saturation": 0.0,       # 0..1 more star colour (star layer)
}
BACKGROUND_ORDERS = {"off": None, "plane": 1, "order2": 2, "order3": 3, "mesh": None}
COVERAGE_CROP = 0.97     # crop to pixels seen by at least this fraction of the frames
MESH_BLOCKS = 10         # mesh background: blocks across the short side
MESH_MIN_SKY = 0.5       # ... a block needs this fraction of sky pixels to be measured
COLOR_METHODS = ("off", "stars", "gaia")
SOLAR_BP_RP = 0.82            # Gaia BP-RP of a G2V star (the Sun)
GAIA_MIN_STARS = 10
GAIA_COLOUR_LIMIT = 16.0      # G magnitude limit of the colour-calibration stars
GAIA_CACHE = "gaia_colour_stars.npz"
STAR_COLOUR_PLOT = "star_colours.png"
WAVELET_SCALES = 4
NOISE_THRESHOLDS = (3.0, 2.0, 1.0, 0.5)   # x sigma per wavelet scale at noise reduction 1
B3 = np.asarray([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
PROCESSED_DIR = "processed"
PROCESSED_NAME = "processed.fits"
PROCESSED_PREVIEW = "processed_preview.png"
STARLESS_NAME = "processed_starless.fits"
STARS_NAME = "processed_stars.fits"


def process_options(options: dict | None) -> dict[str, object]:
    """Validated processing options with defaults."""
    merged = {**PROCESS_DEFAULTS, **{key: value for key, value in (options or {}).items() if key in PROCESS_DEFAULTS}}
    merged["crop"] = bool(merged["crop"])
    merged["starless"] = bool(merged["starless"])
    merged["channel_check"] = bool(merged["channel_check"])
    if merged["background"] not in BACKGROUND_ORDERS:
        raise ValueError(f"Background extraction must be one of {', '.join(BACKGROUND_ORDERS)}")
    if merged["color"] not in COLOR_METHODS:
        raise ValueError(f"Colour calibration must be one of {', '.join(COLOR_METHODS)}")
    try:
        merged["deconv_iterations"] = int(merged["deconv_iterations"])
    except (TypeError, ValueError):
        raise ValueError("Deconvolution iterations must be a whole number from 5 to 60") from None
    if not 5 <= merged["deconv_iterations"] <= 60:
        raise ValueError("Deconvolution iterations must be a whole number from 5 to 60")
    limits = {"lrgb_weight": 1.0, "scnr": 1.0, "noise_reduction": 1.0, "colour_noise": 1.0, "sharpen": 1.0,
              "star_reduction": 1.0,
              "ha_strength": 5.0, "deconvolution": 1.0, "halo_reduction": 1.0, "star_saturation": 1.0}
    for key, high in limits.items():
        if merged[key] is None:
            continue
        try:
            merged[key] = float(merged[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key.replace('_', ' ')} must be a number from 0 to {high:g}") from None
        if not (np.isfinite(merged[key]) and 0.0 <= merged[key] <= high):
            raise ValueError(f"{key.replace('_', ' ')} must be a number from 0 to {high:g}")
    return merged


# --- steps -----------------------------------------------------------------

def mesh_sky_mask(planes: np.ndarray) -> np.ndarray:
    """Sky pixels (True) shared by every channel: stars and their wings left out, from the summed brightness."""
    brightness = np.nanmean(planes, axis=0)
    valid = np.isfinite(brightness)
    filled = np.where(valid, brightness, np.float32(np.nanmedian(brightness[::7, ::7]))).astype(np.float32)
    noise = box_noise(np.where(valid, filled, np.nan))
    local = gaussian_filter(filled, 1.0) - gaussian_filter(filled, 24.0)
    stars = maximum_filter(local > 2.5 * max(noise, 1e-9) / 1.7, size=7)
    return valid & ~stars


def mesh_background(plane: np.ndarray, sky: np.ndarray, block: int) -> np.ndarray:
    """Smooth sky surface following patchy light: star-masked block medians, filled, smoothed and interpolated.

    Unlike a polynomial it follows lumps a few blocks across, so it also
    removes real diffuse light of that size: for star fields, not nebulae.
    """
    from scipy.ndimage import map_coordinates, median_filter as grid_median
    height, width = plane.shape
    rows, columns = max(int(round(height / block)), 1), max(int(round(width / block)), 1)
    # Block edges spread over the whole image, so no edge strip is left to extrapolation.
    row_edges = np.linspace(0, height, rows + 1).round().astype(int)
    column_edges = np.linspace(0, width, columns + 1).round().astype(int)
    grid = np.full((rows, columns), np.nan)
    sky_count = np.zeros((rows, columns))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(rows):
            for j in range(columns):
                cell = (slice(row_edges[i], row_edges[i + 1]), slice(column_edges[j], column_edges[j + 1]))
                values = plane[cell][sky[cell]]
                sky_count[i, j] = values.size / max(sky[cell].size, 1)
                if values.size:
                    grid[i, j] = np.nanmedian(values)
    # Blocks mostly under stars (cluster cores) carry the cluster's own unresolved
    # light; blocks brighter than their neighbourhood likewise. Both are filled
    # from the neighbours instead, so the cores keep their glow.
    grid[sky_count < MESH_MIN_SKY] = np.nan
    if np.isfinite(grid).sum() >= 9:
        from scipy.ndimage import generic_filter
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            local = generic_filter(grid, np.nanmedian, size=5, mode="nearest")
        excess = grid - local
        spread = _robust_sigma(excess[np.isfinite(excess)])
        grid[excess > 2.5 * max(spread, 1e-6)] = np.nan
    if not np.isfinite(grid).any():
        return np.full(plane.shape, np.float32(np.nanmedian(plane)), dtype=np.float32)
    # Blocks with too little sky (cluster cores, big stars) are filled from their neighbours.
    for _ in range(max(rows, columns)):
        missing = ~np.isfinite(grid)
        if not missing.any():
            break
        weight = gaussian_filter(np.isfinite(grid).astype(np.float32), 1.0)
        total = gaussian_filter(np.nan_to_num(grid), 1.0)
        grid = np.where(missing & (weight > 0.05), total / np.maximum(weight, 1e-6), grid)
    grid = gaussian_filter(grid_median(grid, size=3, mode="nearest"), 0.7, mode="nearest").astype(np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return map_coordinates(grid, [(yy + 0.5) * rows / height - 0.5, (xx + 0.5) * columns / width - 0.5],
                           order=3, mode="nearest").astype(np.float32)


def colour_noise_reduction(planes: np.ndarray, amount: float,
                           stars: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Colour (chroma) noise reduction: brightness kept, colour smoothed and neutral where there is only noise.

    The image is split into brightness Y (the channel mean) and colour
    differences (each channel minus Y). In the sky the differences are
    averaged over 1 + 5 x amount pixels, from sky pixels only, so stars do not
    bleed colour into it, and faded towards neutral (fully from amount 0.5)
    where the smoothed brightness is within a few pixel-noise sigma of the
    sky. Star pixels
    (``stars``, 0..1) keep their own colour, and Y, which carries the detail,
    is not touched.
    """
    valid = np.all(np.isfinite(planes), axis=0)
    filled = np.where(valid, planes, 0.0).astype(np.float32)
    brightness = filled.mean(axis=0)
    chroma = filled - brightness[None]
    if stars is None:
        stars = np.zeros(brightness.shape, np.float32)
    # The soft star mask is below 1 even in small stars' cores: widen and saturate
    # it so every star keeps all of its own colour.
    stars = np.clip(2.0 * maximum_filter(np.asarray(stars, np.float32), size=5), 0.0, 1.0)
    weight = ((1.0 - stars) * valid).astype(np.float32)
    sigma = 1.0 + 5.0 * amount
    norm = np.maximum(gaussian_filter(weight, sigma), 1e-6)
    smooth = np.stack([gaussian_filter(channel * weight, sigma) for channel in chroma]) / norm
    smooth_y = gaussian_filter(brightness * weight, sigma) / norm
    sky = (stars < 0.1) & valid
    level = float(np.median(smooth_y[sky][::7])) if sky.any() else 0.0
    # Judged against the pixel noise: light that is within a pixel's noise
    # (faint unresolved stars in a Milky Way field, gradients' leftovers) has
    # no colour a viewer can trust, while diffuse glow and nebulae well above
    # it keep theirs. 0 at the noise level, 1 from 4 sigma up.
    noise = box_noise(np.where(valid, brightness, np.nan))
    signal = np.clip((smooth_y - level - 1.0 * noise) / (3.0 * max(noise, 1e-9)), 0.0, 1.0)
    fade = min(1.0, 2.0 * amount)          # from 0.5 up, noise-level sky is fully neutral
    sky_chroma = smooth * (1.0 - fade + fade * signal)
    # A star has one colour over all its pixels: its flux-weighted colour (each
    # channel's light over the brightness, around the pixel, star pixels only)
    # replaces the per-pixel one, which takes the colour speckle out of faint
    # stars without spreading a bright core's colour difference into its wings.
    star_weight = (stars * valid).astype(np.float32)
    star_norm = np.maximum(gaussian_filter(star_weight, 1.5), 1e-6)
    star_light = gaussian_filter(brightness * star_weight, 1.5)
    ratios = np.stack([gaussian_filter(channel * star_weight, 1.5) for channel in filled]) / np.maximum(star_light, 1e-6)
    bright_enough = star_light / star_norm > 2.0 * max(noise, 1e-9)
    # Stars at the noise level: their colour differences averaged over their pixels.
    faint_chroma = np.stack([gaussian_filter(channel * star_weight, 1.5) for channel in chroma]) / star_norm
    star_chroma = np.where(bright_enough, brightness[None] * (ratios - 1.0), faint_chroma)
    result = brightness[None] + stars * star_chroma + (1.0 - stars) * sky_chroma
    result = np.where(valid, result, np.nan).astype(np.float32)
    return result, {"smoothing_px": round(sigma, 2), "neutral_fraction": round(float(np.mean(signal[sky] < 0.5)), 3)}


def crop_box(planes: list[np.ndarray]) -> tuple[int, int, int, int]:
    """Largest box (y0, y1, x0, x1), found by trimming edges, inside which every plane has data."""
    covered = np.all([np.isfinite(plane) for plane in planes], axis=0)
    y0, y1, x0, x1 = 0, covered.shape[0], 0, covered.shape[1]
    while y1 - y0 > 16 and x1 - x0 > 16:
        box = covered[y0:y1, x0:x1]
        missing = {"top": int((~box[0]).sum()), "bottom": int((~box[-1]).sum()),
                   "left": int((~box[:, 0]).sum()), "right": int((~box[:, -1]).sum())}
        edge, count = max(missing.items(), key=lambda item: item[1] / (box.shape[1] if item[0] in ("top", "bottom")
                                                                        else box.shape[0]))
        if count == 0:
            break
        if edge == "top":
            y0 += 1
        elif edge == "bottom":
            y1 -= 1
        elif edge == "left":
            x0 += 1
        else:
            x1 -= 1
    return y0, y1, x0, x1


def color_scales_from_stars(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> tuple[float, float, dict]:
    """Scales for R and B that make the median star white (G unchanged)."""
    red_ratio, red_stars = star_flux_ratio(red, green)
    blue_ratio, blue_stars = star_flux_ratio(blue, green)
    if not red_ratio or not blue_ratio:
        raise ValueError("too few unsaturated stars to balance colour")
    return 1.0 / red_ratio, 1.0 / blue_ratio, {"method": "stars", "stars": min(red_stars, blue_stars)}


def _gaia_cone(header: fits.Header, shape: tuple[int, int]) -> tuple[object, float, float, float]:
    """Celestial WCS of the image, and the centre (deg) and radius (arcmin) of a cone over all of it."""
    from astropy.wcs import WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wcs = WCS(header).celestial
    height, width = shape
    centre = wcs.all_pix2world([[width / 2, height / 2]], 0)[0]
    corners = wcs.all_pix2world([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]], 0)
    radius = max(_separation_deg(centre[0], centre[1], ra, dec) for ra, dec in corners) * 60.0
    return wcs, float(centre[0]), float(centre[1]), float(radius)


def _separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    ra1, dec1, ra2, dec2 = np.radians([ra1, dec1, ra2, dec2])
    cosine = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _gaia_stars(header: fits.Header, shape: tuple[int, int],
                cache: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel positions, BP-RP colours and G magnitudes of Gaia DR3 stars (G < 16) in the field.

    With ``cache``, the catalogue rows are kept there and reused while the
    field stays inside the cached cone (reprocessing needs no network).
    """
    from .finder import _vizier
    wcs, ra, dec, radius = _gaia_cone(header, shape)
    radius = min(radius * 1.02, 120.0)
    rows = None
    if cache is not None and cache.exists():
        try:
            with np.load(cache) as saved:
                cone = saved["cone"]
                if (_separation_deg(ra, dec, cone[0], cone[1]) * 60.0 + radius <= cone[2]
                        and float(saved["limit"]) == GAIA_COLOUR_LIMIT):
                    rows = {name: np.asarray(saved[name], float) for name in ("ra", "dec", "gmag", "bp_rp")}
        except (OSError, KeyError, ValueError):
            rows = None
    if rows is None:
        table = _vizier("I/355/gaiadr3", ra, dec, radius, "RA_ICRS DE_ICRS Gmag BP-RP",
                        {"Gmag": f"<{GAIA_COLOUR_LIMIT:g}"})
        rows = {"ra": np.asarray(table["RA_ICRS"], float), "dec": np.asarray(table["DE_ICRS"], float),
                "gmag": np.ma.filled(np.ma.asarray(table["Gmag"], float), np.nan),
                "bp_rp": np.ma.filled(np.ma.asarray(table["BP-RP"], float), np.nan)}
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, cone=np.asarray([ra, dec, radius]), limit=GAIA_COLOUR_LIMIT, **rows)
    positions = wcs.all_world2pix(np.column_stack([rows["ra"], rows["dec"]]), 0)
    keep = np.isfinite(rows["bp_rp"]) & np.all(np.isfinite(positions), axis=1)
    return positions[keep], rows["bp_rp"][keep], rows["gmag"][keep]


# --- star colour reference ---------------------------------------------------
# What colour a star of a given Gaia BP-RP should have: the blackbody with
# that BP-RP (Gaia BP ~330-680 nm, RP ~630-1050 nm), seen through ideal
# 600-700 (R), 500-600 (G) and 400-500 nm (B) filters, in photons, with the
# Sun's colour white. Real stars differ from blackbodies by ~0.1 in these
# log ratios (line blanketing, molecular bands in M stars), so the reference
# is used to check the channel order and to show the calibration, while the
# white point comes from the field's own stars near solar colour.
_HC_OVER_K = 1.438777e7      # nm K
_BANDS_NM = {"R": (600.0, 700.0), "G": (500.0, 600.0), "B": (400.0, 500.0), "BP": (330.0, 680.0), "RP": (630.0, 1050.0)}
SOLAR_TEMPERATURE = 5772.0


def _blackbody_photons(temperature: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    wavelengths = np.arange(band[0], band[1] + 0.5, 2.0)
    temperature = np.asarray(temperature, dtype=float)[:, None]
    return np.trapezoid(wavelengths ** -4.0 / np.expm1(_HC_OVER_K / (wavelengths * temperature)), wavelengths, axis=1)


@lru_cache(maxsize=1)
def _reference_colour_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    temperatures = np.concatenate([np.geomspace(40000.0, 1400.0, 400), [SOLAR_TEMPERATURE]])
    photons = {name: _blackbody_photons(temperatures, band) for name, band in _BANDS_NM.items()}
    bp_rp = -2.5 * np.log10(photons["BP"] / photons["RP"])
    red, blue = np.log(photons["R"] / photons["G"]), np.log(photons["B"] / photons["G"])
    bp_rp, red, blue = bp_rp - bp_rp[-1] + SOLAR_BP_RP, red - red[-1], blue - blue[-1]
    order = np.argsort(bp_rp[:-1])
    return bp_rp[:-1][order], red[:-1][order], blue[:-1][order]


def reference_star_colours(bp_rp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ln(R/G) and ln(B/G) a star of this Gaia BP-RP should have once calibrated (0, 0 at solar colour)."""
    table_bp_rp, red, blue = _reference_colour_table()
    x = np.clip(np.asarray(bp_rp, dtype=float), table_bp_rp[0], table_bp_rp[-1])
    return np.interp(x, table_bp_rp, red), np.interp(x, table_bp_rp, blue)


def measure_gaia_star_colours(planes: np.ndarray, header: fits.Header, catalog=_gaia_stars) -> dict[str, object]:
    """Aperture fluxes of Gaia stars in each plane: isolated, unsaturated stars only.

    A star with a catalogued neighbour less than 2.5 mag fainter inside its
    sky annulus is left out (in a cluster their light mixes); so is a star
    whose peak reaches 85% of a plane's maximum in any plane.
    """
    found = catalog(header, planes.shape[1:])
    positions, colours = np.asarray(found[0], float).reshape(-1, 2), np.asarray(found[1], float)
    gmag = np.asarray(found[2], float) if len(found) > 2 else None
    height, width = planes.shape[1:]
    filled = [np.where(np.isfinite(plane), plane, 0.0).astype(np.float32) for plane in planes]
    detection = np.mean(filled, axis=0)
    stars = np.asarray([(source["x"], source["y"]) for source in detect_stack_sources(
        detection - gaussian_filter(detection, 12.0), limit=200, threshold_sigma=10.0)], dtype=float).reshape(-1, 2)
    fwhm = _median_fwhm(detection, stars) if len(stars) else None
    radius = float(np.clip(2.0 * (fwhm or 3.0), 4.0, 12.0))
    radii = (radius, radius + 3.0, radius + 3.0 + max(5.0, radius))
    margin = radii[2] + 2
    inside = ((positions[:, 0] > margin) & (positions[:, 0] < width - 1 - margin)
              & (positions[:, 1] > margin) & (positions[:, 1] < height - 1 - margin))
    crowded = np.zeros(len(positions), bool)
    if gmag is not None and len(positions) > 1:
        from scipy.spatial import cKDTree
        for index, neighbours in enumerate(cKDTree(positions).query_ball_point(positions, radii[2])):
            crowded[index] = any(other != index and gmag[other] < gmag[index] + 2.5 for other in neighbours)
    rows = np.clip(np.round(positions[:, 1]).astype(int), 0, height - 1)
    cols = np.clip(np.round(positions[:, 0]).astype(int), 0, width - 1)
    saturated = np.zeros(len(positions), bool)
    for plane in filled:
        saturated |= plane[rows, cols] >= 0.85 * float(np.max(plane))
    candidates = inside & ~crowded & ~saturated
    flux = np.full((len(planes), len(positions)), np.nan)
    for index, plane in enumerate(filled):
        flux[index, candidates] = _aperture_fluxes(plane, positions[candidates], radii)
    good = candidates & np.all(np.isfinite(flux) & (flux > 0), axis=0)
    return {"bp_rp": colours[good], "flux": flux[:, good], "positions": positions[good],
            "gmag": gmag[good] if gmag is not None else None, "catalogued": int(inside.sum()),
            "crowded": int((inside & crowded).sum()), "saturated": int((inside & saturated).sum()),
            "aperture": radii}


# Channel orders tested against the reference colours: plane index for R, G, B.
CHANNEL_ORDERS = {"labelled": (0, 1, 2), "swap_rg": (1, 0, 2), "swap_gb": (0, 2, 1), "swap_rb": (2, 1, 0)}
CHANNEL_CHECK_RATIO = 2.0      # the best order must fit this many times better than the order recorded
CHANNEL_CHECK_SCATTER = 0.25   # ... and fit the reference to within this (ln units)
CHANNEL_CHECK_MIN_STARS = 30


def _colour_scatter(bp_rp: np.ndarray, flux: np.ndarray, order: tuple[int, int, int]) -> float:
    """Scatter of the measured colours about the reference, free channel gains (ln units)."""
    red, blue = reference_star_colours(bp_rp)
    measured_red = np.log(flux[order[0]] / flux[order[1]])
    measured_blue = np.log(flux[order[2]] / flux[order[1]])
    return float(np.hypot(_robust_sigma(measured_red - red), _robust_sigma(measured_blue - blue)))


def check_channel_order(bp_rp: np.ndarray, flux: np.ndarray) -> dict[str, object]:
    """Which assignment of the planes to R, G, B makes the stars' colours follow their Gaia colours.

    Redder stars (larger BP-RP) must have more R relative to G and less B
    relative to G; swapped filters reverse a trend, which no channel gain can
    undo. Decisive only when the best order fits ``CHANNEL_CHECK_RATIO`` times
    better than the recorded one, with enough stars over a range of colours.
    """
    scatter = {name: _colour_scatter(bp_rp, flux, order) for name, order in CHANNEL_ORDERS.items()}
    best = min(scatter, key=scatter.get)
    spread = float(np.subtract(*np.percentile(bp_rp, [90, 10]))) if len(bp_rp) else 0.0
    decisive = (best != "labelled" and len(bp_rp) >= CHANNEL_CHECK_MIN_STARS and spread >= 0.5
                and scatter[best] <= CHANNEL_CHECK_SCATTER
                and scatter["labelled"] >= CHANNEL_CHECK_RATIO * scatter[best])
    return {"best": best, "decisive": bool(decisive), "scatter": {k: round(v, 4) for k, v in scatter.items()},
            "stars": int(len(bp_rp)), "colour_spread": round(spread, 3)}


def color_scales_from_gaia(red: np.ndarray, green: np.ndarray, blue: np.ndarray, header: fits.Header,
                           catalog=_gaia_stars, measured: dict | None = None) -> tuple[float, float, dict]:
    """Scales for R and B that make a star of solar colour (Gaia BP-RP 0.82) white.

    Each star's ln(R/G) and ln(B/G) less the reference colour for its BP-RP
    is fitted as a straight line in BP-RP (3-sigma clipped), using stars
    within 0.7 of solar colour when there are enough; the line at the solar
    colour gives the scale. The reference takes out the curvature of the
    colour trend, and the line its remaining tilt (the filters' own passbands).
    """
    if measured is None:
        measured = measure_gaia_star_colours(np.stack([red, green, blue]), header, catalog)
    colours, flux = measured["bp_rp"], measured["flux"]
    if len(colours) < GAIA_MIN_STARS:
        raise ValueError(f"only {len(colours)} isolated, unsaturated Gaia stars measured "
                         f"({measured['catalogued']} catalogued in the field)")
    near = np.abs(colours - SOLAR_BP_RP) <= 0.7
    use = near if near.sum() >= GAIA_MIN_STARS else np.ones(len(colours), bool)
    reference = dict(zip(("R", "B"), reference_star_colours(colours)))
    scales, residuals = {}, {}
    for index, name in ((0, "R"), (2, "B")):
        offset = np.log(flux[index] / flux[1]) - reference[name]
        x, y = colours[use] - SOLAR_BP_RP, offset[use]
        keep = np.ones(len(x), bool)
        slope, intercept = 0.0, float(np.median(y))
        for _ in range(6):
            slope, intercept = np.polyfit(x[keep], y[keep], 1)
            residual = y - (slope * x + intercept)
            sigma = _robust_sigma(residual[keep])
            updated = np.abs(residual) <= 3.0 * max(sigma, 1e-6)
            if updated.sum() < GAIA_MIN_STARS or np.array_equal(updated, keep):
                break
            keep = updated
        scales[name] = float(np.exp(-intercept))
        residuals[name] = round(_robust_sigma(offset - intercept), 4)
    info = {"method": "gaia", "stars": int(len(colours)), "fit_stars": int(use.sum()),
            "catalogued": measured["catalogued"], "crowded": measured["crowded"],
            "saturated": measured["saturated"], "scatter": residuals}
    return scales["R"], scales["B"], info


def _apply_channel_check(planes: np.ndarray, measured: dict, options: dict, has_ha: bool,
                         log) -> tuple[np.ndarray, dict, dict]:
    """Reorder the planes when the Gaia check finds swapped filters (and the option allows it)."""
    check = check_channel_order(measured["bp_rp"], measured["flux"])
    if not check["decisive"]:
        return planes, measured, {**check, "applied": False}
    order = list(CHANNEL_ORDERS[check["best"]])
    swapped = {"swap_rg": "R and G", "swap_gb": "G and B", "swap_rb": "R and B"}[check["best"]]
    evidence = (f"star colours fit Gaia with scatter {check['scatter'][check['best']]:.2f} with {swapped} swapped, "
                f"{check['scatter']['labelled']:.2f} as recorded ({check['stars']} stars)")
    if not options["channel_check"]:
        log(f"WARNING: DSO processing: the {swapped} stacks look swapped ({evidence}); left as recorded because "
            "the channel check is off")
        return planes, measured, {**check, "applied": False}
    log(f"WARNING: DSO processing: the {swapped} stacks are swapped ({evidence}): the frames recorded under one "
        "filter name were taken through the other filter, so the filter wheel's slot names likely do not match "
        f"the filters in it. Using them the other way round here; to fix the stacks themselves, rebuild with "
        f"Channels 'Swap {swapped.replace(' and ', ' ↔ ')}'" + (" (the Hα blend was built with the wrong red "
                                                                  "continuum and needs that rebuild too)"
                                                                  if has_ha and "R" in swapped else "") + ".")
    return planes[order], {**measured, "flux": measured["flux"][order]}, {**check, "applied": True}


def write_star_colour_plot(path: Path, measured: dict, red_scale: float, blue_scale: float,
                           order: tuple[int, int, int] = (0, 1, 2), note: str = "") -> Path | None:
    """Calibrated star colours against Gaia BP-RP, beside the reference a star of each BP-RP should have."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return None
    colours, flux = measured["bp_rp"], measured["flux"]
    curve = np.linspace(max(-0.5, float(np.min(colours)) - 0.1), min(4.5, float(np.max(colours)) + 0.1), 200)
    reference = reference_star_colours(curve)
    values = (np.log(red_scale * flux[order[0]] / flux[order[1]]), np.log(blue_scale * flux[order[2]] / flux[order[1]]))
    with plt.rc_context({"font.size": 10, "axes.linewidth": 0.8}):
        figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=120, sharex=True)
        for axis, value, line, label, colour in zip(axes, values, reference, ("ln(R/G)", "ln(B/G)"),
                                                    ("#c0392b", "#2c6fbb")):
            axis.scatter(colours, value, s=5, alpha=0.45, color=colour, linewidths=0, label="field stars, calibrated")
            axis.plot(curve, line, color="0.15", linewidth=1.2, label="blackbody of the same BP-RP")
            axis.axhline(0.0, color="0.6", linewidth=0.7)
            axis.axvline(SOLAR_BP_RP, color="#d4a017", linewidth=0.9, linestyle="--", label="solar colour (white)")
            axis.set_xlabel("Gaia BP-RP")
            axis.set_ylabel(label)
            low, high = np.percentile(value, [1, 99])
            span = max(high - low, 0.5)
            axis.set_ylim(min(low, np.min(line)) - 0.15 * span, max(high, np.max(line)) + 0.15 * span)
        axes[0].legend(loc="upper left", fontsize=8, frameon=False)
        figure.suptitle(f"Star colours of {len(colours)} isolated Gaia DR3 stars"
                        + (f" - {note}" if note else ""), fontsize=10)
        figure.tight_layout()
        figure.savefig(path)
        plt.close(figure)
    return path


def lrgb_combine(rgb: np.ndarray, luminance: np.ndarray, weight: float) -> tuple[np.ndarray, dict]:
    """Detail from L, colour from RGB: L (matched to the RGB brightness) x the smoothed RGB colour."""
    brightness = np.mean(rgb, axis=0)
    noise_y = _robust_sigma(brightness[np.isfinite(brightness)][::7])
    noise_l = _robust_sigma(luminance[np.isfinite(luminance)][::7])
    signal = np.isfinite(brightness) & np.isfinite(luminance) & (brightness > 10 * noise_y) & (luminance > 10 * noise_l)
    if signal.sum() < 50:
        return rgb, {"applied": False, "reason": "too little signal to match L to RGB"}
    scale = float(np.median(luminance[signal] / brightness[signal]))
    matched = luminance / np.float32(scale)
    smooth = np.stack([gaussian_filter(np.nan_to_num(channel), 1.0) for channel in rgb])
    smooth_y = np.mean(smooth, axis=0)
    noise_s = _robust_sigma(smooth_y[::7, ::7].ravel())
    # Colour ratios are noise in the sky: fade them to neutral below a few sigma.
    trust = np.clip((smooth_y - noise_s) / (4.0 * max(noise_s, 1e-9)), 0.0, 1.0)
    chroma = trust * smooth / np.maximum(smooth_y, 1e-9) + (1.0 - trust)
    combined = (1.0 - weight) * rgb + weight * matched[None] * chroma
    return combined.astype(np.float32), {"applied": True, "luminance_scale": scale}


def scnr_green(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Average-neutral SCNR: green above the mean of red and blue is removed (x amount)."""
    red, green, blue = rgb
    neutral = np.minimum(green, 0.5 * (red + blue))
    return np.stack([red, (1.0 - amount) * green + amount * neutral, blue]).astype(np.float32)


def _atrous(image: np.ndarray, scale: int) -> np.ndarray:
    step = 2 ** scale
    kernel = np.zeros(4 * step + 1, dtype=np.float32)
    kernel[::step] = B3
    return convolve1d(convolve1d(image, kernel, axis=0, mode="reflect"), kernel, axis=1, mode="reflect")


def wavelet_denoise(image: np.ndarray, amount: float, sharpen: float = 0.0,
                    protect: np.ndarray | None = None) -> np.ndarray:
    """Soft-threshold à trous wavelet layers at amount x (3, 2, 1, 0.5) sigma; boost fine layers by sharpen.

    Each layer's noise sigma is its robust (MAD) scatter, which the sky
    dominates. ``protect`` (0..1, stars) keeps sharpening off star cores, where
    it would ring.
    """
    finite = np.isfinite(image)
    current = np.where(finite, image, 0.0).astype(np.float32)
    result = np.zeros_like(current)
    for scale in range(WAVELET_SCALES):
        smoother = _atrous(current, scale)
        layer = current - smoother
        sigma = _robust_sigma(layer[::3, ::3].ravel())
        threshold = amount * NOISE_THRESHOLDS[scale] * sigma
        layer = np.sign(layer) * np.maximum(np.abs(layer) - threshold, 0.0)
        if sharpen > 0 and scale < 2:
            boost = 1.0 + 1.5 * sharpen * (1.0 if protect is None else 1.0 - protect)
            layer = layer * boost
        result += layer
        current = smoother
    result += current
    return np.where(finite, result, np.nan).astype(np.float32)


def star_mask_and_component(brightness: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Soft star mask (0..1), the opening size used, and the stars' FWHM, from a white top-hat."""
    filled = np.where(np.isfinite(brightness), brightness, 0.0).astype(np.float32)
    stars = np.asarray([(s["x"], s["y"]) for s in detect_stack_sources(filled - gaussian_filter(filled, 12.0),
                                                                        limit=300, threshold_sigma=8.0)],
                       dtype=float).reshape(-1, 2)
    fwhm = (_median_fwhm(filled, stars) if len(stars) else None) or 3.0
    size = int(max(5, 2 * round(1.6 * fwhm) + 1))
    tophat = filled - grey_opening(filled, size=(size, size))
    sigma = _robust_sigma(tophat[::3, ::3].ravel())
    mask = (tophat > 5.0 * max(sigma, 1e-9)).astype(np.float32)
    mask = np.clip(gaussian_filter(maximum_filter(mask, size=3), 0.5 * fwhm), 0.0, 1.0)
    return mask.astype(np.float32), size, float(fwhm)


def reduce_stars(planes: np.ndarray, amount: float, mask: np.ndarray, size: int) -> np.ndarray:
    """Subtract amount x 0.8 of each plane's compact (top-hat) component inside the star mask."""
    reduced = []
    for plane in planes:
        filled = np.where(np.isfinite(plane), plane, 0.0).astype(np.float32)
        component = filled - grey_opening(filled, size=(size, size))
        reduced.append(np.where(np.isfinite(plane), plane - 0.8 * amount * mask * component, np.nan))
    return np.stack(reduced).astype(np.float32)


# --- deconvolution ---------------------------------------------------------

def measure_psf(image: np.ndarray, max_stars: int = 80) -> tuple[np.ndarray, dict[str, object]]:
    """Empirical PSF: median of normalized, sub-pixel-centred cutouts of isolated unsaturated stars."""
    from scipy.ndimage import shift as subpixel_shift
    from .imaging import prepare_stack_reference
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reference = prepare_stack_reference(image, max_stars=max_stars)
        if len(reference.stars) < 5:
            # Crowded or sparse field: stars whose apertures merely do not overlap.
            reference = prepare_stack_reference(image, max_stars=max_stars, isolated=False)
    if len(reference.stars) < 5 or not reference.fwhm:
        raise ValueError("fewer than 5 isolated, unsaturated stars to measure the PSF")
    fwhm = float(reference.fwhm)
    half = int(np.clip(np.ceil(3.0 * fwhm), 5, 25))
    filled = np.where(np.isfinite(image), image, np.nan).astype(np.float32)
    height, width = filled.shape
    stamps = []
    for x, y in reference.stars:
        cx, cy = int(round(x)), int(round(y))
        if cx - half - 2 < 0 or cy - half - 2 < 0 or cx + half + 3 > width or cy + half + 3 > height:
            continue
        stamp = filled[cy - half - 2:cy + half + 3, cx - half - 2:cx + half + 3].astype(np.float64)
        if not np.isfinite(stamp).all():
            continue
        border = np.concatenate([stamp[0], stamp[-1], stamp[:, 0], stamp[:, -1]])
        stamp = subpixel_shift(stamp - np.median(border), (cy - y, cx - x), order=3, mode="nearest")[2:-2, 2:-2]
        total = stamp.sum()
        if total > 0:
            stamps.append(stamp / total)
    if len(stamps) < 5:
        raise ValueError("fewer than 5 usable star cutouts to measure the PSF")
    psf = np.median(stamps, axis=0)
    edge = np.concatenate([psf[0], psf[-1], psf[:, 0], psf[:, -1]])
    psf = np.clip(psf - np.median(edge), 0.0, None)
    psf /= psf.sum()
    return psf.astype(np.float32), {"stars": len(stamps), "fwhm": fwhm, "size": int(psf.shape[0])}


class _FftConvolver:
    """Convolution with one PSF on one padded image size, reusing the PSF transform."""

    def __init__(self, shape: tuple[int, int], psf: np.ndarray):
        from scipy import fft
        self.fft = fft
        self.pad = psf.shape[0] // 2
        padded = (shape[0] + 2 * self.pad, shape[1] + 2 * self.pad)
        self.size = (fft.next_fast_len(padded[0], real=True), fft.next_fast_len(padded[1], real=True))
        kernel = np.zeros(self.size, dtype=np.float64)
        kernel[:psf.shape[0], :psf.shape[1]] = psf
        kernel = np.roll(kernel, (-self.pad, -self.pad), axis=(0, 1))
        self.forward = fft.rfft2(kernel)
        self.adjoint = np.conj(self.forward)
        self.shape = shape

    def __call__(self, image: np.ndarray, adjoint: bool = False) -> np.ndarray:
        padded = np.pad(image, self.pad, mode="reflect")
        spectrum = self.fft.rfft2(padded, s=self.size) * (self.adjoint if adjoint else self.forward)
        result = self.fft.irfft2(spectrum, s=self.size)
        return result[self.pad:self.pad + self.shape[0], self.pad:self.pad + self.shape[1]]


def richardson_lucy(image: np.ndarray, psf: np.ndarray, iterations: int, amount: float = 1.0,
                    protect: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, object]]:
    """Richardson-Lucy deconvolution with support and deringing masks.

    The data get a pedestal of 5 sky sigma so RL sees positive counts. The
    result replaces the input only where there is signal (smoothed signal from
    3 to 10 sigma above the sky ramps the blend in), so the noise-dominated sky
    is not sharpened into grain; ``protect`` (bright star cores) keeps the dark
    rings RL forms around saturated or very bright stars out of the result.
    RL also digs dark rings beside ordinary stars and sharp edges on a bright
    nebula, where its corrections scale with the light: no pixel may end up
    more than 2 sigma below the data's local lower envelope (a grey opening 4
    FWHM wide, which a star does not reach into). Narrowing a star's wing
    never needs to go below the sky around it.
    """
    finite = np.isfinite(image)
    data = np.where(finite, image, 0.0).astype(np.float64)
    sky, noise = _clipped_sky(data[finite][::7])
    noise = max(noise, 1e-9)
    pedestal = 5.0 * noise
    observed = np.clip(data - sky + pedestal, 1e-3 * noise, None)
    convolve = _FftConvolver(data.shape, psf.astype(np.float64))
    estimate = observed.copy()
    for _ in range(iterations):
        blurred = np.maximum(convolve(estimate), 1e-6 * noise)
        estimate *= convolve(observed / blurred, adjoint=True)
    restored = estimate - pedestal + sky
    size = 2 * ((psf.shape[0] // 2) * 2 // 3) + 1   # 4 FWHM: the PSF stamp is 6 FWHM across
    floor = grey_opening(data, size=(size, size)) - 2.0 * noise
    restored = np.maximum(restored, np.minimum(data, floor))
    signal = gaussian_filter(data - sky, 1.5)
    support = np.clip((signal - 3.0 * noise) / (7.0 * noise), 0.0, 1.0)
    if protect is not None:
        support = support * (1.0 - protect)
    result = data + amount * support * (restored - data)
    return np.where(finite, result, np.nan).astype(np.float32), {
        "iterations": int(iterations), "amount": float(amount), "sky_noise": float(noise)}


def bright_star_cores(image: np.ndarray, fwhm: float) -> np.ndarray:
    """Soft mask over the cores of the brightest stars (within 30% of the image's peak), where RL rings."""
    filled = np.where(np.isfinite(image), image, 0.0).astype(np.float32)
    sky = float(np.median(filled[::5, ::5]))
    peak = float(np.max(gaussian_filter(filled, 0.7))) - sky
    core = (gaussian_filter(filled, 0.7) - sky) > 0.3 * peak
    radius = int(max(2, round(2.0 * fwhm)))
    grown = maximum_filter(core.astype(np.float32), size=2 * radius + 1)
    return np.clip(gaussian_filter(grown, 0.5 * fwhm), 0.0, 1.0).astype(np.float32)


# --- starless processing -----------------------------------------------------

def box_noise(image: np.ndarray, box: int = 32, smooth: float = 2.0) -> float:
    """Pixel noise: the median over boxes of each box's robust scatter, after removing smooth light.

    A clipped histogram of the whole image counts a nebula, gradients and
    star halos as noise (3-4x too high in a nebula-filled field). Subtracting
    a ``smooth``-pixel Gaussian first removes them (and the wings of stars in
    crowded fields) while keeping about 97% of the pixel noise; the median
    over boxes then ignores the boxes that hold star cores.
    """
    data = np.asarray(image, dtype=np.float32)
    if smooth:
        valid = np.isfinite(data)
        filled = np.where(valid, data, np.float32(np.nanmedian(data[::7, ::7]) if valid.any() else 0.0))
        data = np.where(valid, filled - gaussian_filter(filled, smooth), np.nan)
    rows, columns = data.shape[0] // box, data.shape[1] // box
    if rows < 2 or columns < 2:
        values = data[np.isfinite(data)]
        return _robust_sigma(values) if values.size else 0.0
    blocks = data[:rows * box, :columns * box].reshape(rows, box, columns, box).swapaxes(1, 2)
    blocks = blocks.reshape(rows * columns, box * box)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmedian(blocks, axis=1, keepdims=True)
        scatter = 1.4826 * np.nanmedian(np.abs(blocks - centre), axis=1)
    scatter = scatter[np.isfinite(scatter) & (scatter > 0)]
    return float(np.median(scatter)) if scatter.size else 0.0


def star_catalog(brightness: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Positions, peak heights above the local background, FWHM and sky noise of compact sources.

    A source counts as a star when most of its peak survives a morphological
    opening a few FWHM wide (a white top-hat), which nebular knots and galaxy
    cores larger than that do not.
    """
    filled = np.where(np.isfinite(brightness), brightness, 0.0).astype(np.float32)
    noise = box_noise(np.where(np.isfinite(brightness), brightness, np.nan))
    detection = gaussian_filter(filled - gaussian_filter(filled, 12.0), 1.2)
    level = box_noise(detection)
    peaks_found = (detection == maximum_filter(detection, size=3)) & (detection > 5.0 * level) & np.isfinite(brightness)
    peaks_found[:3], peaks_found[-3:], peaks_found[:, :3], peaks_found[:, -3:] = False, False, False, False
    found_rows, found_cols = np.nonzero(peaks_found)
    if not found_rows.size:
        return np.empty((0, 2)), np.empty(0), 3.0, noise
    order = np.argsort(detection[found_rows, found_cols])[::-1][:50000]
    positions = np.column_stack([found_cols[order], found_rows[order]]).astype(float)
    fwhm = _median_fwhm(filled, positions[:300]) or 3.0
    size = int(max(5, 2 * round(1.5 * fwhm) + 1))
    tophat = filled - grey_opening(filled, size=(size, size))
    background = grey_opening(filled, size=(4 * size + 1, 4 * size + 1))
    rows = np.clip(np.round(positions[:, 1]).astype(int), 0, filled.shape[0] - 1)
    cols = np.clip(np.round(positions[:, 0]).astype(int), 0, filled.shape[1] - 1)
    peak = filled[rows, cols] - background[rows, cols]
    compact = tophat[rows, cols]
    keep = (compact > 5.0 * noise) & (compact > 0.6 * np.maximum(peak, 1e-9))
    # A star falls to almost nothing 1.5 FWHM from its centre in every
    # direction; a filament or nebular edge narrower than the opening also
    # survives the top-hat, but stays bright along its length. Judged by eight
    # sectors of the ring: a neighbouring star lights one or two adjacent
    # sectors, a filament two opposite ones.
    ring_radius = 1.5 * fwhm
    radius = int(np.ceil(ring_radius + 1.5))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(xx, yy)
    ring = (distance >= ring_radius - 1.0) & (distance <= ring_radius + 1.0)
    sector = (np.floor((np.arctan2(yy, xx)[ring] + np.pi) / (2 * np.pi) * 8).astype(int)) % 8
    for index in np.flatnonzero(keep):
        row, col = rows[index], cols[index]
        if row < radius or col < radius or row + radius >= filled.shape[0] or col + radius >= filled.shape[1]:
            continue
        stamp = tophat[row - radius:row + radius + 1, col - radius:col + radius + 1]
        values = stamp[ring]
        lit = [s for s in range(8) if np.median(values[sector == s]) >= 0.3 * max(float(compact[index]), 1e-9)]
        keep[index] = (not lit or (len(lit) == 1)
                       or (len(lit) == 2 and (lit[1] - lit[0]) % 8 in (1, 7)))
        if keep[index]:
            # Sub-pixel centre: the detector reports the peak pixel.
            core = np.clip(stamp, 0.0, None) * (distance <= max(1.5, 0.6 * fwhm))
            if core.sum() > 0:
                positions[index] = (col + float((core * xx).sum() / core.sum()),
                                    row + float((core * yy).sum() / core.sum()))
    return positions[keep], np.maximum(compact[keep], 0.0), float(fwhm), float(noise)


def _radial_profile(image: np.ndarray, valid: np.ndarray, x: float, y: float, limit: int,
                    background_from: float) -> np.ndarray | None:
    """Median of each 1-pixel ring around (x, y), 0..limit, above the local background.

    The background is a plane fitted to the rings from ``background_from``
    out, clipping what lies above it (neighbours' light): on a sloping nebula
    a plain median of those rings moves with every neighbour in them, by a few
    tenths of a percent of the star's peak, which is most of a PSF's wing.
    Ring medians keep neighbours out of the profile itself.
    """
    height, width = image.shape
    cx, cy = int(round(x)), int(round(y))
    if cx - limit < 0 or cy - limit < 0 or cx + limit >= width or cy + limit >= height:
        return None
    stamp = image[cy - limit:cy + limit + 1, cx - limit:cx + limit + 1]
    ok = valid[cy - limit:cy + limit + 1, cx - limit:cx + limit + 1]
    yy, xx = np.mgrid[cy - limit:cy + limit + 1, cx - limit:cx + limit + 1]
    rho, theta = np.hypot(xx - x, yy - y), np.arctan2(yy - y, xx - x)
    fitted = _fit_star(stamp[None], rho, theta, ok & (rho >= background_from) & (rho <= limit), None,
                       float(limit), clip=(4.0, 2.5), max_order=2)
    if fitted is None:
        return None
    profile = _ring_profile(stamp[None] - fitted[1], np.floor(rho).astype(int), ok, limit)[0]
    counts = np.bincount(np.floor(rho[ok]).astype(int), minlength=limit + 1)[:limit + 1]
    return np.where(counts > 0, profile, np.nan)


def psf_profile(brightness: np.ndarray, positions: np.ndarray, peaks: np.ndarray, fwhm: float,
                noise: float) -> tuple[np.ndarray, float]:
    """Stars' median radial profile (1 at the centre) out to 8 FWHM, and the log-log slope of its wings.

    Measured on stars of moderate brightness with no neighbour within 4 FWHM,
    each against a plane fitted to its own outer rings, so a nebula behind a
    star does not count as wing; ring medians keep farther neighbours out of
    the profile, which matters in crowded (Milky Way, cluster) fields.
    Neighbours still reach the outer rings a background is taken from more
    than they reach the star's centre (a neighbour 6 FWHM away lies on them),
    which shortens the measured wing by a few tenths of a percent of the peak:
    most of the wing beyond 2 FWHM. So the catalogue's predicted light (peak x
    this PSF) is taken out and the PSF measured again, twice, as PSF
    photometry builds its PSF from neighbour-subtracted stars.
    """
    limit = int(np.ceil(8.0 * fwhm))
    valid = np.isfinite(brightness)
    filled = np.where(valid, brightness, 0.0).astype(np.float32)
    chosen: list[int] = []
    if len(positions) > 1:
        from scipy.spatial import cKDTree
        nearest = cKDTree(positions).query(positions, k=2)[0][:, 1]
        top = np.percentile(peaks, 95)
        chosen = [int(index) for index in np.argsort(peaks)[::-1]
                  if nearest[index] >= 4.0 * fwhm and 20 * noise < peaks[index] < top]
    measured = _measure_psf(filled, valid, positions, chosen, limit, fwhm, noise)
    if measured is None:
        # Too few measurable stars: a Moffat (beta 3, typical of seeing) of the measured FWHM.
        r = np.arange(limit + 1, dtype=float)
        alpha = fwhm / (2.0 * np.sqrt(2 ** (1.0 / 3.0) - 1.0))
        return (1.0 + ((r + 0.5) / alpha) ** 2) ** -3.0 / (1.0 + (0.5 / alpha) ** 2) ** -3.0, -6.0
    for _ in range(2):
        profile, slope = measured
        length = int(np.ceil(15.0 * fwhm)) + 2
        full = _extend_profile(profile, slope, length)
        centres = np.arange(length) + 0.5
        radii = [_star_radius(peak, profile, slope, fwhm, noise) for peak in peaks]
        residual = filled.copy()
        for (x, y), peak, radius in zip(positions, peaks, radii):
            _paint_star(residual, x, y, radius, -peak, full, centres)
        measured = _measure_psf(residual, valid, positions, chosen, limit, fwhm, noise,
                                (peaks, full, centres, radii)) or measured
    return measured


def _measure_psf(image: np.ndarray, valid: np.ndarray, positions: np.ndarray, chosen: list[int], limit: int,
                 fwhm: float, noise: float, restore: tuple | None = None) -> tuple[np.ndarray, float] | None:
    """Median normalized ring profile of up to 50 of the ``chosen`` stars and its wing slope (None: under 3).

    ``restore`` = (peaks, psf, centres, radii) adds each star's own predicted
    light back while it is measured, when ``image`` has every star's taken out.
    """
    profiles = []
    for index in chosen:
        x, y = positions[index]
        if restore is not None:
            peaks, psf, centres, radii = restore
            _paint_star(image, x, y, radii[index], peaks[index], psf, centres)
        profile = _radial_profile(image, valid, x, y, limit, 6.0 * fwhm)
        if restore is not None:
            _paint_star(image, x, y, radii[index], -peaks[index], psf, centres)
        if profile is not None and profile[0] > 10 * noise:
            profiles.append(profile / profile[0])
        if len(profiles) >= 50:
            break
    if len(profiles) < 3:
        return None
    r = np.arange(limit + 1, dtype=float)
    stacked = np.asarray(profiles)
    median = np.nanmedian(stacked, axis=0)
    # Where the mean profile sinks into its own noise it says nothing about the
    # wings: trust it only above 3x the scatter of the outer rings, and carry the
    # last trusted part on as a power law (r^slope) beyond that.
    outer = stacked[:, int(6 * fwhm):]
    floor = 3.0 * float(np.nanstd(outer)) / np.sqrt(len(profiles)) if outer.size else 1e-4
    trusted = np.flatnonzero(median > max(floor, 1e-4))
    end = int(trusted[trusted == np.arange(len(trusted))][-1]) if trusted.size and trusted[0] == 0 else 1
    # Too short a trusted wing (a nebula-filled field, where each star's own
    # background is uncertain) gets a Moffat-like r^-6, and no wing is taken as
    # shallower than r^-3 (Moffat beta 1.5): an overestimated wing makes every
    # disc too large, and a disc's growth already catches light beyond it.
    wing = (r >= 1.5 * fwhm) & (r <= end) & (r > 0)
    slope = np.polyfit(np.log(r[wing]), np.log(np.clip(median[wing], 1e-9, None)), 1)[0] if wing.sum() >= 3 else -6.0
    slope = float(min(slope, -3.0))
    profile = np.minimum.accumulate(np.clip(median, 1e-9, 1.0))
    if end < limit:
        profile[end + 1:] = profile[end] * (r[end + 1:] / max(r[end], 1.0)) ** slope
    return profile, slope


def _star_radius(peak: float, profile: np.ndarray, slope: float, fwhm: float, noise: float) -> float:
    """Radius where peak x profile falls to half the sky noise (wings extrapolated as a power law)."""
    target = 0.5 * noise / max(peak, 1e-9)
    below = np.flatnonzero(profile < target)
    if below.size:
        radius = float(below[0])
    else:
        end = len(profile) - 1
        radius = end * (target / max(profile[end], 1e-12)) ** (1.0 / slope)
    return float(np.clip(radius + 1.0, 1.2 * fwhm, 15.0 * fwhm))


def _star_disc_mask(brightness: np.ndarray, positions: np.ndarray, peaks: np.ndarray, fwhm: float,
                    noise: float, profile: np.ndarray | None = None,
                    slope: float | None = None) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Binary mask of discs out to where each star's PSF-model profile meets the noise, and the discs."""
    if profile is None or slope is None:
        profile, slope = psf_profile(brightness, positions, peaks, fwhm, noise)
    mask = np.zeros(brightness.shape, dtype=bool)
    discs = []
    height, width = brightness.shape
    for (x, y), peak in zip(positions, peaks):
        radius = _star_radius(peak, profile, slope, fwhm, noise)
        x0, x1 = max(0, int(x - radius)), min(width, int(x + radius) + 2)
        y0, y1 = max(0, int(y - radius)), min(height, int(y + radius) + 2)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        discs.append((float(x), float(y), float(radius)))
    return mask, discs


def _background_design(rho: np.ndarray, theta: np.ndarray, scale: float, order: int) -> np.ndarray:
    """Columns of the background model about a star.

    Order 0: a constant; 1: a plane; 2: a quadratic surface, which can bend
    inward (a star on the crest of a nebula sits on a local maximum no plane or
    harmonic function reaches); 3-4: plus cos/sin(n theta) terms for angular
    detail along the ring.
    """
    u, v = rho / scale * np.cos(theta), rho / scale * np.sin(theta)
    columns = [np.ones(rho.size)]
    if order >= 1:
        columns += [u, v]
    if order >= 2:
        columns += [u * u, u * v, v * v]
    for n in range(3, order + 1):
        radial = (rho / scale) ** n
        columns += [radial * np.cos(n * theta), radial * np.sin(n * theta)]
    return np.column_stack(columns)


def _fit_star(values: np.ndarray, rho: np.ndarray, theta: np.ndarray, use: np.ndarray, unit: np.ndarray | None,
              scale: float, gradients: tuple[np.ndarray, np.ndarray] | None = None,
              clip: tuple[float, float] = (4.0, 4.0), max_order: int = 3,
              ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, tuple[float, float]] | None:
    """Joint least squares per channel: amplitude x the unit PSF + a smooth background.

    Fitting the star and the background together over the whole stamp (as
    PSF photometry does) lets the disc's own outer pixels pin the background's
    curvature under the star, and the star's wings pin its amplitude. With
    ``unit`` None only the background is fitted. With ``gradients`` (the unit
    PSF's derivatives with respect to the star's x and y) the position is
    fitted too, linearized, and the shift (dx, dy) is returned as well. The
    background's order follows how evenly the star-free part of the stamp
    surrounds the star, so it is never extrapolated from one side. Pixels the
    model misses by more than ``clip`` = (below, above) sigma (a neighbour's
    wing, a PSF mismatch in a bright core, a filament) are dropped and the fit
    repeated; a background-only fit clips more tightly above, because what
    contaminates a background (unremoved neighbours' wings) is always light.
    """
    outside = use & (unit < 0.05) if unit is not None else use
    count = int(outside.sum())
    if int(use.sum()) < 8:
        return None
    sectors = len(np.unique(np.floor((theta[outside] + np.pi) / (2 * np.pi) * 24).astype(int))) if count else 0
    if sectors >= 18 and count >= 60:
        order = 2 if count < 400 else 3
    elif sectors >= 8 and count >= 12:
        order = 1
    else:
        order = 0
    order = min(order, max_order)
    background_columns = _background_design(rho[use], theta[use], scale, order)
    star_columns = [] if unit is None else [unit[use]] + ([gradients[0][use], gradients[1][use]] if gradients else [])
    design = np.column_stack(star_columns + [background_columns]) if star_columns else background_columns
    target = values[:, use].T.astype(np.float64)
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    keep = np.ones(len(target), dtype=bool)
    for _ in range(3):
        residual = target - design @ coefficients
        sigma = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep], axis=0)), axis=0)
        limit = np.maximum(sigma, 1e-9)
        updated = np.all((residual <= clip[1] * limit) & (residual >= -clip[0] * limit), axis=1)
        if updated.sum() < design.shape[1] + 4 or np.array_equal(updated, keep):
            break
        keep = updated
        coefficients = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
    stars = len(star_columns)
    amplitude = np.zeros(values.shape[0]) if unit is None else np.clip(coefficients[0], 0.0, None)
    background = (_background_design(rho.ravel(), theta.ravel(), scale, order) @ coefficients[stars:]).T
    if gradients and unit is not None:
        # Amplitude-weighted over channels; d(amplitude x shift) / amplitude.
        total = float(np.sum(np.abs(coefficients[0])))
        shift = (float(np.sum(coefficients[1])) / total, float(np.sum(coefficients[2])) / total) if total > 0 else (0.0, 0.0)
        return amplitude, background.reshape(values.shape), shift
    return amplitude, background.reshape(values.shape)


def _ring_profile(excess: np.ndarray, rings: np.ndarray, valid: np.ndarray, limit: int) -> np.ndarray:
    """Median of each channel's excess in 1-pixel rings 0..limit (robust to neighbours in the ring)."""
    profile = np.zeros((excess.shape[0], limit + 1))
    for radius in range(limit + 1):
        members = (rings == radius) & valid
        if members.any():
            profile[:, radius] = np.median(excess[:, members], axis=1)
    return profile


def _paint_disc(image: np.ndarray, x: float, y: float, radius: float, value: int) -> None:
    height, width = image.shape
    x0, x1 = max(0, int(x - radius)), min(width, int(x + radius) + 2)
    y0, y1 = max(0, int(y - radius)), min(height, int(y + radius) + 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    image[y0:y1, x0:x1] += value * ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2)


def _paint_star(image: np.ndarray, x: float, y: float, radius: float, peak: float,
                psf: np.ndarray, centres: np.ndarray) -> None:
    """Add peak x the radial PSF around (x, y), out to ``radius`` (negative peak removes it)."""
    height, width = image.shape
    x0, x1 = max(0, int(x - radius)), min(width, int(x + radius) + 2)
    y0, y1 = max(0, int(y - radius)), min(height, int(y + radius) + 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    rho = np.hypot(xx - x, yy - y)
    image[y0:y1, x0:x1] += np.float32(peak) * np.where(rho <= radius, np.interp(rho, centres, psf, right=0.0), 0.0)


def _noise_texture(planes: np.ndarray, mask: np.ndarray, cores: np.ndarray) -> np.ndarray:
    """Real sky-noise texture for each masked pixel, copied from star-free pixels nearby.

    Taking the image's own fine-scale residual keeps the noise amplitude and
    its pixel-to-pixel correlation (drizzle and resampling correlate it), so
    filled discs do not look smoother or grainier than their surroundings.
    Each masked region is copied from one place, tried first just beyond its
    star ``cores`` (where the replaced pixels are) and then farther out,
    with further offsets only for pixels whose source is masked too; so
    neighbouring pixels keep neighbouring sources. Sources outside the image
    are never used, as clamping them to the edge would repeat one row or
    column across a disc as stripes.
    """
    from scipy.ndimage import find_objects, label
    texture = np.zeros_like(planes)
    if not mask.any():
        return texture
    height, width = mask.shape
    residual = np.stack([np.where(np.isfinite(plane), plane, 0.0).astype(np.float32) for plane in planes])
    residual -= np.stack([gaussian_filter(plane, 2.0) for plane in residual])
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    labels, _ = label(mask)
    for number, box in enumerate(find_objects(labels), start=1):
        if box is None:
            continue
        member = labels[box] == number
        rows, cols = np.nonzero(member)
        rows, cols = rows + box[0].start, cols + box[1].start
        pending = np.ones(rows.size, dtype=bool)
        core_rows, core_cols = np.nonzero(member & cores[box])
        distance = (max(np.ptp(core_rows), np.ptp(core_cols)) + 1 if core_rows.size else 0) + 4
        while pending.any() and distance < max(height, width):
            for uy, ux in directions:
                scale = distance / np.hypot(uy, ux)
                source_rows, source_cols = rows + int(round(uy * scale)), cols + int(round(ux * scale))
                usable = pending & (source_rows >= 0) & (source_rows < height) & (source_cols >= 0) & (source_cols < width)
                usable[usable] &= ~mask[source_rows[usable], source_cols[usable]]
                texture[:, rows[usable], cols[usable]] = residual[:, source_rows[usable], source_cols[usable]]
                pending &= ~usable
                if not pending.any():
                    break
            distance *= 2
    return texture


# Stars are subtracted as a model (the field's measured PSF scaled by a joint
# fit with the local background, or a bright star's own measured light), which
# keeps the sky noise and any nebula under the star. Only where the model
# exceeds STAR_REPLACE_SIGMA x the sky noise (a few-percent PSF or centring
# mismatch would show there) are pixels replaced by the fitted background. The
# model ends where it falls to STAR_EDGE_SIGMA; light still brighter than
# STAR_GROW_SIGMA at the disc edge makes the disc grow.
STAR_REPLACE_SIGMA = 10.0
STAR_EDGE_SIGMA = 0.15
STAR_GROW_SIGMA = 0.3


def _extend_profile(profile: np.ndarray, slope: float, length: int) -> np.ndarray:
    """A radial profile carried on as a power law (r^slope) to ``length`` rings."""
    if len(profile) >= length:
        return profile[:length]
    end = len(profile) - 1
    rings = np.arange(len(profile), length, dtype=float)
    return np.concatenate([profile, profile[end] * (rings / max(end, 1.0)) ** slope])


def separate_stars(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Split linear planes into a starless image and a star layer (planes = starless + stars).

    Stars are removed one at a time, brightest first, each on what the
    previous ones left, as PSF photometry treats a crowded field:

    - each star is fitted jointly with the background around it: the field's
      measured radial PSF times an amplitude per channel (and a sub-pixel
      shift), plus a smooth surface that follows a nebula's gradient and
      curvature under the star. Stars not yet removed are taken out of the
      fit as predicted (catalogue peak x PSF) and their cores left out;
    - the background under the star is then refitted on its own, from where
      the star's light stops falling outward;
    - a faint star's model is the fitted PSF; a bright star's is its own
      light measured in rings against that background, which also covers
      halos and cores broader than the PSF (HDR-merged stars). The disc grows
      while the star's light at its edge is above the noise and still falling;
    - the model is subtracted, which keeps the sky noise and any nebula
      under the star, so filaments are not cut where stars sit on them; only
      where the model is far above the noise (bright cores, where a small PSF
      mismatch would show) are the pixels replaced by the fitted background
      plus real sky-noise texture copied from nearby.

    Classical processing, not a neural network: diffraction spikes, strongly
    asymmetric or trailed stars, the cores of bright stars on fine or sharply
    curved nebular structure, and faint stars on narrow filaments (which the
    detection leaves alone, as it cannot tell them from the filament) leave
    traces. The returned mask is the fraction of each pixel attributed to
    stars.
    """
    planes = np.asarray(planes, dtype=np.float32)
    channels, height, width = planes.shape
    brightness = np.nanmean(planes, axis=0)
    positions, peaks, fwhm, noise = star_catalog(brightness)
    starless = planes.copy()
    weight = np.zeros((height, width), dtype=np.float32)
    if not len(positions):
        return starless, np.zeros_like(planes), weight, {"stars": 0, "fwhm": fwhm, "masked_fraction": 0.0}
    psf, slope = psf_profile(brightness, positions, peaks, fwhm, noise)
    initial, discs = _star_disc_mask(brightness, positions, peaks, fwhm, noise, psf, slope)
    cores, _ = _star_disc_mask(brightness, positions, peaks, fwhm, 2.0 * noise, psf, slope)   # light above 1 sigma
    texture = _noise_texture(planes, initial, cores)
    psf = _extend_profile(psf / max(float(psf[0]), 1e-9), slope, int(np.ceil(32.0 * fwhm)) + 8)
    psf_centres = np.arange(len(psf)) + 0.5
    psf_slope = np.gradient(psf, psf_centres)
    split = max(3.0, 2.0 * fwhm)
    core_radius = max(2.0, 1.5 * fwhm)
    pending = np.zeros((height, width), dtype=np.int32)
    # Predicted light of the stars not yet removed (catalogue peak x PSF), taken
    # out of every fit so their wings do not lift a neighbour's background, as
    # PSF photometry treats a group of stars.
    neighbours = np.zeros((channels, height, width), dtype=np.float32)
    rows = np.clip(np.round(positions[:, 1]).astype(int), 0, height - 1)
    cols = np.clip(np.round(positions[:, 0]).astype(int), 0, width - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        colours = np.clip(np.nan_to_num(planes[:, rows, cols] / brightness[rows, cols], nan=1.0), 0.0, 5.0).T
    for (x, y, radius), peak, colour in zip(discs, peaks, colours):
        _paint_disc(pending, x, y, core_radius, 1)
        for c in range(channels):
            _paint_star(neighbours[c], x, y, radius, peak * colour[c], psf, psf_centres)
    finite_all = np.all(np.isfinite(planes), axis=0)
    for index in np.argsort(peaks)[::-1]:
        x, y, radius = discs[index]
        _paint_disc(pending, x, y, core_radius, -1)   # this star's core is no longer someone else's
        for c in range(channels):
            _paint_star(neighbours[c], x, y, radius, -peaks[index] * colours[index][c], psf, psf_centres)
        cap = min(20.0 * fwhm, 3.0 * radius)
        below_noise = np.flatnonzero(peaks[index] * psf < noise)
        tail = max(3.0 * fwhm, float(below_noise[0]) if below_noise.size else float(len(psf)))
        # Sub-pixel position from the PSF fit (linearized, twice): a 0.2-pixel
        # error leaves a +/- dipole of ~15% of the local light on a steep wing.
        for _ in range(2):
            half = max(3.0 * fwhm, 6.0)
            x0, x1 = max(0, int(x - half)), min(width, int(x + half) + 2)
            y0, y1 = max(0, int(y - half)), min(height, int(y + half) + 2)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            rho, theta = np.hypot(xx - x, yy - y), np.arctan2(yy - y, xx - x)
            finite = finite_all[y0:y1, x0:x1]
            clean = starless[:, y0:y1, x0:x1] - neighbours[:, y0:y1, x0:x1]
            use = (rho <= half) & finite & (pending[y0:y1, x0:x1] == 0)
            unit = np.interp(rho, psf_centres, psf, right=0.0)
            radial_slope = np.interp(rho, psf_centres, psf_slope, right=0.0)
            safe = np.maximum(rho, 1e-6)
            gradients = (-radial_slope * (xx - x) / safe, -radial_slope * (yy - y) / safe)
            centred = _fit_star(np.where(finite, clean, 0.0), rho, theta, use, unit, half, gradients)
            if centred is None or len(centred) != 3:
                break
            dx, dy = centred[2]
            if not (np.isfinite(dx) and np.isfinite(dy)) or np.hypot(dx, dy) > 1.0:
                break
            x, y = x + dx, y + dy
        fitted = None
        for _ in range(4):
            outer = radius + max(4.0, 0.5 * radius)
            x0, x1 = max(0, int(x - outer)), min(width, int(x + outer) + 2)
            y0, y1 = max(0, int(y - outer)), min(height, int(y + outer) + 2)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            rho, theta = np.hypot(xx - x, yy - y), np.arctan2(yy - y, xx - x)
            values, finite = starless[:, y0:y1, x0:x1], finite_all[y0:y1, x0:x1]
            clean = values - neighbours[:, y0:y1, x0:x1]   # what this star and the background account for
            use = (rho <= outer) & finite & (pending[y0:y1, x0:x1] == 0)
            if (use & (rho <= core_radius)).sum() < 5:
                use = (rho <= outer) & finite   # a neighbour's core overlaps this one: fit both regions anyway
            unit = np.interp(rho, psf_centres, psf, right=0.0)
            # The PSF's tail below the noise is too faint to measure reliably; in
            # the fit it would trade off against the background level. So the PSF
            # stops at 3 FWHM or where the star's light is down to 1 sigma,
            # whichever is farther: a bright star's wing left out of the PSF
            # would be taken up by the background instead and lift it.
            fitted = _fit_star(np.where(finite, clean, 0.0), rho, theta, use,
                               np.where(rho <= tail, unit, 0.0), outer)
            if fitted is None:
                break
            amplitude, background = fitted
            limit = int(np.floor(radius))
            rings = np.floor(rho).astype(int)
            # The star's own light, ring by ring (medians, so neighbours do not
            # count), against the fitted background.
            own = np.clip(_ring_profile(clean - background, rings, finite, limit), 0.0, None)
            light = own.mean(axis=0)
            edge = float(light[max(0, limit - 2):limit + 1].mean())
            # Grow only for a star's light: still above the threshold at the edge
            # and still falling there (a nebula residual is flat or rising). Both
            # are also asked of the data's own ring medians (the edge against the
            # rings beyond it, as a photometry sky annulus), which a background
            # fitted wrongly (a star much broader than the PSF) cannot fake.
            level = _ring_profile(clean.mean(axis=0)[None], rings, finite, int(np.floor(outer)))[0]
            above = float(level[max(0, limit - 2):limit + 1].mean() - np.median(level[limit + 2:]))
            falling = limit >= 4 and float(level[limit - 4] - level[limit]) > 0.2 * noise
            if min(edge, above) > STAR_GROW_SIGMA * noise and falling and radius < cap:
                radius = min(cap, 1.4 * radius + 1.0)
                continue
            break
        if fitted is None:
            continue
        # Background under the star, refitted on its own from where the star's
        # light has faded outward: close to the star, so the surface is
        # extrapolated only across the star itself, and free of any PSF-model
        # error. Faded is where the data's ring medians stop falling (flat to
        # 0.25 sigma over 4 pixels, twice running), which does not depend on a
        # background level, or where the star's light above the fitted
        # background is below the growth threshold, whichever comes first: the
        # first fails on a nebula whose rings never stop changing, the second
        # under a star much broader than the PSF, whose fit is poor.
        level = _ring_profile(clean.mean(axis=0)[None], rings, finite, limit + 5)[0]
        flat = level[:-4] - level[4:] < 0.25 * noise
        steady = np.flatnonzero(flat[:-1] & flat[1:] & (np.arange(limit + 1) >= 0.5 * fwhm))
        faint = np.flatnonzero((own.mean(axis=0) < STAR_GROW_SIGMA * noise) & (np.arange(limit + 1) >= 0.5 * fwhm))
        free_radius = float(min(steady[0] if steady.size else limit, faint[0] if faint.size else limit))
        annulus = (rho >= free_radius) & (rho <= outer) & finite & (pending[y0:y1, x0:x1] == 0)
        refit = (_fit_star(np.where(finite, clean, 0.0), rho, theta, annulus, None, outer, clip=(4.0, 2.5))
                 if annulus.sum() >= 24 else None)
        if refit is not None:
            background = refit[1]
            own = np.clip(_ring_profile(clean - background, rings, finite, limit), 0.0, None)
        centres = np.arange(limit + 1) + 0.5
        psf_rings = np.interp(centres, psf_centres, psf)
        predicted = amplitude[:, None] * psf_rings[None, :]
        if max(float(predicted.mean(axis=0)[0]), float(own.mean(axis=0)[0])) >= STAR_REPLACE_SIGMA * noise:
            # Bright star: its core is replaced; beyond it, its own measured
            # light is subtracted (precise at these levels, and right for halos
            # and for cores broader than the average star, such as HDR-merged
            # or saturated ones).
            radial = own.copy()
            dim = np.flatnonzero(radial.mean(axis=0) < STAR_REPLACE_SIGMA * noise)
            replace_radius = float(dim[0]) if dim.size else float(limit + 1)
            start = int(replace_radius)
        else:
            # Faint star: the fitted PSF within 2 FWHM (follows its sub-pixel
            # shape); beyond, never more than its own measured light, so a
            # PSF tail cannot dig a dark ring around it.
            radial = predicted.copy()
            replace_radius = 0.0
            start = int(np.ceil(split))
            if start <= limit:
                radial[:, start:] = np.minimum(predicted[:, start:], own[:, start:])
        if start <= limit:
            radial[:, start:] = np.minimum.accumulate(radial[:, start:], axis=1)
        faded = np.flatnonzero((radial.mean(axis=0) < STAR_EDGE_SIGMA * noise) & (np.arange(limit + 1) >= 0.5 * fwhm))
        edge_radius = float(faded[0]) if faded.size else float(limit + 1)
        radial[:, int(edge_radius):] = 0.0
        model = np.stack([np.interp(rho, centres, radial[c], left=radial[c, 0], right=0.0) for c in range(channels)])
        if replace_radius == 0.0:
            # Inside 2 FWHM a faint star is the continuous PSF, not ring averages.
            inner = rho < split
            model = np.where(inner[None], amplitude[:, None, None] * unit, model)
        # A 2-pixel blend, so the edge of a replaced core leaves no outline.
        core = np.clip((replace_radius + 1.0 - rho) / 2.0, 0.0, 1.0) if replace_radius > 0 else np.zeros_like(rho)
        # A neighbour not yet removed keeps its (predicted) light inside the
        # replaced core; otherwise the part of it under this core would vanish
        # and its own fit would see half a star.
        replaced = background + texture[:, y0:y1, x0:x1] + neighbours[:, y0:y1, x0:x1]
        updated = core * replaced + (1.0 - core) * (values - model)
        inside = (rho <= edge_radius + 1.0) & finite
        starless[:, y0:y1, x0:x1] = np.where(inside, updated, values)
        share = core + (1.0 - core) * np.clip(model.mean(axis=0) / (3.0 * noise), 0.0, 1.0)
        weight[y0:y1, x0:x1] = np.maximum(weight[y0:y1, x0:x1], np.where(inside, share, 0.0))
    stars = (planes - starless).astype(np.float32)
    starless = (planes - stars).astype(np.float32)   # exact: planes = starless + stars
    return starless, stars, weight, {"stars": int(len(positions)), "fwhm": fwhm,
                                     "masked_fraction": float(np.mean(weight > 0.1))}


def edit_star_layer(stars: np.ndarray, fwhm: float, reduction: float, halo: float,
                    saturation: float) -> np.ndarray:
    """Smaller stars (grey erosion), weaker wings and halos, and more star colour, on the star layer only.

    The layer's negative part (sky noise left where a core was replaced) is
    kept as it is: eroding it would darken the sky around every star.
    """
    from scipy.ndimage import grey_erosion
    noise_part = np.minimum(stars, 0.0).astype(np.float32)
    edited = np.maximum(stars, 0.0).astype(np.float32)
    if reduction > 0:
        size = int(max(3, 2 * round(0.5 * fwhm) + 1))
        eroded = np.stack([grey_erosion(plane, size=(size, size)) for plane in edited])
        # Erosion shrinks discs; keep each star's peak so it stays as bright.
        peak_before = np.stack([maximum_filter(plane, size=2 * size + 1) for plane in edited])
        peak_after = np.stack([maximum_filter(plane, size=2 * size + 1) for plane in eroded])
        eroded = eroded * np.clip(peak_before / np.maximum(peak_after, 1e-9), 1.0, 4.0)
        edited = (1.0 - reduction) * edited + reduction * np.minimum(eroded, edited)
    if halo > 0:
        size = int(max(5, 2 * round(3.0 * fwhm) + 1))
        local_peak = np.stack([maximum_filter(plane, size=size) for plane in edited])
        wing = np.clip(1.0 - edited / np.maximum(0.25 * local_peak, 1e-9), 0.0, 1.0)
        edited = edited * (1.0 - halo * wing)
    if saturation > 0 and edited.shape[0] == 3:
        grey = edited.mean(axis=0, keepdims=True)
        edited = np.clip(grey + (1.0 + 1.5 * saturation) * (edited - grey), 0.0, None)
    return (edited + noise_part).astype(np.float32)


# --- pipeline --------------------------------------------------------------

def _load(imaging_dir: Path) -> tuple[np.ndarray, fits.Header, str, np.ndarray | None]:
    """Colour cube (3, H, W) or mono stack (1, H, W), its header, a label and the L stack."""
    for name in ("rgb_linear.fits", "rgb_linear_synthetic.fits"):
        path = imaging_dir / name
        if path.exists():
            cube, header = fits.getdata(path, memmap=False), fits.getheader(path)
            luminance = imaging_dir / "l_stack.fits"
            l_data = np.asarray(fits.getdata(luminance, memmap=False), dtype=np.float32) if luminance.exists() else None
            return np.asarray(cube, dtype=np.float32), header, name, l_data
    stacks = sorted(path for path in imaging_dir.glob("*_stack.fits") if not fits.getheader(path).get("HDRPART"))
    if not stacks:
        raise ValueError("No stacks to process: run Apply Review & Build Color first")
    chosen = next((path for path in stacks if path.name == "l_stack.fits"), stacks[0])
    data, header = read_fits(chosen)
    return np.asarray(data, dtype=np.float32)[None], header, chosen.name, None


def _write_preview(planes: np.ndarray, path: Path) -> None:
    sample = planes[:, ::2, ::2]
    levels = auto_stretches(sample[np.isfinite(sample)], ("mtf",))["mtf"]
    x = (np.nan_to_num(planes, nan=levels["black"]) - levels["black"]) / (levels["white"] - levels["black"])
    display = np.flipud(np.moveaxis(transfer(x, "mtf", levels["param"]), 0, -1))
    image = np.asarray(np.clip(display, 0, 1) * 255, dtype=np.uint8)
    Image.fromarray(image[..., 0] if image.shape[-1] == 1 else image, "L" if image.shape[-1] == 1 else "RGB").save(path)


def process_image(imaging_dir: Path, options: dict | None = None, log=print) -> dict[str, object]:
    """Run the processing steps on an imaging/ folder's stacks; returns a summary of what was done."""
    imaging_dir = Path(imaging_dir)
    options = process_options(options)
    planes, header, source, luminance = _load(imaging_dir)
    colour = planes.shape[0] == 3
    steps: list[dict[str, object]] = []
    ha_path = imaging_dir / "ha_line.fits"
    ha_line = ha_header = None
    if colour and ha_path.exists():
        # In the cube's red units (R, or L for a synthetic red), as written by the colour build.
        ha_line = np.asarray(fits.getdata(ha_path, memmap=False), dtype=np.float32)
        ha_header = fits.getheader(ha_path)
    if luminance is not None and luminance.shape != planes.shape[1:]:
        luminance = None
    if ha_line is not None and ha_line.shape != planes.shape[1:]:
        ha_line = None

    if options["crop"]:
        extra = [plane for plane in (luminance, ha_line) if plane is not None]
        # Edges seen by only some frames (dithering, drift, meridian flips) carry
        # a different mix of flat-field leftovers and show as steps when stretched.
        coverage_path = imaging_dir / "coverage.fits"
        partial = ""
        if coverage_path.exists():
            coverage = np.asarray(fits.getdata(coverage_path, memmap=False), dtype=np.float32) / 100.0
            if coverage.shape == planes.shape[1:]:
                extra.append(np.where(coverage >= COVERAGE_CROP, 1.0, np.nan).astype(np.float32))
                partial = f" by at least {100 * COVERAGE_CROP:.0f}% of the frames"
        y0, y1, x0, x1 = crop_box([*planes, *extra])
        if (y0, x0, y1, x1) != (0, 0, *planes.shape[1:]):
            planes = planes[:, y0:y1, x0:x1]
            luminance = luminance[y0:y1, x0:x1] if luminance is not None else None
            ha_line = ha_line[y0:y1, x0:x1] if ha_line is not None else None
            header = header.copy()
            if "CRPIX1" in header:
                header["CRPIX1"] = float(header["CRPIX1"]) - x0
                header["CRPIX2"] = float(header["CRPIX2"]) - y0
        steps.append({"step": "crop", "box": {"y0": y0, "y1": y1, "x0": x0, "x1": x1}})
        log(f"DSO processing: cropped to {x1 - x0} x {y1 - y0} px (area every filter covers{partial})")

    order = BACKGROUND_ORDERS[options["background"]]
    if options["background"] == "mesh":
        block = int(np.clip(min(planes.shape[1:]) // MESH_BLOCKS, 32, 320))
        sky = mesh_sky_mask(planes)
        planes = np.stack([np.where(np.isfinite(plane), plane - mesh_background(plane, sky, block), np.nan)
                           for plane in planes]).astype(np.float32)
        if luminance is not None:
            luminance = (luminance - mesh_background(luminance, sky, block)).astype(np.float32)
        steps.append({"step": "background", "model": "mesh", "block": block,
                      "sky_fraction": round(float(sky.mean()), 3)})
        log(f"DSO processing: background removed with a {block}-px mesh ({100 * sky.mean():.0f}% of pixels are sky "
            "between stars); follows patchy sky, so use it for star fields, not nebulae or large galaxies")
    elif order:
        # At least ~12 sky blocks across the short side, so the surface is
        # constrained once stars and nebulae are rejected.
        block = int(np.clip(min(planes.shape[1:]) // 12, 16, 64))
        planes = np.stack([flatten_background(plane, order=order, block=block) for plane in planes])
        if luminance is not None:
            luminance = flatten_background(luminance, order=order, block=block)
        steps.append({"step": "background", "order": order})
        log(f"DSO processing: background gradient removed (polynomial order {order}); sky set to zero in every channel")
    else:
        sky = [_clipped_sky(plane[np.isfinite(plane)][::7])[0] for plane in planes]
        planes = np.stack([plane - np.float32(level) for plane, level in zip(planes, sky)])
        if luminance is not None:
            luminance = luminance - np.float32(_clipped_sky(luminance[np.isfinite(luminance)][::7])[0])

    red_scale = blue_scale = 1.0
    out_dir = imaging_dir / PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / STAR_COLOUR_PLOT).unlink(missing_ok=True)
    if colour and options["color"] != "off":
        info = None
        if options["color"] == "gaia":
            if header_has_wcs(header):
                try:
                    measured = measure_gaia_star_colours(
                        planes, header, catalog=lambda h, s: _gaia_stars(h, s, cache=out_dir / GAIA_CACHE))
                    planes, measured, check = _apply_channel_check(planes, measured, options, ha_line is not None, log)
                    red_scale, blue_scale, info = color_scales_from_gaia(*planes, header, measured=measured)
                    info["channel_check"] = check
                    plot = write_star_colour_plot(
                        out_dir / STAR_COLOUR_PLOT, measured, red_scale, blue_scale,
                        note=("channels reordered: " + check["best"].replace("_", " ")) if check.get("applied") else "")
                    if plot is not None:
                        info["plot"] = str(plot.resolve())
                except Exception as exc:  # offline, sparse field: fall back to the average star
                    log(f"DSO processing: Gaia colour calibration unavailable ({exc}); using the average star")
                    info = None
            else:
                log("DSO processing: no plate solution for Gaia colour calibration; using the average star")
        if info is None:
            try:
                red_scale, blue_scale, info = color_scales_from_stars(*planes)
            except ValueError as exc:
                info = {"method": "none", "reason": str(exc)}
                log(f"DSO processing: colour calibration skipped ({exc})")
        if info.get("method") != "none":
            planes = np.stack([planes[0] * np.float32(red_scale), planes[1], planes[2] * np.float32(blue_scale)])
            log(f"DSO processing: colour calibrated from {info['stars']} "
                + ("isolated Gaia DR3 stars (solar BP-RP made white)" if info["method"] == "gaia"
                   else "stars (average star white)")
                + f": R x{red_scale:.3f}, B x{blue_scale:.3f}"
                + (f"; star colours follow Gaia to ±{info['scatter']['R']:.2f} (R/G), ±{info['scatter']['B']:.2f} "
                   f"(B/G) in ln units; plot {STAR_COLOUR_PLOT}" if info["method"] == "gaia" else ""))
        steps.append({"step": "color", **info, "red_scale": red_scale, "blue_scale": blue_scale})

    if colour and ha_line is not None:
        strength = options["ha_strength"] if options["ha_strength"] is not None else float(ha_header.get("HASTREN", 1.0))
        if strength > 0:
            line = np.nan_to_num(ha_line) * np.float32(strength)
            planes[0] += line * np.float32(red_scale)
            planes[2] += line * np.float32(float(ha_header.get("HABSCAL", 0.0)) * blue_scale)
            if luminance is not None:
                luminance = luminance + line * np.float32(float(ha_header.get("HALSCAL", 1.0)))
            log(f"DSO processing: Hα added at strength {strength:g}"
                + (" (with its Hβ share in blue)" if ha_header.get("HABSCAL") else ""))
        steps.append({"step": "halpha", "strength": strength})

    if options["deconvolution"] > 0:
        # Deconvolve the detail channel: L when it will be combined, else every plane.
        use_l = colour and luminance is not None and options["lrgb_weight"] > 0
        target = luminance if use_l else np.nanmean(planes, axis=0)
        try:
            psf, psf_info = measure_psf(target)
            protect = bright_star_cores(target, psf_info["fwhm"])
            if use_l:
                luminance, info = richardson_lucy(luminance, psf, options["deconv_iterations"],
                                                  options["deconvolution"], protect)
            else:
                results = [richardson_lucy(plane, psf, options["deconv_iterations"], options["deconvolution"], protect)
                           for plane in planes]
                planes, info = np.stack([plane for plane, _ in results]), results[0][1]
            steps.append({"step": "deconvolution", "channel": "L" if use_l else "all", **psf_info, **info})
            log(f"DSO processing: Richardson-Lucy deconvolution of {'L' if use_l else 'every channel'}, "
                f"{options['deconv_iterations']} iterations, amount {options['deconvolution']:g}; PSF from "
                f"{psf_info['stars']} stars (FWHM {psf_info['fwhm']:.2f} px); deringing: bright star cores "
                "protected, no dark rings below the local sky")
        except ValueError as exc:
            steps.append({"step": "deconvolution", "skipped": str(exc)})
            log(f"DSO processing: deconvolution skipped ({exc})")

    if colour and luminance is not None and options["lrgb_weight"] > 0:
        planes, info = lrgb_combine(planes, luminance, options["lrgb_weight"])
        steps.append({"step": "lrgb", "weight": options["lrgb_weight"], **info})
        log("DSO processing: " + (f"LRGB: detail from L (weight {options['lrgb_weight']:g}), colour from RGB"
                                  if info["applied"] else f"LRGB skipped ({info['reason']})"))

    if colour and options["scnr"] > 0:
        planes = scnr_green(planes, options["scnr"])
        steps.append({"step": "scnr", "amount": options["scnr"]})
        log(f"DSO processing: green removed (SCNR average neutral, amount {options['scnr']:g})")

    # Star edits beyond plain reduction need the star layer on its own.
    separate = options["starless"] or options["halo_reduction"] > 0 or options["star_saturation"] > 0
    stars = None
    if separate:
        planes, stars, star_mask, info = separate_stars(planes)
        steps.append({"step": "star_separation", **info})
        log(f"DSO processing: {info['stars']} stars separated from the starless image "
            f"(FWHM {info['fwhm']:.1f} px, {100 * info['masked_fraction']:.1f}% of pixels under stars)")

    mask = size = fwhm = None
    if not separate and (options["sharpen"] > 0 or options["star_reduction"] > 0 or options["noise_reduction"] > 0
                         or (colour and options["colour_noise"] > 0)):
        mask, size, fwhm = star_mask_and_component(np.nanmean(planes, axis=0))
    if colour and options["colour_noise"] > 0:
        planes, info = colour_noise_reduction(planes, options["colour_noise"], mask)
        steps.append({"step": "colour_noise", "amount": options["colour_noise"], **info})
        log(f"DSO processing: colour noise reduction {options['colour_noise']:g} (colour smoothed over "
            f"{info['smoothing_px']:g} px in the sky and faded to neutral where it is only noise; "
            "stars keep their colour, detail untouched)")
    if options["noise_reduction"] > 0 or options["sharpen"] > 0:
        # Stars keep their own pixels: thresholding their wavelet wings leaves
        # halos, and their signal-to-noise needs no smoothing. A starless image
        # needs no protection.
        denoised = [wavelet_denoise(plane, options["noise_reduction"], options["sharpen"], mask) for plane in planes]
        planes = np.stack(denoised if mask is None else [mask * plane + (1.0 - mask) * result
                                                         for plane, result in zip(planes, denoised)]).astype(np.float32)
        steps.append({"step": "wavelets", "noise_reduction": options["noise_reduction"], "sharpen": options["sharpen"]})
        log(f"DSO processing: wavelet noise reduction {options['noise_reduction']:g}"
            + (f", sharpening {options['sharpen']:g}" if options["sharpen"] > 0 else "")
            + (" on the starless image" if separate else " (stars protected)"))
    if separate:
        fwhm = next(step["fwhm"] for step in steps if step["step"] == "star_separation")
        if options["star_reduction"] > 0 or options["halo_reduction"] > 0 or options["star_saturation"] > 0:
            stars = edit_star_layer(stars, fwhm, options["star_reduction"], options["halo_reduction"],
                                    options["star_saturation"])
            steps.append({"step": "star_layer", "reduction": options["star_reduction"],
                          "halo": options["halo_reduction"], "saturation": options["star_saturation"]})
            log(f"DSO processing: star layer edited (size {options['star_reduction']:g}, halo "
                f"{options['halo_reduction']:g}, colour {options['star_saturation']:g})")
    elif options["star_reduction"] > 0:
        planes = reduce_stars(planes, options["star_reduction"], mask, size)
        steps.append({"step": "star_reduction", "amount": options["star_reduction"], "fwhm": fwhm, "opening": size})
        log(f"DSO processing: stars reduced (amount {options['star_reduction']:g}, FWHM {fwhm:.1f} px)")

    out_dir = imaging_dir / PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_header = header.copy()
    out_header["PROCESSD"] = (True, "neon DSO processing; see processing.json")
    out_header["PROCSRC"] = (source, "stack processed")
    output = out_dir / PROCESSED_NAME
    combined = planes + stars if stars is not None else planes
    write_fits(output, combined if colour else combined[0], out_header)
    layer_paths = {}
    for name in (STARLESS_NAME, STARS_NAME, "star_mask.fits"):
        (out_dir / name).unlink(missing_ok=True)
    if stars is not None and options["starless"]:
        # Layers for recombining with a separate star stretch in the viewer.
        for name, data in ((STARLESS_NAME, planes), (STARS_NAME, stars)):
            layer_header = out_header.copy()
            layer_header["LAYER"] = ("starless" if name == STARLESS_NAME else "stars", "processed = starless + stars")
            write_fits(out_dir / name, data if colour else data[0], layer_header)
            layer_paths[name.removesuffix(".fits")] = str((out_dir / name).resolve())
        write_fits(out_dir / "star_mask.fits", star_mask, out_header)
        layer_paths["star_mask"] = str((out_dir / "star_mask.fits").resolve())
    preview = out_dir / PROCESSED_PREVIEW
    _write_preview(combined, preview)
    summary = {"processed": str(output.resolve()), "preview": str(preview.resolve()), "source": source,
               "colour": colour, "options": options, "steps": steps, "layers": layer_paths or None,
               "width": int(combined.shape[2]), "height": int(combined.shape[1])}
    (out_dir / "processing.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    log(f"DSO processing: finished image {output}")
    return summary


def process_reviewed_image(output_dir: Path, options: dict | None = None, log=print) -> dict[str, object]:
    """Process a DSO run's colour build and record the result in its calibration manifest."""
    from .preprocessing import _load_calibration_manifest, _write_calibration_manifest
    output_dir = Path(output_dir)
    manifest = _load_calibration_manifest(output_dir)
    products = (manifest or {}).get("color_products") or (manifest or {}).get("imaging_products")
    if not products:
        raise ValueError("Build the image first: Apply Review & Build Color writes the stacks this processes")
    summary = process_image(output_dir / "imaging", options, log)
    for key in ("color_products", "imaging_products"):
        if isinstance(manifest.get(key), dict):
            manifest[key]["processed"] = summary
    _write_calibration_manifest(output_dir, manifest)
    return summary
