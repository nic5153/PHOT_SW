"""Local, conservative image-difference survey (no reporting or network calls).

This is a global Gaussian PSF matcher, not an optimal or spatially varying DIA
solver. Products are discovery *candidates*. In crowded galaxy fields a human
must inspect subtraction, calibration, moving objects and external catalogs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord, proj_plane_pixel_scales, skycoord_to_pixel
from scipy import ndimage

from .calibration import (_flat_dark_matches, calibrate_light, create_master_dark,
                          create_master_flat, validate_calibration_metadata)
from .fitsio import discover_fits, header_has_wcs, observation_jd, read_fits, write_fits
from .wcs_solver import ensure_wcs

VERSION = 1
LIMITATIONS = [
    "Global Gaussian PSF matching: spatial PSF changes and the crowded M31 background can leave residuals; inspect every candidate.",
    "Difference flux measures change relative to the fixed reference; it is not automatically the object's total flux or magnitude.",
    "Three independent input exposures share reference noise; they are not three independent template-noise realizations.",
    "No automatic transient classification or submission. Moving-object, catalog and ghost checks require review.",
]


def _finite(value, default=None):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def validate_survey_config(config: dict) -> dict:
    result = dict(config)
    if not result.get("input_dir") or not result.get("output_dir"):
        raise ValueError("Survey input_dir and output_dir are required")
    result["input_dir"] = str(Path(result["input_dir"]).resolve())
    result["output_dir"] = str(Path(result["output_dir"]).resolve())
    if result["input_dir"] == result["output_dir"]:
        raise ValueError("Use a separate survey output directory")
    for key in ("reference_paths", "lights", "darks", "flats", "dark_flats"):
        if result.get(key) is not None and not isinstance(result[key], (list, tuple)):
            raise ValueError(f"{key} must be a list of FITS paths")
        result[key] = list(dict.fromkeys(str(Path(p).resolve()) for p in result.get(key, [])))
    for key, default, low, high in (("group_gap_minutes", 20, 1, 120),
                                  ("expected_frames", 3, 3, 100),
                                  ("min_snr", 5, 3, 100),
                                  ("max_candidates_per_visit", 100, 1, 1000)):
        value = _finite(result.get(key, default))
        if value is None or not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
        result[key] = int(value) if key in {"expected_frames", "max_candidates_per_visit"} else value
    for key in ("gain_e_per_adu", "astrometric_systematic_arcsec"):
        if result.get(key) not in (None, ""):
            value = _finite(result[key])
            if value is None or value <= 0:
                raise ValueError(f"{key} must be positive when provided")
            result[key] = value
        else:
            result[key] = None
    result.setdefault("solver", "auto")
    result.setdefault("equipment", {})
    return result


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(path):
    # Read through the image HDU helper so extension-HDU cameras are supported.
    data, header = read_fits(Path(path))
    exposure = _finite(header.get("EXPTIME", header.get("EXPOSURE")))
    jd = observation_jd(header)
    if exposure is None or exposure <= 0 or jd is None:
        raise ValueError(f"{Path(path).name}: positive exposure and valid UTC timing are required")
    return dict(path=str(Path(path).resolve()), header=header, shape=data.shape,
                exposure=exposure, jd=jd, filter=str(header.get("FILTER", "Unspecified")).strip(),
                instrument=str(header.get("INSTRUME", "Unspecified")), sha256=_hash_file(path))


def _group_key(meta):
    header = meta["header"]
    return (meta["filter"].casefold(), meta["instrument"], meta["shape"],
            *[str(header.get(k, "")) for k in ("XBINNING", "YBINNING", "GAIN", "OFFSET", "READMODE", "HCG", "HDR")])


def group_survey_frames(metadata, gap_minutes=20):
    groups = {}
    for item in metadata:
        groups.setdefault(_group_key(item), []).append(item)
    result = []
    for items in groups.values():
        current = []
        for item in sorted(items, key=lambda v: v["jd"]):
            day = Time(item["jd"], format="jd").utc.iso[:10]
            if current and (day != current[-1]["day"] or
                            (item["jd"] - current[-1]["jd"]) * 1440 > gap_minutes):
                result.append(current)
                current = []
            current.append({**item, "day": day})
        if current:
            result.append(current)
    return sorted(result, key=lambda items: items[0]["jd"])


def _robust_sigma(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _sky(data):
    # Modest tiles suppress stars without allocating a full median-filter cube.
    step = max(16, min(64, min(data.shape) // 5))
    small = np.empty((math.ceil(data.shape[0] / step), math.ceil(data.shape[1] / step)))
    for y in range(small.shape[0]):
        for x in range(small.shape[1]):
            tile = data[y * step:(y + 1) * step, x * step:(x + 1) * step]
            vals = tile[np.isfinite(tile)]
            small[y, x] = np.median(vals) if vals.size else np.nan
    fill = np.nanmedian(small) if np.isfinite(small).any() else 0
    small = np.nan_to_num(small, nan=fill)
    return ndimage.zoom(small, (data.shape[0] / small.shape[0], data.shape[1] / small.shape[1]), order=1)[:data.shape[0], :data.shape[1]].astype("f4")


def _stars(data, max_stars=100):
    residual = data - _sky(data)
    noise = max(_robust_sigma(residual[::2, ::2]), 1e-8)
    peaks = np.isfinite(residual) & (residual > 8 * noise) & (residual == ndimage.maximum_filter(np.nan_to_num(residual, nan=-1e20), size=9))
    peaks[:9] = peaks[-9:] = False
    peaks[:, :9] = peaks[:, -9:] = False
    ys, xs = np.nonzero(peaks)
    order = np.argsort(residual[ys, xs])[::-1][:max_stars]
    stars = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        cut = residual[y-5:y+6, x-5:x+6]
        yy, xx = np.indices(cut.shape)
        weights = np.maximum(cut - np.percentile(cut, 25), 0)
        total = weights.sum()
        if total <= 0:
            continue
        cx, cy = (weights * xx).sum() / total, (weights * yy).sum() / total
        vx, vy = (weights * (xx-cx)**2).sum()/total, (weights * (yy-cy)**2).sum()/total
        fwhm = 2.355 * np.sqrt((vx + vy) / 2)
        if 1.3 < fwhm < 8 and min(vx, vy) > 0 and max(vx, vy) / min(vx, vy) < 2.5:
            stars.append(dict(x=float(x+cx-5), y=float(y+cy-5), fwhm=float(fwhm), flux=float(total)))
    return stars


def _calibrated(meta, config, output, log, *, reference=False):
    data, header = read_fits(Path(meta["path"]))
    flags = []
    dark = np.zeros_like(data)
    dark_variance = np.zeros_like(data)
    flat = np.ones_like(data)
    if not reference:
        darks = [Path(p) for p in config["darks"]]
        matches = [p for p in darks if _flat_dark_matches(header, read_fits(p)[1])]
        if darks and not matches:
            raise ValueError(f"No exposure/settings-matched dark for {Path(meta['path']).name}")
        flats = [Path(p) for p in config["flats"] if str(read_fits(p)[1].get("FILTER", "Unspecified")).casefold() == meta["filter"].casefold()]
        if config["flats"] and not flats:
            raise ValueError(f"No flat for filter {meta['filter']}")
        validate_calibration_metadata(matches, flats, [Path(meta["path"])], log, [Path(p) for p in config["dark_flats"]])
        dark = create_master_dark(matches, log, shape=data.shape)
        if len(matches) > 1:
            cube = np.stack([read_fits(p)[0] for p in matches])
            dark_variance = 1.571 * np.var(cube, axis=0, ddof=1) / len(matches)
        flat = create_master_flat(flats, dark, log, dark_paths=matches, dark_flat_paths=[Path(p) for p in config["dark_flats"]])
        data, header = calibrate_light(Path(meta["path"]), dark, flat)
        if not matches:
            flags.append("dark_calibration_missing")
        if not flats:
            flags.append("flat_calibration_missing")
    # Solve a scratch copy: input camera files and their neighboring files stay intact.
    scratch = output / "solves" / f"{meta['sha256'][:16]}.fits"
    write_fits(scratch, data, header)
    header = ensure_wcs(scratch, header, config["solver"], output, log)
    if not header_has_wcs(header):
        raise ValueError(f"No valid celestial WCS for {Path(meta['path']).name}; selection/detection is blocked")
    background = _sky(data)
    noise = max(_robust_sigma((data-background)[::2, ::2]), 1e-4)
    gain = config.get("gain_e_per_adu")
    variance = np.full(data.shape, noise**2, dtype="f4") + dark_variance / np.maximum(flat, 1e-6)**2
    if gain:
        variance += np.maximum(data-background, 0) / (gain * np.maximum(flat, 1e-6))
    else:
        flags.append("gain_unknown_source_poisson_error_incomplete")
    if config["flats"] and not reference:
        flags.append("flat_master_uncertainty_not_modeled")
    stars = _stars(data)
    if len(stars) < 4:
        raise ValueError(f"{Path(meta['path']).name}: fewer than four usable PSF stars")
    fwhm = float(np.median([s["fwhm"] for s in stars]))
    saturation = _finite(header.get("SATURATE"), 65535)
    hot = dark > float(np.median(dark)) + max(8 * _robust_sigma(dark), 30)
    bad = (~np.isfinite(data)) | (data >= saturation) | hot
    bad = ndimage.binary_dilation(bad, iterations=2)
    if reference and header.get("NEONREF"):
        saved_variance = Path(meta["path"]).with_name(Path(meta["path"]).stem+"_variance.fits")
        if not saved_variance.exists():
            raise ValueError("Built reference is missing its propagated variance product")
        variance = read_fits(saved_variance)[0]
        if variance.shape != data.shape:
            raise ValueError("Reference variance shape differs from reference image")
    return dict(meta, header=header, data=(data-background)/meta["exposure"],
                total=data/meta["exposure"], variance=variance/meta["exposure"]**2,
                bad=bad, fwhm=fwhm, stars=stars, sky_adu=float(np.nanmedian(background)), flags=flags)


def _resample(data, variance, bad, source_header, target_header, shape):
    """Bilinear reprojection with squared interpolation weights for variance."""
    source, target = WCS(source_header).celestial, WCS(target_header).celestial
    output = np.full(shape, np.nan, dtype="f4")
    varout = np.full(shape, np.nan, dtype="f4")
    mask = np.ones(shape, dtype=bool)
    for begin in range(0, shape[0], 128):
        end = min(shape[0], begin+128)
        yy, xx = np.mgrid[begin:end, 0:shape[1]]
        sky = pixel_to_skycoord(xx, yy, target, origin=0)
        sx, sy = skycoord_to_pixel(sky, source, origin=0)
        x0, y0 = np.floor(np.nan_to_num(sx, nan=-2)).astype(int), np.floor(np.nan_to_num(sy, nan=-2)).astype(int)
        valid = np.isfinite(sx) & np.isfinite(sy) & (x0 >= 0) & (y0 >= 0) & (x0+1 < data.shape[1]) & (y0+1 < data.shape[0])
        x0 = np.clip(x0, 0, data.shape[1]-2)
        y0 = np.clip(y0, 0, data.shape[0]-2)
        dx, dy = sx-x0, sy-y0
        summed, v = np.zeros_like(sx), np.zeros_like(sx)
        for ox, oy, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)), (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
            value, noise = data[y0+oy, x0+ox], variance[y0+oy, x0+ox]
            contributing = weight > 1e-7
            valid &= ~(contributing & (bad[y0+oy, x0+ox] | ~np.isfinite(value) | ~np.isfinite(noise)))
            summed += weight * np.nan_to_num(value)
            v += weight**2 * np.nan_to_num(noise)
        output[begin:end] = np.where(valid, summed, np.nan)
        varout[begin:end] = np.where(valid, v, np.nan)
        mask[begin:end] = ~valid
    return output, varout, mask


def _smooth(data, variance, bad, sigma):
    if sigma < .08:
        return data.copy(), variance.copy(), bad.copy()
    radius = max(1, int(math.ceil(4*sigma)))
    x = np.arange(-radius, radius+1)
    kernel = np.exp(-.5*(x/sigma)**2)
    kernel /= kernel.sum()
    smooth = ndimage.convolve1d(ndimage.convolve1d(np.nan_to_num(data), kernel, axis=0), kernel, axis=1)
    var = ndimage.convolve1d(ndimage.convolve1d(np.nan_to_num(variance), kernel**2, axis=0), kernel**2, axis=1)
    mask = ndimage.maximum_filter(bad, size=2*radius+1)
    smooth[mask] = var[mask] = np.nan
    return smooth, var, mask


def _aperture(data, variance, x, y, radius, correction=1.):
    extent = int(math.ceil(3*radius))
    x0, x1 = max(0, int(x)-extent), min(data.shape[1], int(x)+extent+1)
    y0, y1 = max(0, int(y)-extent), min(data.shape[0], int(y)+extent+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(xx-x, yy-y)
    signal, ring = distance <= radius, (distance >= 2*radius) & (distance <= 3*radius)
    cut, var = data[y0:y1, x0:x1], variance[y0:y1, x0:x1]
    valid = np.isfinite(cut) & np.isfinite(var) & (var > 0)
    if np.sum(signal & valid) < .95*np.sum(signal) or np.sum(ring & valid) < 15:
        return None
    ring &= valid
    signal &= valid
    background = float(np.median(cut[ring]))
    flux = float(np.sum(cut[signal] - background))
    # Approximate variance of median sky from independent-pixel variance, then
    # inflate the *aperture* error using empirical blank-aperture scatter.
    error = math.sqrt(float(np.sum(var[signal]) + signal.sum()**2*1.571*np.sum(var[ring])/ring.sum()**2))*correction
    return dict(flux=flux, error=error, snr=flux/error if error > 0 else 0, radius=radius,
                annulus_inner=2*radius, annulus_outer=3*radius, background=background)


def _centroid(data, x, y, fwhm):
    radius = max(2, int(math.ceil(fwhm)))
    x0, y0 = max(0, int(round(x))-radius), max(0, int(round(y))-radius)
    cut = data[y0:min(data.shape[0], y0+2*radius+1), x0:min(data.shape[1], x0+2*radius+1)]
    yy, xx = np.indices(cut.shape)
    weight = np.maximum(np.nan_to_num(cut, nan=0)-np.nanmedian(cut), 0)
    if weight.sum() <= 0:
        return float(x), float(y), None
    cx, cy = float(np.sum(xx*weight)/weight.sum()), float(np.sum(yy*weight)/weight.sum())
    f = 2.355*math.sqrt(float(np.sum(((xx-cx)**2+(yy-cy)**2)*weight)/(2*weight.sum())))
    return cx+x0, cy+y0, f


def _noise_correction(data, variance, radius):
    ratios = []
    step = max(12, int(radius*7))
    for y in range(step, data.shape[0]-step, step):
        for x in range(step, data.shape[1]-step, step):
            item = _aperture(data, variance, x, y, radius)
            if item:
                ratios.append(item["snr"])
    # This includes correlated resampling/kernel noise and residual background.
    return max(1., _robust_sigma(ratios)) if len(ratios) >= 8 else 1.


def _reference(frames, config, folder, log, calibrated=True):
    prepared = [_calibrated(m, config, folder, log, reference=calibrated) for m in frames]
    anchor = prepared[0]
    target_fwhm = max(p["fwhm"] for p in prepared)
    arrays, variances, totals = [], [], []
    for frame in prepared:
        data, var, bad = _resample(frame["data"], frame["variance"], frame["bad"], frame["header"], anchor["header"], anchor["shape"])
        total, _, _ = _resample(frame["total"], frame["variance"], frame["bad"], frame["header"], anchor["header"], anchor["shape"])
        sigma = math.sqrt(max(0, target_fwhm**2-frame["fwhm"]**2))/2.355
        data, var, _ = _smooth(data, var, bad, sigma)
        total, _, _ = _smooth(total, frame["variance"] if total.shape == frame["variance"].shape else var, bad, sigma)
        arrays.append(data)
        variances.append(var)
        totals.append(total)
    array, vars_ = np.stack(arrays), np.stack(variances)
    good = np.isfinite(array) & np.isfinite(vars_)
    count = good.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        combined = np.nansum(array, axis=0)/np.maximum(count, 1)
        variance = np.nansum(vars_, axis=0)/np.maximum(count, 1)**2
        total = np.nansum(np.stack(totals), axis=0)/np.maximum(count, 1)
    combined[count == 0] = variance[count == 0] = total[count == 0] = np.nan
    return dict(data=combined, total=total, variance=variance, bad=count == 0, fwhm=target_fwhm,
                header=anchor["header"], shape=anchor["shape"], stars=_stars(total),
                paths=[f["path"] for f in frames], sha256=[f["sha256"] for f in frames],
                last_jd=max(f["jd"] for f in frames), filter=anchor["filter"],
                exposure_seconds=sum(f["exposure"] for f in frames), flags=sorted(set(flag for p in prepared for flag in p["flags"])))


def build_reference(config, reviewed_paths, log=lambda _: None, progress=lambda *_: None):
    config = validate_survey_config(config)
    paths = list(dict.fromkeys(str(Path(p).resolve()) for p in reviewed_paths))
    if not paths:
        raise ValueError("Explicit reviewed reference exposures are required")
    folder = Path(config["output_dir"])/"references"
    metadata = [_metadata(p) for p in paths]
    grouped = {}
    for item in metadata:
        grouped.setdefault(_group_key(item), []).append(item)
    products = []
    for group in grouped.values():
        ref = _reference(group, config, folder, log, calibrated=False)
        key = hashlib.sha256("".join(ref["sha256"]).encode()).hexdigest()[:16]
        path = folder/f"reference_{key}.fits"
        header = ref["header"].copy()
        header["EXPTIME"] = 1.0
        header["BUNIT"] = "ADU/s"
        header["DATE-AVG"] = Time(ref["last_jd"], format="jd").utc.isot
        header["NEONREF"] = True
        header["NCOMBINE"] = len(group)
        header["REFEXP"] = ref["exposure_seconds"]
        header["REFEND"] = max(g["jd"]+g["exposure"]/172800 for g in group)
        # Store total calibrated image; subtraction recomputes smooth background.
        write_fits(path, ref["total"], header)
        write_fits(path.with_name(path.stem+"_variance.fits"), ref["variance"], header)
        provenance = dict(path=str(path), inputs=[dict(path=m["path"], sha256=m["sha256"], jd=m["jd"]) for m in group],
                          filter=ref["filter"], last_jd=ref["last_jd"], exposure_seconds=ref["exposure_seconds"],
                          reviewed_selection=True, flags=ref["flags"], method="mean of calibrated globally PSF-matched exposures")
        _atomic_json(path.with_suffix(".json"), provenance)
        products.append(provenance)
    manifest = folder/"reference_manifest.json"
    _atomic_json(manifest, dict(version=VERSION, references=products))
    return dict(reference_paths=[p["path"] for p in products], manifest=str(manifest), references=products)


def _photometric_calibration(config, frame, data, variance, header, radius):
    catalog_path = config.get("photometric_catalog")
    if not catalog_path:
        return dict(status="missing", stars=[], zeropoint=None, zeropoint_error=None)
    band = str(config.get("reporting_band", "")).strip()
    stars, values, errors = [], [], []
    with Path(catalog_path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ra, dec, mag = _finite(row.get("ra_deg")), _finite(row.get("dec_deg")), _finite(row.get("magnitude", row.get("mag")))
            if None in (ra, dec, mag) or not band or str(row.get("band", "")).casefold() != band.casefold():
                continue
            x, y = skycoord_to_pixel(SkyCoord(ra, dec, unit="deg", frame="icrs"), WCS(header).celestial, origin=0)
            measured = _aperture(data, variance, float(x), float(y), radius)
            if not measured or measured["snr"] < 20 or measured["flux"] <= 0:
                continue
            zp = mag + 2.5*math.log10(measured["flux"])
            error = math.hypot(1.085736/measured["snr"], _finite(row.get("magnitude_error", row.get("mag_error")), .03))
            values.append(zp)
            errors.append(error)
            stars.append(dict(id=row.get("id", ""), catalog=row.get("catalog", "local CSV (source unspecified)"),
                              ra_deg=ra, dec_deg=dec, magnitude=mag, band=band, zeropoint=zp, uncertainty=error,
                              flux_adu_per_second=measured["flux"], aperture_radius_pixels=radius,
                              annulus_inner_pixels=2*radius, annulus_outer_pixels=3*radius))
    if len(values) < 3:
        return dict(status="insufficient_catalog_stars", stars=stars, zeropoint=None, zeropoint_error=None)
    values, errors = np.asarray(values), np.asarray(errors)
    keep = np.abs(values-np.median(values)) <= max(.1, 3*_robust_sigma(values))
    if keep.sum() < 3:
        return dict(status="inconsistent_catalog_stars", stars=stars, zeropoint=None, zeropoint_error=None)
    zp = float(np.median(values[keep]))
    error = max(float(np.sqrt(np.sum(errors[keep]**2))/keep.sum()), _robust_sigma(values[keep])/math.sqrt(keep.sum()))
    return dict(status="instrumental_catalog_zeropoint", stars=[star for star, good in zip(stars, keep) if good],
                zeropoint=zp, zeropoint_error=error, band=band, source=str(catalog_path),
                caveat="No color transformation or crowding correction; confirm the reporting passband and comparison-star suitability.")


def _time(jd):
    time = Time(float(jd), format="jd", scale="utc")
    return dict(jd=float(jd), mjd=float(time.mjd), utc=time.isot+"Z")


def _process_visit(group, reference, config, folder, log):
    visit_id = hashlib.sha256("".join(sorted(m["sha256"] for m in group)).encode()).hexdigest()[:16]
    output = folder/"visits"/visit_id
    output.mkdir(parents=True, exist_ok=True)
    prepared = [_calibrated(m, config, output, log) for m in group]
    common_fwhm = max(reference["fwhm"], *[p["fwhm"] for p in prepared])
    radius = 1.5*common_fwhm
    ref_sigma = math.sqrt(max(0, common_fwhm**2-reference["fwhm"]**2))/2.355
    ref, refvar, refbad = _smooth(reference["data"], reference["variance"], reference["bad"], ref_sigma)
    diffs, currentvars, refvars, aligned, details = [], [], [], [], []
    for frame in prepared:
        data, var, bad = _resample(frame["data"], frame["variance"], frame["bad"], frame["header"], reference["header"], reference["shape"])
        total, _, _ = _resample(frame["total"], frame["variance"], frame["bad"], frame["header"], reference["header"], reference["shape"])
        sigma = math.sqrt(max(0, common_fwhm**2-frame["fwhm"]**2))/2.355
        data, var, bad = _smooth(data, var, bad, sigma)
        total, _, _ = _smooth(total, var, bad, sigma)
        # Fit throughput from robust stellar aperture ratios, with explicit support.
        ratios = []
        for star in reference["stars"]:
            a = _aperture(data, var, star["x"], star["y"], radius)
            b = _aperture(ref, refvar, star["x"], star["y"], radius)
            if a and b and a["snr"] > 20 and b["snr"] > 20 and b["flux"] > 0:
                ratios.append(a["flux"]/b["flux"])
        if len(ratios) < 4:
            raise ValueError("Fewer than four stars support transparency matching; visit requires review")
        scale = float(np.median(ratios))
        if not .2 < scale < 5:
            raise ValueError("Extreme transparency mismatch; visit requires review")
        scale_error = _robust_sigma(ratios)/math.sqrt(len(ratios))
        # Normalize all epochs into reference ADU/s. Scale uncertainty is systematic.
        data, var, total = data/scale, var/scale**2, total/scale
        difference = data-ref
        difference -= _sky(difference)
        bad |= refbad
        difference[bad] = np.nan
        variance = var+refvar+(ref*scale_error/scale)**2
        variance[bad] = np.nan
        correction = _noise_correction(difference, variance, radius)
        residual_star_snr = []
        for star in reference["stars"]:
            measurement = _aperture(difference, variance, star["x"], star["y"], radius, correction)
            if measurement:
                residual_star_snr.append(abs(measurement["snr"]))
        poor = (len(residual_star_snr) >= 4 and np.median(residual_star_snr) > 4) or correction > 3
        flags = frame["flags"] + (["poor_global_subtraction"] if poor else [])
        diffs.append(difference)
        currentvars.append(var+(ref*scale_error/scale)**2)
        refvars.append(refvar)
        aligned.append(total)
        details.append(dict(frame=frame, correction=correction, flags=flags, scale=scale,
                            scale_error=scale_error, variance=variance, common_fwhm=common_fwhm))
        hdr = reference["header"].copy()
        hdr["BUNIT"] = "ADU/s"
        hdr["DATE-AVG"] = Time(frame["jd"], format="jd").utc.isot
        write_fits(output/f"{Path(frame['path']).stem}_difference.fits", difference, hdr)
        hdr["BUNIT"] = "(ADU/s)^2"
        write_fits(output/f"{Path(frame['path']).stem}_variance.fits", variance, hdr)
    finite = np.isfinite(diffs)
    count = np.sum(finite, axis=0)
    mean = np.sum(np.where(finite, diffs, 0), axis=0)/np.maximum(count, 1)
    # Common reference noise is not divided by number of science exposures.
    variance = np.sum(np.where(finite, currentvars, 0), axis=0)/np.maximum(count, 1)**2+refvar
    discovery = np.sum(np.where(finite, aligned, 0), axis=0)/np.maximum(count, 1)
    covered = count >= config["expected_frames"]
    mean[~covered] = variance[~covered] = discovery[~covered] = np.nan
    header = reference["header"].copy()
    header["BUNIT"] = "ADU/s"
    mid = float(np.mean([m["jd"] for m in group]))
    header["DATE-AVG"] = Time(mid, format="jd").utc.isot
    header["EXPTIME"] = sum(m["exposure"] for m in group)
    products = {}
    for name, array in (("discovery", discovery), ("difference", mean), ("reference", reference["total"]), ("variance", variance), ("coverage", count)):
        hdr = header.copy()
        hdr["BUNIT"] = "(ADU/s)^2" if name == "variance" else "count" if name == "coverage" else "ADU/s"
        path = output/f"{name}.fits"
        write_fits(path, array, hdr)
        products[name] = str(path)
    variance_current = np.sum(np.where(finite, currentvars, 0), axis=0)/np.maximum(count, 1)**2
    write_fits(output/"science_variance.fits", variance_current, {**dict(header), "BUNIT": "(ADU/s)^2"})
    products["science_variance"] = str(output/"science_variance.fits")
    correction = max(_noise_correction(mean, variance, radius), *[d["correction"] for d in details])
    smoothed, smoothed_var, bad = _smooth(mean, variance, ~covered, common_fwhm/2.355)
    significance = np.divide(smoothed, np.sqrt(smoothed_var)*correction, out=np.zeros_like(mean), where=np.isfinite(smoothed_var)&(smoothed_var>0))
    edge = int(math.ceil(3*radius))
    peaks = (significance >= config["min_snr"]) & (significance == ndimage.maximum_filter(significance, size=max(5, int(common_fwhm*2)|1))) & ~bad
    peaks[:edge] = peaks[-edge:] = False
    peaks[:, :edge] = peaks[:, -edge:] = False
    ys, xs = np.nonzero(peaks)
    order = np.argsort(significance[ys, xs])[::-1][:config["max_candidates_per_visit"]]
    calibration = _photometric_calibration(config, None, discovery, variance, header, radius)
    calibration["catalog_source"] = calibration.get("source")
    calibration["comparison_stars"] = calibration["stars"]
    candidates = []
    scale_arcsec = float(np.mean(np.abs(proj_plane_pixel_scales(WCS(header).celestial)))*3600)
    for i in order:
        x, y, fitted_fwhm = _centroid(mean, float(xs[i]), float(ys[i]), common_fwhm)
        measurement = _aperture(mean, variance, x, y, radius, correction)
        if not measurement or measurement["snr"] < config["min_snr"]:
            continue
        confirmations = []
        for data, detail in zip(diffs, details):
            frame = detail["frame"]
            cx, cy, cfwhm = _centroid(data, x, y, common_fwhm)
            measured = _aperture(data, detail["variance"], cx, cy, radius, detail["correction"])
            if not measured or measured["snr"] < config["min_snr"] or math.hypot(cx-x, cy-y) > max(1., common_fwhm*.45):
                continue
            if cfwhm is None or not .55 < cfwhm/common_fwhm < 1.55:
                continue
            sky = pixel_to_skycoord(cx, cy, WCS(header).celestial, origin=0).icrs
            dx, dy = skycoord_to_pixel(sky, WCS(frame["header"]).celestial, origin=0)
            confirmations.append(dict(path=frame["path"], **_time(frame["jd"]), exposure_seconds=frame["exposure"],
                x=cx, y=cy, detector_x=float(dx), detector_y=float(dy), ra_deg=float(sky.ra.deg), dec_deg=float(sky.dec.deg),
                flux_adu=measured["flux"]*frame["exposure"], flux_error_adu=measured["error"]*frame["exposure"],
                flux_adu_per_second=measured["flux"], flux_error_adu_per_second=measured["error"], flux_kind="difference",
                snr=measured["snr"], fwhm_pixels=cfwhm, field_fwhm_pixels=common_fwhm, sky_adu=frame["sky_adu"],
                filter=frame["filter"], instrument=frame["instrument"], airmass=_finite(frame["header"].get("AIRMASS")), flags=detail["flags"]))
        if len(confirmations) < config["expected_frames"]:
            continue
        # A same-pixel artifact cannot be ruled out without calibration/dither.
        sky = pixel_to_skycoord(x, y, WCS(header).celestial, origin=0).icrs
        coordinate_scatter = float(np.sqrt(np.mean([(c["x"]-x)**2+(c["y"]-y)**2 for c in confirmations]))*scale_arcsec)
        centroid_sigma = max(common_fwhm*scale_arcsec/(2.355*measurement["snr"]), coordinate_scatter/math.sqrt(len(confirmations)))
        systematic = config.get("astrometric_systematic_arcsec")
        total_error = math.hypot(centroid_sigma, systematic) if systematic else None
        non_detection = _aperture(reference["total"], reference["variance"], x, y, radius, correction)
        zp, zp_error = calibration["zeropoint"], calibration["zeropoint_error"]
        differential_mag = zp-2.5*math.log10(measurement["flux"]) if zp is not None and measurement["flux"] > 0 else None
        limit = 5*non_detection["error"] if non_detection else None
        limiting_mag = zp-2.5*math.log10(limit) if zp is not None and limit and limit > 0 else None
        flags = sorted(set(flag for d in details for flag in d["flags"]))
        detector_span = math.hypot(np.ptp([c["detector_x"] for c in confirmations]), np.ptp([c["detector_y"] for c in confirmations]))
        blockers = flags + ["External catalog, moving-object, reflections/ghosts and crowded-field subtraction review required",
                            "Reference subtraction does not establish absence of a blended quiescent source", "Discovery total magnitude requires reviewed reference contribution and calibration"]
        if systematic is None:
            blockers.append("Absolute WCS systematic uncertainty is unknown")
        if zp is None:
            blockers.append("Calibrated discovery magnitude unavailable")
        if detector_span < 1:
            blockers.append("Insufficient detector displacement to independently exclude a fixed detector artifact")
        candidate_id = f"{visit_id}_{int(round(x))}_{int(round(y))}"
        candidates.append(dict(id=candidate_id, visit_id=visit_id, x=x, y=y, ra_deg=float(sky.ra.deg), dec_deg=float(sky.dec.deg),
            coordinate_frame="ICRS (J2000-aligned axes)", astrometry=dict(centroid_sigma_arcsec=centroid_sigma,
                frame_scatter_arcsec=coordinate_scatter, wcs_systematic_arcsec=systematic, total_sigma_arcsec=total_error,
                wcs_systematic_source=config.get("astrometric_systematic_source"), pixel_scale_arcsec=scale_arcsec),
            discovery=dict(**_time(min(c["jd"] for c in confirmations)), filter=group[0]["filter"], instrument=group[0]["instrument"],
                exposure_seconds=confirmations[0]["exposure_seconds"], visit_integration_seconds=sum(m["exposure"] for m in group),
                flux_kind="difference", flux_adu=measurement["flux"]*confirmations[0]["exposure_seconds"],
                flux_error_adu=measurement["error"]*confirmations[0]["exposure_seconds"], flux_adu_per_second=measurement["flux"],
                flux_error_adu_per_second=measurement["error"], snr=measurement["snr"], magnitude=None, magnitude_error=None,
                differential_magnitude=differential_mag, differential_magnitude_error=math.hypot(1.085736/measurement["snr"], zp_error) if zp_error is not None else None,
                reporting_band=config.get("reporting_band"), measurement_scope="visit mean, shared reference noise retained"),
            confirmations=confirmations, calibration=calibration,
            calibration_status=dict(darks_applied=bool(config["darks"]), flats_applied=bool(config["flats"])),
            registration_check=dict(status="passed", frame_scatter_arcsec=coordinate_scatter,
                                    note="Independent difference-image centroids agree on the common sky grid"),
            last_non_detection=dict(**_time(reference["last_jd"]), filter=reference["filter"], exposure_seconds=reference["exposure_seconds"],
                limit_flux_adu=limit*reference["exposure_seconds"] if limit else None, limiting_magnitude=limiting_mag,
                forced_flux_adu=non_detection["flux"]*reference["exposure_seconds"] if non_detection else None,
                forced_flux_error_adu=non_detection["error"]*reference["exposure_seconds"] if non_detection else None,
                position_verified=non_detection is not None, absence_verified=False, limit_sigma=5, reference_paths=reference["paths"],
                caveat="Local aperture limit in a crowded reference; reference-source absence and completeness require review"),
            artifact_checks=dict(edge_of_frame="passed", saturation_proximity="masked", dark_hot_pixels="masked" if config["darks"] else "unchecked: no darks",
                cosmic_rays="three-exposure persistence and PSF consistency", psf_match_ratio=fitted_fwhm/common_fwhm if fitted_fwhm else None,
                detector_displacement_pixels=detector_span, fixed_sky_scatter_arcsec=coordinate_scatter, moving_object="not_checked",
                ghosts="not_checked", flags=flags), products=products, readiness=dict(status="review_required", blockers=blockers)))
    visit = dict(id=visit_id, **_time(mid), filter=group[0]["filter"], frames=[m["path"] for m in group],
                 exposure_seconds=sum(m["exposure"] for m in group), products=products,
                 reference_paths=reference["paths"], candidates=[c["id"] for c in candidates],
                 fwhm_pixels=common_fwhm, correlated_noise_factor=correction,
                 diagnostics=[dict(path=d["frame"]["path"], transparency_scale=d["scale"], transparency_error=d["scale_error"], flags=d["flags"]) for d in details])
    _atomic_json(output/"visit.json", dict(visit=visit, candidates=candidates))
    return visit, candidates


def _rms_products(visits, output):
    products = []
    by_reference = {}
    for visit in visits:
        key = (visit["filter"], tuple(visit.get("reference_paths", [])))
        by_reference.setdefault(key, []).append(visit)
    for key, group in by_reference.items():
        if len(group) < 2:
            continue
        count = mean = m2 = variance_sum = None
        target_fwhm = max(v.get("fwhm_pixels", 0) for v in group)
        for visit in group:
            data, header = read_fits(Path(visit["products"]["difference"]))
            # Reference noise is shared/static and cancels from temporal scatter.
            variance, _ = read_fits(Path(visit["products"]["science_variance"]))
            sigma = math.sqrt(max(0, target_fwhm**2-visit.get("fwhm_pixels", target_fwhm)**2))/2.355
            data, variance, _ = _smooth(data, variance, ~np.isfinite(data), sigma)
            if count is None:
                count = np.zeros_like(data)
                mean = np.zeros_like(data)
                m2 = np.zeros_like(data)
                variance_sum = np.zeros_like(data)
            if data.shape != count.shape:
                continue
            valid = np.isfinite(data) & np.isfinite(variance)
            count[valid] += 1
            delta = np.where(valid, data-mean, 0)
            mean[valid] += delta[valid]/count[valid]
            m2[valid] += delta[valid]*(data[valid]-mean[valid])
            variance_sum[valid] += variance[valid]*visit.get("correlated_noise_factor", 1)**2
        valid = count >= 2
        temporal = np.full_like(mean, np.nan)
        noise = np.full_like(mean, np.nan)
        temporal[valid] = m2[valid]/(count[valid]-1)
        noise[valid] = variance_sum[valid]/count[valid]
        key_hash = hashlib.sha256(repr(key).encode()).hexdigest()[:12]
        paths = {}
        for name, data in (("rms", np.sqrt(temporal)), ("expected_noise", np.sqrt(noise)),
                           ("excess_rms", np.sqrt(np.maximum(temporal-noise, 0))), ("coverage", count)):
            path = output/"rms"/f"{key_hash}_{name}.fits"
            header["BUNIT"] = "count" if name == "coverage" else "ADU/s"
            write_fits(path, data, header)
            paths[name] = str(path)
        products.append(dict(filter=key[0], visits=len(group), products=paths,
                             caution="Exploratory temporal scatter; PSF/kernel variation and crowded-background residuals can mimic variability"))
    return products


def run_survey(config, log=lambda _: None, progress=lambda *_: None):
    config = validate_survey_config(config)
    if not config["reference_paths"]:
        raise ValueError("Choose explicitly reviewed earlier reference exposures (or build a reference) before difference imaging")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"survey_manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    inputs = config["lights"] or [r.path for r in discover_fits(Path(config["input_dir"]), exclude_roots=[output], exclude_generated=True, include_archives=False) if r.frame_type == "light"]
    references = [_metadata(p) for p in config["reference_paths"]]
    reference_hashes = set(m["sha256"] for m in references)
    source_hashes = set(reference_hashes)
    for item in references:
        sidecar = Path(item["path"]).with_suffix(".json")
        if item["header"].get("NEONREF") and sidecar.exists():
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            source_hashes.update(i["sha256"] for i in provenance.get("inputs", []))
    messages, unique, seen, failed, pending = list(LIMITATIONS), [], set(), [], []
    for path in inputs:
        try:
            item = _metadata(path)
            if item["sha256"] in source_hashes:
                messages.append(f"Excluded reference/self-reference exposure: {Path(path).name}")
                continue
            # A repeated time/camera is not a new independent exposure, even if renamed.
            identity = (_group_key(item), round(item["jd"], 9), item["exposure"])
            if item["sha256"] in seen or identity in seen:
                messages.append(f"Excluded duplicate exposure: {Path(path).name}")
                continue
            seen.add(item["sha256"])
            seen.add(identity)
            unique.append(item)
        except Exception as exc:
            failed.append(str(path))
            messages.append(f"{Path(path).name}: {exc}")
    visits = {v["id"]: v for v in previous.get("visits", [])}
    candidates = {c["id"]: c for c in previous.get("candidates", [])}
    processed, reference_cache = [], {}
    groups = group_survey_frames(unique, config["group_gap_minutes"])
    for index, group in enumerate(groups):
        paths = [m["path"] for m in group]
        if len(group) < config["expected_frames"]:
            pending.extend(paths)
            continue
        try:
            matching = [r for r in references if r["filter"].casefold() == group[0]["filter"].casefold()]
            if not matching:
                raise ValueError(f"No reference supplied for filter {group[0]['filter']}")
            if max(float(r["header"].get("REFEND", r["jd"]+r["exposure"]/172800)) for r in matching) >= min(g["jd"]-g["exposure"]/172800 for g in group):
                raise ValueError("Reference must finish before the discovery visit begins")
            key = tuple(r["sha256"] for r in matching)
            if key not in reference_cache:
                reference_cache[key] = _reference(matching, config, output/"reference_work", log)
            ref = reference_cache[key]
            log(f"Survey: subtracting {len(group)} {group[0]['filter']} exposures against fixed earlier reference")
            visit, found = _process_visit(group, ref, config, output, log)
            for old_id, old in list(visits.items()):
                if set(old["frames"]) & set(paths):
                    visits.pop(old_id)
                    for c_id, old_candidate in list(candidates.items()):
                        if old_candidate.get("visit_id") == old_id:
                            candidates.pop(c_id)
            visits[visit["id"]] = visit
            for c_id in [c_id for c_id, c in candidates.items() if c.get("visit_id") == visit["id"]]:
                candidates.pop(c_id)
            candidates.update({c["id"]: c for c in found})
            processed.extend(paths)
            log(f"Survey visit {index+1}/{len(groups)} processed")
            progress((index+1)/max(1, len(groups)))
        except Exception as exc:
            failed.extend(paths)
            messages.append(f"Visit {Path(paths[0]).name} failed: {exc}")
            log(messages[-1])
    ordered = sorted(visits.values(), key=lambda v: v["jd"])
    result = dict(kind="survey", version=VERSION, status="partial" if failed else "complete", manifest=str(manifest),
                  output_dir=str(output), visits=ordered, candidates=list(candidates.values()), messages=messages,
                  processed_paths=processed, failed_paths=failed, pending_paths=pending,
                  references=[dict(paths=ref["paths"], last_jd=ref["last_jd"], filter=ref["filter"], exposure_seconds=ref["exposure_seconds"]) for ref in reference_cache.values()],
                  rms=_rms_products(ordered, output), configuration={k:v for k,v in config.items() if k != "lights"})
    _atomic_json(manifest, result)
    return result
