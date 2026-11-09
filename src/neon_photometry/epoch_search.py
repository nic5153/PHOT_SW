"""Transient search over epoch-survey visits: subtraction, vetting, candidates, tables.

Discovery logic, in order of the evidence it adds:

1. Each visit stack is searched at ``detection_sigma`` in the PSF score image.
2. A detection must appear in at least ``min_frames`` of the visit's own
   exposures at ``frame_sigma`` with consistent flux (cosmic rays and
   single-frame glints fail), must not move during the visit (minor planets),
   must look like the PSF and not like a subtraction dipole, and must avoid
   saturated stars, bad pixels and the detector edge.
3. Detections are associated on the sky across visits and nights. Two
   detections an hour apart on the same night confirm a stationary source the
   same night; any minor planet has moved tens of arcseconds by then.
4. Every candidate gets forced photometry on every visit of its field, so the
   last non-detection and any pre-discovery signal come from the same
   difference images.
5. Detections that recur at one detector position while the sky moves under it
   (the camera flips at the meridian) are detector artifacts.
"""
from __future__ import annotations

import math
import re
import sys
import tarfile
import threading
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import chi2 as chi2_distribution

from . import dia
from .epoch_survey import (PIPELINE_VERSION, Aligned, Reference, Survey, _clean, _iso, _limiting_mag, _mjd,
                           _photometric_scale, _read_json, _write_csv, _write_json, align_frame, build_reference,
                           calibrate_photometry, galaxy_radius, map_frame, object_name, prepare_frame, sexagesimal,
                           stack, write_compressed)
from .fitsio import barycentric_julian_dates, observation_site
from .survey_archive import is_archive_member, member_path, read_member_bytes

PRODUCTS = ("sci", "diff", "var", "mask")
HARD_REJECTIONS = {"edge", "low_psf_snr", "dipole", "shape", "saturated_star", "bad_pixel", "single_frame",
                   "inconsistent_flux", "moving", "detector_edge", "no_coverage", "star_residual", "single_visit",
                   "sharp"}


def _now_jd() -> float:
    return time.time() / 86400.0 + 2440587.5


# ------------------------------------------------------------ product access

def _visit_dir(survey: Survey, record: dict) -> Path:
    return survey.epoch_dir(record["field"], record["epoch"]) / "visits" / record["id"]


def write_products(survey: Survey, record: dict, reference: Reference, images: dict[str, np.ndarray]) -> dict:
    """Crop to the covered area and write tile-compressed products."""
    valid = np.isfinite(images["sci"])
    rows, columns = np.nonzero(valid.any(axis=1))[0], np.nonzero(valid.any(axis=0))[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        header = reference.wcs[y0:y1, x0:x1].to_header(relax=True)
    header["GRIDX0"], header["GRIDY0"] = int(x0), int(y0)
    header["GRIDNX"], header["GRIDNY"] = reference.shape[1], reference.shape[0]
    header["VISIT"], header["EPOCH"], header["FIELD"] = record["id"], record["epoch"], record["field"]
    header["REFID"] = reference.id
    header["DATE-AVG"] = _iso(record["jd_mid"]).rstrip("Z")
    header["MJD-AVG"] = _mjd(record["jd_mid"])
    header["EXPTIME"] = record["exposure_total"]
    header["BUNIT"] = "ADU/s (reference scale)"
    if record.get("zp") is not None:
        header["MAGZP"] = (record["zp"], "G = MAGZP - 2.5 log10(PSF flux)")
    quantize = float(survey.config["derived_quantize"])
    directory = _visit_dir(survey, record)
    paths = {}
    for name, image in images.items():
        path = directory / f"{name}.fits.fz"
        write_compressed(path, image[y0:y1, x0:x1], header, quantize)
        paths[name] = survey.relative(path)
    return paths


def read_product(survey: Survey, record: dict, name: str, full: bool = True) -> tuple[np.ndarray, fits.Header]:
    """A visit product on the full reference grid (NaN outside its cut-out)."""
    loose = _visit_dir(survey, record) / f"{name}.fits.fz"
    packed = survey.epoch_dir(record["field"], record["epoch"]) / "images.tar"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        if loose.exists():
            with fits.open(loose, memmap=False) as hdul:
                data, header = np.asarray(hdul[1].data), hdul[1].header.copy()
        else:
            address = member_path(packed, f"{record['id']}/{name}.fits.fz")
            import io
            with fits.open(io.BytesIO(read_member_bytes(address)), memmap=False) as hdul:
                data, header = np.asarray(hdul[1].data), hdul[1].header.copy()
    if not full:
        return data, header
    grid = np.full((header["GRIDNY"], header["GRIDNX"]), np.nan if data.dtype.kind == "f" else 0, dtype=data.dtype)
    y0, x0 = header["GRIDY0"], header["GRIDX0"]
    grid[y0:y0 + data.shape[0], x0:x0 + data.shape[1]] = data
    return grid, header


# ------------------------------------------------------------- visit processing

def _kernel_stars(reference: Reference, science: np.ndarray, saturated: np.ndarray, limit: int = 250) -> np.ndarray:
    xy = np.column_stack([reference.stars["x"], reference.stars["y"]])
    flux = reference.stars["flux"]
    keep = ~reference.stars["saturated"]
    tree = cKDTree(xy)
    crowded = np.array([len(tree.query_ball_point(p, 10.0)) > 1 for p in xy])
    keep &= ~crowded
    ix = np.clip(np.round(xy[:, 0]).astype(int), 0, science.shape[1] - 1)
    iy = np.clip(np.round(xy[:, 1]).astype(int), 0, science.shape[0] - 1)
    near_saturation = ndimage.binary_dilation(saturated, iterations=6)
    keep &= np.isfinite(science[iy, ix]) & ~near_saturation[iy, ix]
    index = np.nonzero(keep)[0]
    index = index[np.argsort(flux[index])[::-1]]
    # Skip the very brightest (closest to non-linearity), keep plenty of S/N.
    index = index[int(0.03 * index.size):][:limit]
    return xy[index]


def _centroid(image: np.ndarray, x: float, y: float, fwhm: float) -> tuple[float, float] | None:
    half = int(math.ceil(1.5 * fwhm)) + 1
    ix, iy = int(round(x)), int(round(y))
    if not (half <= ix < image.shape[1] - half and half <= iy < image.shape[0] - half):
        return None
    cut = np.nan_to_num(image[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    weight = np.clip(cut, 0, None) * (np.hypot(xx - (x - ix), yy - (y - iy)) <= 1.5 * fwhm)
    total = weight.sum()
    if total <= 0:
        return None
    return float(ix + (weight * xx).sum() / total), float(iy + (weight * yy).sum() / total)


def _reference_light(image: np.ndarray, x: float, y: float, fwhm: float) -> tuple[float, float] | None:
    """Compact (star-like) reference flux within 1.5 FWHM, and the distance to its peak.

    A median filter about three FWHM wide models the smooth light (a galaxy
    bulge, sky gradients) and is removed first, so only stars count.
    """
    size = 2 * int(math.ceil(1.5 * fwhm)) + 1
    half = int(math.ceil(1.5 * fwhm)) + size
    ix, iy = int(round(x)), int(round(y))
    if not (half <= ix < image.shape[1] - half and half <= iy < image.shape[0] - half):
        return None
    cut = image[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
    if not np.isfinite(cut).all():
        cut = np.where(np.isfinite(cut), cut, np.nanmedian(cut))
    compact = cut - ndimage.median_filter(cut, size=size, mode="nearest")
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    distance = np.hypot(xx - (x - ix), yy - (y - iy))
    inner = distance <= 1.5 * fwhm
    peak = np.unravel_index(np.argmax(np.where(inner, compact, -np.inf)), compact.shape)
    return float(np.sum(compact[inner])), float(distance[peak])


def _local_negative_lobe(difference: np.ndarray, variance: np.ndarray, x: float, y: float, fwhm: float,
                         radius: float) -> float:
    """Most negative lightly-smoothed significance near (x, y); keeps the narrow lobes of a residual."""
    half = int(math.ceil(radius)) + 4
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(0, iy - half), min(difference.shape[0], iy + half + 1)
    x0, x1 = max(0, ix - half), min(difference.shape[1], ix + half + 1)
    d = difference[y0:y1, x0:x1].astype(np.float64)
    v = variance[y0:y1, x0:x1].astype(np.float64)
    valid = np.isfinite(d) & np.isfinite(v) & (v > 0)
    sigma = max(0.6 * fwhm / 2.3548, 0.6)
    numerator = ndimage.gaussian_filter(np.where(valid, d, 0), sigma)
    denominator = ndimage.gaussian_filter(np.where(valid, v, 0), sigma / math.sqrt(2)) / (4 * math.pi * sigma ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        significance = numerator / np.sqrt(denominator)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (np.hypot(xx - x, yy - y) <= radius) & valid & np.isfinite(significance)
    return float(significance[inside].min()) if inside.any() else 0.0


def _negative_lobe(score: np.ndarray, x: float, y: float, radius: float) -> float:
    """Most negative score within radius of (x, y): subtraction residuals of a star have one."""
    half = int(math.ceil(radius))
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(0, iy - half), min(score.shape[0], iy + half + 1)
    x0, x1 = max(0, ix - half), min(score.shape[1], ix + half + 1)
    cut = score[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (np.hypot(xx - x, yy - y) <= radius) & np.isfinite(cut)
    return float(cut[inside].min()) if inside.any() else 0.0


def vet(survey: Survey, peaks: np.ndarray, difference: np.ndarray, variance: np.ndarray, correction: np.ndarray,
        frame_differences: list, frame_bad: list, frame_jd: list, maps: list, detector_shapes: list,
        reference: Reference, fwhm: float, zp: float | None, saturated: np.ndarray, prefix: str,
        visit: dict | None = None, score: np.ndarray | None = None) -> list[dict]:
    """Measure and classify every peak; rejected peaks are kept with their reasons."""
    config = survey.config
    ref_xy = np.column_stack([reference.stars["x"], reference.stars["y"]])
    ref_flux = np.where(np.isfinite(reference.stars.get("psf_flux", reference.stars["flux"])),
                        reference.stars.get("psf_flux", reference.stars["flux"]), reference.stars["flux"])
    tree = cKDTree(ref_xy)
    galaxy = config.get("galaxy")
    results = []
    for number, (x, y, peak) in enumerate(peaks, start=1):
        reasons, flags = [], []
        iy, ix = int(round(y)), int(round(x))
        factor = float(correction[iy, ix]) if np.isfinite(correction[iy, ix]) else 1.0
        measured = dia.psf_flux(difference, variance, x, y, fwhm, correction=factor)
        ra, dec = (float(v) for v in reference.wcs.pixel_to_world_values(x, y))
        detection = {"id": f"{prefix}_d{number:03d}", "x": x, "y": y, "ra": ra, "dec": dec, "score": float(peak),
                     "noise_factor": factor, "fwhm": fwhm}
        if visit:
            detection.update(visit=visit["id"], epoch=visit["epoch"], field=visit["field"], jd=visit["jd_mid"],
                             mjd=_mjd(visit["jd_mid"]), utc=_iso(visit["jd_mid"]))
        if measured is None:
            detection.update(status="reject", reasons=["edge"], flags=[])
            results.append(detection)
            continue
        snr = measured.snr
        detection.update(flux=measured.flux, flux_err=measured.error, snr=snr, psf_chi2=measured.chi2)
        if zp is not None and measured.flux > 0:
            detection.update(mag=zp - 2.5 * math.log10(measured.flux), mag_err=1.0857 / snr)
        detection["lim_mag_local"] = zp - 2.5 * math.log10(5 * measured.error) if zp is not None and measured.error > 0 else None
        if snr < 0.8 * config["detection_sigma"]:
            reasons.append("low_psf_snr")
        shape = dia.local_shape(difference, x, y, fwhm)
        detection.update(negative_fraction=shape["negative_fraction"], fwhm_ratio=shape["fwhm"] / fwhm)
        if shape["negative_fraction"] > 0.6:
            reasons.append("dipole")
        if not 0.45 < detection["fwhm_ratio"] < 2.2:
            reasons.append("shape")
        radius = int(math.ceil(2.5 * fwhm))
        if saturated[max(0, iy - radius):iy + radius + 1, max(0, ix - radius):ix + radius + 1].any():
            reasons.append("saturated_star")
        # Persistence in the individual exposures.
        fluxes, errors, positions, times, bad_frames = [], [], [], [], 0
        for (image, image_var), bad, jd in zip(frame_differences, frame_bad, frame_jd):
            r = int(math.ceil(1.5 * fwhm))
            if bad[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1].any():
                bad_frames += 1
            single = dia.psf_flux(image, image_var, x, y, fwhm, correction=factor)
            if single is None or not np.isfinite(single.error):
                continue
            fluxes.append(single.flux)
            errors.append(single.error)
            times.append(jd)
            positions.append(_centroid(image, x, y, fwhm) if single.snr >= config["frame_sigma"] else None)
        fluxes, errors = np.array(fluxes), np.array(errors)
        detected = int(np.sum(fluxes / errors >= config["frame_sigma"])) if fluxes.size else 0
        detection.update(frame_flux=fluxes.tolist(), frame_snr=(fluxes / errors).tolist() if fluxes.size else [],
                         frames_detected=detected, frames_measured=int(fluxes.size))
        if frame_differences:
            if not fluxes.size:
                reasons.append("no_coverage")
            elif detected < min(config["min_frames"], fluxes.size) or (fluxes.size >= 2 and detected < 2):
                reasons.append("single_frame")
            if fluxes.size >= 2:
                weights = 1 / errors ** 2
                mean = float(np.sum(fluxes * weights) / np.sum(weights))
                chi2 = float(np.sum(((fluxes - mean) / errors) ** 2))
                probability = float(chi2_distribution.sf(chi2, fluxes.size - 1))
                detection.update(frame_chi2=chi2, frame_consistency_p=probability)
                if probability < 1e-3:
                    reasons.append("inconsistent_flux")
            if bad_frames and bad_frames >= max(1, len(frame_differences) - 1):
                reasons.append("bad_pixel")
            fixed = [(p, t) for p, t in zip(positions, times) if p is not None]
            if len(fixed) >= 2 and np.ptp([t for _, t in fixed]) > 0:
                t = (np.array([t for _, t in fixed]) - fixed[0][1]) * 1440.0
                px = np.array([p[0] for p, _ in fixed])
                py = np.array([p[1] for p, _ in fixed])
                vx, vy = np.polyfit(t, px, 1)[0], np.polyfit(t, py, 1)[0]
                span = float(np.ptp(t))
                moved = math.hypot(vx, vy) * span
                scale = float(reference.meta.get("pixel_scale_arcsec") or 1.0)
                sigma = fwhm / (2.355 * max(np.median(np.abs(fluxes / errors)), 1.0))
                detection.update(motion_px=moved, rate_arcsec_per_min=math.hypot(vx, vy) * scale, motion_sigma_px=sigma)
                if moved > max(1.5, 4 * math.sqrt(2) * sigma):
                    reasons.append("moving")
        # Neighbourhood in the reference.
        distance, index = tree.query((x, y))
        if np.isfinite(distance) and distance < 2 * fwhm:
            ratio = float(ref_flux[index] / max(measured.flux, 1e-12))
            detection.update(ref_neighbor_px=float(distance), ref_neighbor_ratio=ratio)
            if distance < 0.75 * fwhm:
                flags.append("ref_source")
            if ratio > 30:
                flags.append("near_bright_star")
                # A change of a few per cent of a much brighter star, centred on it,
                # is what PSF-matching residuals look like.
                if distance < 1.5 * fwhm:
                    reasons.append("star_residual")
        # Reference light within 1.5 FWHM of this spot (the star catalogue skips
        # blends and doubles, so measure the image itself). Residuals of a
        # bright star sit up to ~1 FWHM off its centre and carry a few per cent
        # of its flux; a change that small on a bright star is not trusted.
        light = _reference_light(reference.data, x, y, fwhm)
        if light is not None and measured.flux > 0:
            ratio = light[0] / measured.flux
            offset = light[1] / fwhm
            lobe = _local_negative_lobe(difference, variance, x, y, fwhm, 2.5 * fwhm)
            detection.update(ref_local_ratio=float(ratio), ref_peak_offset_fwhm=float(offset), negative_lobe=lobe)
            # Within 1 FWHM of a much brighter star's centre is where PSF and
            # registration residuals live; further out only a negative lobe
            # (the other half of a residual) condemns it, so a nova beside a
            # star survives.
            # On the M31 data residuals beside stars >5x brighter reached lobes of
            # -3.4 while a clean synthetic nova at the same ratio and offset
            # reached -1.9; on pure noise a -3 threshold costs ~4% of such novae.
            if (ratio > 8 and offset < 1.0) or (ratio > 5 and lobe < -3.0) or (ratio > 2 and lobe < -4.0):
                reasons.append("star_residual")
        # A real source spreads over the PSF; a hot pixel or cosmic ray puts
        # most of its light in one pixel.
        cut = difference[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
        if measured.flux > 0 and np.isfinite(cut).any():
            sigma = fwhm / 2.3548
            sharpness = float(np.nanmax(cut) / measured.flux * 2 * math.pi * sigma ** 2)
            detection["sharpness"] = sharpness
            if sharpness > 3.0:
                reasons.append("sharp")
        if visit and visit.get("pointing_field") and visit.get("field") != visit.get("pointing_field"):
            flags.append("cross_orientation")
        # Misregistration or PSF-shape residuals of a brighter star leave a
        # positive and a significant negative lobe; a genuine brightening near
        # a star (a variable, or a nova beside it) leaves no negative lobe.
        if score is not None:
            for neighbour in tree.query_ball_point((x, y), 3.0 * fwhm):
                ratio = float(ref_flux[neighbour] / max(measured.flux, 1e-12))
                if ratio > 8:
                    lobe = _negative_lobe(score, *ref_xy[neighbour], 2.5 * fwhm)
                    detection["neighbor_negative_lobe"] = min(lobe, detection.get("neighbor_negative_lobe", 0.0))
                    if lobe < -4.0 and "star_residual" not in reasons:
                        reasons.append("star_residual")
        if maps:
            dx, dy = maps[0](x, y)
            height, width = detector_shapes[0]
            detection.update(det_x=float(dx), det_y=float(dy))
            if min(dx, dy, width - 1 - dx, height - 1 - dy) < 20:
                reasons.append("detector_edge")
        if galaxy:
            detection["galaxy_r"] = galaxy_radius(galaxy, ra, dec)
        detection.update(status="reject" if set(reasons) & HARD_REJECTIONS else "pass", reasons=reasons, flags=flags)
        results.append(detection)
    return results


def _visit_record(survey: Survey, visit: dict, field_id: str | None) -> dict:
    return {"id": visit["id"], "key": visit["key"], "epoch": visit["epoch"], "night": visit["night"], "field": field_id,
            "pipeline": PIPELINE_VERSION, "jd_mid": visit["jd_mid"], "jd_start": visit["jd_start"], "jd_end": visit["jd_end"],
            "mjd": _mjd(visit["jd_mid"]), "utc": _iso(visit["jd_mid"]), "filter": visit["filter"], "gain": visit["gain"],
            "offset": visit["offset"], "exposure": visit["exposure"],
            "exposure_total": float(sum(f.exposure or 0 for f in visit["frames"])),
            "frames": [{"name": f.name, "sha256": f.sha256, "source": f.source if not is_archive_member(f.source) else f.source,
                        "jd": f.jd, "exposure": f.exposure} for f in visit["frames"]],
            "processed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def process_visit(survey: Survey, visit: dict, *, injections: int = 0) -> dict:
    started = time.time()
    config = survey.config
    pointing_field = survey.visit_field(visit)
    record = _visit_record(survey, visit, pointing_field)
    record["pointing_field"] = pointing_field
    field_id = pointing_field if pointing_field and survey.reference(pointing_field) is not None else None
    if field_id is None:
        # No reference for this orientation yet (or no plate solution): use an
        # overlapping field's reference; products then live on its grid.
        field_id = survey.fallback_reference(visit, exclude=pointing_field)
        if field_id is None and pointing_field is None:
            field_id = next((f["id"] for f in survey.fields["fields"] if survey.reference(f["id"]) is not None), None)
    reference = survey.reference(field_id) if field_id else None
    if reference is None:
        record.update(status="no_reference", message="No reference covers this visit yet; one is built once enough nights exist.")
        return _store(survey, record)
    record["field"] = field_id
    if field_id != pointing_field:
        record["reference_note"] = f"subtracted against {field_id} (no reference for {pointing_field} yet)"
    record["reference"] = reference.id
    frames, notes = [], []
    for item in visit["frames"]:
        try:
            frames.append(prepare_frame(survey, item))
        except Exception as exc:
            notes.append(f"{item.name}: {exc}")
    catalog = np.column_stack([reference.stars["x"], reference.stars["y"]])[~reference.stars["saturated"]][:2000]
    bright = catalog[:400]
    aligned: list[Aligned] = []
    frame_rows = []
    for frame in frames:
        row = {"name": frame.record.name, "sha256": frame.record.sha256, "jd": frame.record.jd, "fwhm": frame.fwhm,
               "sky": frame.sky, "noise": frame.noise, "gain_e": frame.gain_e, "stars": len(frame.stars),
               "airmass": frame.header.get("AIRMASS"), "flags": list(frame.flags)}
        mapping = map_frame(survey, frame, reference.wcs, reference.shape, catalog)
        if mapping is None:
            row["flags"].append("unregistered")
            frame_rows.append(row)
            continue
        item = align_frame(frame, mapping, reference.shape)
        scale, error, count = _photometric_scale(item.data, reference.data, bright, 2.0 * max(frame.fwhm, reference.fwhm))
        row.update(map_rms=mapping.rms, map_matches=mapping.matches, scale=scale, scale_error=error, scale_stars=count)
        solution = survey.solutions.get(frame.record.sha256) or {}
        row.update(rotation_deg=solution.get("rotation_deg"), solved_ra=solution.get("ra"), solved_dec=solution.get("dec"))
        if not np.isfinite(scale) or scale <= 0.05:
            row["flags"].append("no_photometric_scale")
            frame_rows.append(row)
            continue
        item.data /= scale
        item.variance /= scale ** 2
        item.scale, item.scale_error = scale, error
        aligned.append(item)
        frame_rows.append(row)
    record["frame_metrics"] = frame_rows
    if len(aligned) < config["min_frames"]:
        record.update(status="insufficient_frames", message="; ".join(notes) or f"{len(aligned)} usable frame(s)")
        return _store(survey, record)
    science, science_var, count = stack(aligned)
    required = len(aligned) if len(aligned) < 3 else len(aligned) - 1
    covered = count >= max(config["min_frames"], required)
    science[~covered] = np.nan
    science_var[~covered] = np.nan
    saturated = np.any([a.saturated for a in aligned], axis=0) | ((reference.mask & 2) > 0)
    fwhm_science = dia.measure_fwhm(np.nan_to_num(science), reference.star_list(limit=800))
    if not np.isfinite(fwhm_science):
        fwhm_science = float(np.median([a.frame.fwhm for a in aligned]))
    stars_xy = _kernel_stars(reference, science, saturated)
    subtraction = dia.subtract(science, science_var, reference.data, reference.variance, stars_xy, fwhm_science,
                               reference.fwhm, log=survey.detail)
    if subtraction is None:
        record.update(status="subtraction_failed", message="Too few clean stars to fit the PSF-matching kernel")
        return _store(survey, record)
    difference, variance = subtraction.difference, subtraction.variance
    fwhm = subtraction.psf_fwhm
    frame_differences = [subtraction.frame_difference(a.data, a.variance, reference.data, reference.variance) for a in aligned]
    score, correction = dia.score_image(difference, variance, fwhm)
    no_data = ~np.isfinite(score) | ((reference.mask & 1) > 0)
    exclude = no_data | ndimage.binary_dilation(saturated, iterations=int(math.ceil(1.5 * fwhm)))
    # Photometric zero point: the difference has the PSF of whichever image was not convolved.
    zp_image, zp_var = (science, science_var) if subtraction.direction == "reference" else (reference.data, reference.variance)
    zp = None
    zp_result = {}
    if reference.gaia is not None:
        g = reference.gaia
        usable = (g["isolated"] > 0) & (g["inside"] > 0) & (g["g"] > 11.5) & (g["g"] < 17.5)
        xy = np.column_stack([g["x"][usable], g["y"][usable]])
        ix = np.clip(np.round(xy[:, 0]).astype(int), 0, science.shape[1] - 1)
        iy = np.clip(np.round(xy[:, 1]).astype(int), 0, science.shape[0] - 1)
        ok = ~saturated[iy, ix] & np.isfinite(zp_image[iy, ix])
        zp_result = calibrate_photometry(zp_image, zp_var, fwhm, xy[ok], g["g"][usable][ok], g["bp_rp"][usable][ok])
        zp = zp_result.get("zp")
    if zp is None and reference.meta.get("photometry", {}).get("zp") is not None:
        zp = reference.meta["photometry"]["zp"]
        zp_result = {"zp": zp, "zp_err": reference.meta["photometry"].get("zp_err"), "source": "reference"}
    peaks = dia.find_peaks(score, config["detection_sigma"], fwhm=fwhm, exclude=exclude, limit=400)
    record.update(field=field_id)
    detections = vet(survey, peaks, difference, variance, correction, frame_differences, [a.bad for a in aligned],
                     [a.frame.record.jd for a in aligned], [a.mapping for a in aligned],
                     [a.frame.data.shape for a in aligned], reference, fwhm, zp, saturated, visit["id"], record, score=score)
    depth = _limiting_mag(difference, variance, fwhm, zp, ~exclude, correction=correction)
    mask = (no_data.astype(np.uint8) | (saturated.astype(np.uint8) << 1))
    record.update(status="done", fwhm=fwhm_science, fwhm_arcsec=fwhm_science * float(reference.meta.get("pixel_scale_arcsec") or 1.0),
                  difference_fwhm=fwhm, kernel={"direction": subtraction.direction, "tiles": list(subtraction.tiles),
                  "stamps": subtraction.stamps, "chi2": subtraction.chi2, "scale": subtraction.scale, "half_width": subtraction.half},
                  zp=zp, zp_err=zp_result.get("zp_err"), zp_stars=zp_result.get("stars"), depth=depth,
                  lim_mag_5sigma=(depth or {}).get("median"), flux_limit_5sigma=(depth or {}).get("flux_5sigma"),
                  coverage_fraction=float(np.mean(~no_data)), noise_factor_median=float(np.nanmedian(correction)),
                  frames_used=len(aligned), peaks=int(len(peaks)),
                  detections=detections, n_pass=sum(d["status"] == "pass" for d in detections), notes=notes)
    record["products"] = write_products(survey, record, reference, {"sci": science, "diff": difference, "var": variance, "mask": mask})
    if injections:
        record["injections"] = inject_and_recover(survey, record, injections, difference, variance, frame_differences, aligned,
                                                  reference, fwhm, zp, saturated, exclude, depth)
    record["seconds"] = round(time.time() - started, 1)
    survey.log(f"{visit['id']} {field_id}: {len(aligned)} frame(s), FWHM {fwhm_science:.2f} px, "
               f"5-sigma limit {record['lim_mag_5sigma'] if record['lim_mag_5sigma'] is None else round(record['lim_mag_5sigma'], 2)}, "
               f"{len(peaks)} peak(s), {record['n_pass']} candidate detection(s) [{record['seconds']} s]")
    return _store(survey, record)


def _store(survey: Survey, record: dict) -> dict:
    with survey._lock:
        survey.visits_state[record["id"]] = _clean(record)
        survey.save_state()
    return record


def inject_and_recover(survey, record, count, difference, variance, frame_differences, aligned, reference, fwhm, zp,
                       saturated, exclude, depth) -> list[dict]:
    """Add Gaussian sources of known flux to the difference images and rerun the search."""
    rng = np.random.default_rng(int(record["key"][:8], 16))
    limit = (depth or {}).get("flux_5sigma")
    if not limit:
        return []
    valid = np.nonzero(~exclude[::4, ::4])
    pick = rng.choice(valid[0].size, size=min(count, valid[0].size), replace=False)
    positions = np.column_stack([valid[1][pick] * 4 + rng.uniform(0, 4, pick.size), valid[0][pick] * 4 + rng.uniform(0, 4, pick.size)])
    fluxes = limit * 10 ** (-0.4 * rng.uniform(-2.0, 1.0, pick.size))   # 2 mag brighter to 1 mag fainter than the limit
    injected = difference.copy()
    frames = [(d.copy(), v) for d, v in frame_differences]
    for (x, y), flux in zip(positions, fluxes):
        rows, columns, values = dia.gaussian_stamp(difference.shape, x, y, flux, fwhm)
        injected[rows, columns] += values
        for image, _ in frames:
            image[rows, columns] += values
    score, correction = dia.score_image(injected, variance, fwhm)
    peaks = dia.find_peaks(score, survey.config["detection_sigma"], fwhm=fwhm, exclude=exclude, limit=4000)
    found = vet(survey, peaks, injected, variance, correction, frames, [a.bad for a in aligned], [a.frame.record.jd for a in aligned],
                [a.mapping for a in aligned], [a.frame.data.shape for a in aligned], reference, fwhm, zp, saturated, "inj",
                score=score)
    passed = [d for d in found if d["status"] == "pass"]
    tree = cKDTree(np.array([(d["x"], d["y"]) for d in passed])) if passed else None
    results = []
    for (x, y), flux in zip(positions, fluxes):
        hit = None
        if tree is not None:
            distance, index = tree.query((x, y))
            if distance < 1.5:
                hit = passed[index]
        ix, iy = int(round(x)), int(round(y))
        results.append({"x": float(x), "y": float(y), "flux": float(flux), "mag": zp - 2.5 * math.log10(flux) if zp else None,
                        "ref_level": float(reference.data[iy, ix]), "recovered": hit is not None,
                        "snr": hit["snr"] if hit else None})
    rate = np.mean([r["recovered"] for r in results]) if results else float("nan")
    survey.detail(f"{record['id']}: injection test recovered {rate:.0%} of {len(results)} fake source(s)")
    return results


# --------------------------------------------------------------- epoch stacks

def epoch_products(survey: Survey, field_id: str, epoch_id: str) -> dict | None:
    """Night stack of all visit differences (deeper by sqrt(visits)) and its temporal RMS."""
    records = sorted((r for r in survey.visits_state.values() if r.get("field") == field_id and r.get("epoch") == epoch_id
                      and r.get("status") == "done"), key=lambda r: r["jd_mid"])
    reference = survey.reference(field_id)
    if not records or reference is None:
        return None
    shape = reference.shape
    sum_wd = np.zeros(shape, np.float64)
    sum_w = np.zeros(shape, np.float64)
    sum_d = np.zeros(shape, np.float64)
    sum_d2 = np.zeros(shape, np.float64)
    sum_chi = np.zeros(shape, np.float64)
    count = np.zeros(shape, np.int16)
    for record in records:
        difference, _ = read_product(survey, record, "diff")
        variance, _ = read_product(survey, record, "var")
        valid = np.isfinite(difference) & np.isfinite(variance) & (variance > 0)
        d = np.where(valid, difference, 0.0)
        w = np.where(valid, 1.0 / np.where(valid, variance, 1.0), 0.0)
        sum_wd += w * d
        sum_w += w
        sum_d += d
        sum_d2 += d * d
        sum_chi += d * d * w
        count += valid
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(sum_w > 0, sum_wd / sum_w, np.nan).astype(np.float32)
        var = np.where(sum_w > 0, 1.0 / sum_w, np.nan).astype(np.float32)
        rms = np.where(count >= 2, np.sqrt(np.maximum(sum_d2 / np.maximum(count, 1) - (sum_d / np.maximum(count, 1)) ** 2, 0)), np.nan).astype(np.float32)
        chi2 = np.where(count >= 1, sum_chi / np.maximum(count, 1), np.nan).astype(np.float32)
    fwhm = float(np.median([r["difference_fwhm"] for r in records]))
    score, correction = dia.score_image(mean, var, fwhm)
    saturated = (reference.mask & 2) > 0
    exclude = ~np.isfinite(score) | ndimage.binary_dilation(saturated, iterations=int(math.ceil(1.5 * fwhm)))
    zps = [r["zp"] for r in records if r.get("zp") is not None]
    zp = float(np.median(zps)) if zps else None
    peaks = dia.find_peaks(score, survey.config["epoch_detection_sigma"], fwhm=fwhm, exclude=exclude, limit=400)
    jd_mid = float(np.mean([r["jd_mid"] for r in records]))
    meta = {"id": f"{epoch_id}_{field_id}", "epoch": epoch_id, "field": field_id, "jd_mid": jd_mid}
    detections = vet(survey, peaks, mean, var, correction, [], [], [], [], [], reference, fwhm, zp, saturated,
                     f"{epoch_id}_{field_id}_E", score=score)
    # Per-visit forced fluxes: a real source shows in several visits, a glitch in one.
    if detections and len(records) >= 2:
        per_visit = defaultdict(list)
        for record in records:
            difference, _ = read_product(survey, record, "diff")
            variance, _ = read_product(survey, record, "var")
            for detection in detections:
                measured = dia.psf_flux(difference, variance, detection["x"], detection["y"], record["difference_fwhm"],
                                        correction=record.get("noise_factor_median") or 1.0)
                per_visit[detection["id"]].append(None if measured is None or not np.isfinite(measured.error)
                                                  else (measured.flux, measured.error))
        for detection in detections:
            pairs = [p for p in per_visit[detection["id"]] if p is not None and p[1] > 0]
            snrs = [f / e for f, e in pairs]
            positive = sum(s >= 2.0 for s in snrs)
            detection.update(visit_snr=snrs, visits_detected=positive)
            if detection["status"] != "pass" or not pairs:
                continue
            if positive < min(2, len(snrs)):
                detection["status"] = "reject"
                detection["reasons"].append("single_visit")
                continue
            # A transient is steady over a night; one visit carrying the stack is a glitch.
            fluxes, errors = np.array(pairs).T
            weights = 1 / errors ** 2
            steady = float(np.sum(fluxes * weights) / np.sum(weights))
            scatter = float(np.sum(((fluxes - steady) / errors) ** 2))
            probability = float(chi2_distribution.sf(scatter, len(pairs) - 1)) if len(pairs) > 1 else 1.0
            detection["visit_consistency_p"] = probability
            if probability < 1e-4:
                detection["status"] = "reject"
                detection["reasons"].append("single_visit")
    for detection in detections:
        detection.update(epoch=epoch_id, field=field_id, visit=f"{epoch_id}_all", jd=jd_mid, mjd=_mjd(jd_mid), utc=_iso(jd_mid),
                         level="epoch")
    directory = survey.epoch_dir(field_id, epoch_id)
    header = reference.wcs.to_header(relax=True)
    header["EPOCH"], header["FIELD"], header["NVISITS"] = epoch_id, field_id, len(records)
    header["MJD-AVG"] = _mjd(jd_mid)
    if zp is not None:
        header["MAGZP"] = zp
    quantize = float(survey.config["derived_quantize"])
    paths = {}
    for name, image in (("epoch_diff", mean), ("epoch_var", var), (f"rms_epoch_{epoch_id}", rms), (f"chi2_epoch_{epoch_id}", chi2)):
        path = directory / f"{name}.fits.fz"
        write_compressed(path, image, header, quantize)
        paths[name] = survey.relative(path)
    depth = _limiting_mag(mean, var, fwhm, zp, ~exclude, correction=correction)
    meta.update(visits=[r["id"] for r in records], products=paths, detections=detections, fwhm=fwhm, zp=zp, depth=depth,
                lim_mag_5sigma=(depth or {}).get("median"), n_pass=sum(d["status"] == "pass" for d in detections),
                processed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    state = _read_json(survey.root / "tables" / "epochs.json", {})
    state[meta["id"]] = _clean(meta)
    _write_json(survey.root / "tables" / "epochs.json", state)
    survey.log(f"{epoch_id} {field_id}: night stack of {len(records)} visit(s), 5-sigma limit "
               f"{meta['lim_mag_5sigma'] if meta['lim_mag_5sigma'] is None else round(meta['lim_mag_5sigma'], 2)}, "
               f"{meta['n_pass']} candidate detection(s)")
    return meta


def pack_epoch(survey: Survey, field_id: str, epoch_id: str) -> Path | None:
    """Move an epoch's loose visit products into images.tar (verified, then the loose copies go)."""
    visits = survey.epoch_dir(field_id, epoch_id) / "visits"
    if not visits.exists():
        return None
    files = sorted(p for p in visits.rglob("*.fits.fz"))
    if not files:
        return None
    archive = survey.epoch_dir(field_id, epoch_id) / "images.tar"
    mode = "a" if archive.exists() else "w"
    with tarfile.open(archive, mode, format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(visits).as_posix())
    from .survey_archive import _member_table
    table = _member_table(archive)
    for path in files:
        if table.get(path.relative_to(visits).as_posix(), (0, -1))[1] != path.stat().st_size:
            raise ValueError(f"images.tar verification failed for {path.name}; loose products kept")
    for path in files:
        path.unlink()
    for directory in sorted(visits.rglob("*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    survey.log(f"{epoch_id} {field_id}: packed {len(files)} product(s) into {archive.name}")
    return archive


# ------------------------------------------------------------ candidates

CANDIDATE_COLUMNS = [
    "object", "name", "field", "status", "type", "ra", "dec", "ra_hms", "dec_dms", "pos_err_arcsec", "galaxy_r",
    "first_detection_utc", "first_detection_mjd", "first_detection_visit", "discovery_mag", "discovery_mag_err",
    "discovery_snr", "last_nondetection_utc", "last_nondetection_mjd", "last_nondetection_limit",
    "latest_utc", "latest_mag", "peak_mag", "n_detections", "n_visits_covered", "n_epochs_detected",
    "same_night_confirmed", "multi_night", "max_snr", "negative_visits", "flags", "notes", "lc_file", "report",
]
DETECTION_COLUMNS = [
    "id", "level", "field", "epoch", "visit", "utc", "mjd", "ra", "dec", "x", "y", "det_x", "det_y", "score", "snr", "flux",
    "flux_err", "mag", "mag_err", "lim_mag_local", "fwhm", "fwhm_ratio", "negative_fraction", "frames_detected",
    "frames_measured", "frame_snr", "frame_consistency_p", "motion_px", "rate_arcsec_per_min", "ref_neighbor_px",
    "ref_neighbor_ratio", "galaxy_r", "visits_detected", "status", "reasons", "flags", "object",
]
LC_COLUMNS = ["visit", "epoch", "field", "utc", "jd", "mjd", "bjd_tdb", "exposure_s", "flux", "flux_err", "snr", "mag", "mag_err",
              "lim_mag_5sigma", "detected", "ref_flux", "total_flux", "total_flux_err", "total_mag", "total_mag_err", "zp",
              "fwhm_px", "cross_orientation", "flags"]


def _detector_artifacts(detections: list[dict], radius_px: float = 2.0) -> set[str]:
    """Detections at one detector position in visits whose sky positions differ."""
    usable = [d for d in detections if d.get("det_x") is not None and d.get("level") != "epoch"]
    if len(usable) < 3:
        return set()
    xy = np.array([(d["det_x"], d["det_y"]) for d in usable])
    tree = cKDTree(xy)
    flagged = set()
    for i, neighbours in enumerate(tree.query_ball_point(xy, radius_px)):
        others = [usable[j] for j in neighbours if usable[j]["visit"] != usable[i]["visit"]]
        moved = [o for o in others if _separation_arcsec(o, usable[i]) > 6.0]
        if len(moved) >= 1:
            flagged.add(usable[i]["id"])
            flagged.update(o["id"] for o in moved)
    return flagged


def _separation_arcsec(first: dict, second: dict) -> float:
    return math.hypot((first["ra"] - second["ra"]) * math.cos(math.radians(second["dec"])), first["dec"] - second["dec"]) * 3600


def _associate(detections: list[dict], objects: list[dict], radius_arcsec: float) -> None:
    """Attach detections to the nearest existing object on the sky (any field), else grow new objects."""
    for detection in sorted(detections, key=lambda d: (d["jd"], -d.get("snr", 0))):
        best, best_distance = None, radius_arcsec
        for item in objects:
            distance = _separation_arcsec(detection, item)
            if distance <= best_distance:
                best, best_distance = item, distance
        if best is None:
            best = {"object": None, "field": detection["field"], "ra": detection["ra"], "dec": detection["dec"],
                    "detections": [], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "lc": {}}
            objects.append(best)
        if detection["id"] not in best["detections"]:
            best["detections"].append(detection["id"])
        detection["_object"] = best


def _forced_photometry(survey: Survey, objects: list[dict], records: list[dict]) -> None:
    """Forced PSF photometry of every object on every processed visit that covers it (cached)."""
    references: dict = {}
    for record in records:
        field_id = record.get("field")
        if record.get("status") != "done" or not field_id:
            continue
        if field_id not in references:
            references[field_id] = survey.reference(field_id)
        reference = references[field_id]
        if reference is None:
            continue
        stamp = f"{record['key']}:{record.get('processed_utc')}:{reference.id}"
        todo = []
        for item in objects:
            positions = item.setdefault("xy", {})
            x, y = (float(v) for v in reference.wcs.world_to_pixel_values(item["ra"], item["dec"]))
            positions[field_id] = [round(x, 2), round(y, 2)]
            if not (5 <= x < reference.shape[1] - 5 and 5 <= y < reference.shape[0] - 5):
                continue
            # Quiescent (reference) flux at the position, for total magnitudes of variables.
            fluxes = item.setdefault("ref_flux", {})
            if field_id not in fluxes:
                quiescent = dia.psf_flux(reference.data, reference.variance, x, y, reference.fwhm)
                fluxes[field_id] = [quiescent.flux, quiescent.error] if quiescent is not None else None
            cached = item["lc"].get(record["id"]) or {}
            if cached.get("stamp") != stamp or (cached.get("x"), cached.get("y")) != (round(x, 2), round(y, 2)):
                todo.append((item, x, y))
        if not todo:
            continue
        try:
            difference, _ = read_product(survey, record, "diff")
            variance, _ = read_product(survey, record, "var")
        except (OSError, KeyError, FileNotFoundError) as exc:
            survey.detail(f"forced photometry: {record['id']} products unavailable ({exc})")
            continue
        for item, x, y in todo:
            measured = dia.psf_flux(difference, variance, x, y, record["difference_fwhm"],
                                    correction=record.get("noise_factor_median") or 1.0)
            zp = record.get("zp")
            row = {"stamp": stamp, "x": round(x, 2), "y": round(y, 2), "visit": record["id"], "field": field_id,
                   "epoch": record["epoch"], "jd": record["jd_mid"], "exposure_s": record["exposure_total"],
                   "zp": zp, "fwhm_px": record["difference_fwhm"]}
            # Subtracted against a reference taken at another camera angle:
            # useful photometry, but its residuals are not independent evidence.
            cross = bool(record.get("pointing_field") and record.get("pointing_field") != field_id)
            row["cross_orientation"] = cross
            if cross:
                row["flags"] = "cross_orientation"
            if measured is None or not np.isfinite(measured.error):
                row.update(flags="no_coverage")
            else:
                snr = measured.snr
                row.update(flux=measured.flux, flux_err=measured.error, snr=snr, detected=bool(snr >= survey.config["detection_sigma"]))
                if zp is not None:
                    row["lim_mag_5sigma"] = zp - 2.5 * math.log10(5 * measured.error)
                    if measured.flux > 0 and snr >= 3:
                        row.update(mag=zp - 2.5 * math.log10(measured.flux), mag_err=1.0857 / snr)
                    quiescent = (item.get("ref_flux") or {}).get(field_id)
                    reference_zp = (reference.meta.get("photometry") or {}).get("zp")
                    if quiescent and reference_zp is not None:
                        # Reference flux on this visit's flux scale, plus the change.
                        total = quiescent[0] * 10 ** (0.4 * (zp - reference_zp)) + measured.flux
                        total_error = math.hypot(quiescent[1] * 10 ** (0.4 * (zp - reference_zp)), measured.error)
                        row.update(ref_flux=quiescent[0], total_flux=total, total_flux_err=total_error)
                        if total > 0 and total / total_error >= 3:
                            row.update(total_mag=zp - 2.5 * math.log10(total), total_mag_err=1.0857 * total_error / total)
            item["lc"][record["id"]] = _clean(row)


def _summarise(survey: Survey, item: dict, detections: dict[str, dict]) -> dict:
    rows = sorted((r for r in item["lc"].values() if r.get("jd") is not None), key=lambda r: r["jd"])
    own = [detections[i] for i in item["detections"] if i in detections]
    covered = [r for r in rows if r.get("snr") is not None]
    detected = [r for r in covered if r.get("detected")]
    # Evidence for status comes from like-for-like subtractions only, and not
    # from visits where the detection at this spot was rejected as an artifact.
    rejected_visits = item.get("rejected_visits") or {}
    independent = [r for r in detected if not r.get("cross_orientation") and r["visit"] not in rejected_visits]
    first = detected[0] if detected else None
    if first is None and own:
        earliest = min(own, key=lambda d: d["jd"])
        first = {"jd": earliest["jd"], "visit": earliest.get("visit"), "mag": earliest.get("mag"),
                 "mag_err": earliest.get("mag_err"), "snr": earliest.get("snr")}
    before = [r for r in covered if first and r["jd"] < first["jd"]]
    nondetections = [r for r in before if r["snr"] < 3]
    last_nondetection = nondetections[-1] if nondetections else None
    epochs = sorted({r["epoch"] for r in detected})
    independent_epochs = sorted({r["epoch"] for r in independent})
    same_night = False
    for epoch in independent_epochs:
        times = [r["jd"] for r in independent if r["epoch"] == epoch]
        if len(times) >= 2 and (max(times) - min(times)) * 1440 >= 20:
            same_night = True
    alert_sigma = float(survey.config.get("alert_sigma", 6.0))
    strongest = max((r["snr"] for r in independent), default=None)
    negative = sum(r["snr"] <= -survey.config["detection_sigma"] for r in covered)
    reasons = defaultdict(int)
    flags = defaultdict(int)
    for detection in own:
        for reason in detection.get("reasons", []):
            reasons[reason] += 1
        for flag in detection.get("flags", []):
            flags[flag] += 1
    moving = reasons.get("moving", 0) > len(own) / 2
    artifact = flags.get("detector_repeat", 0) > 0
    pre_signal = any(r["snr"] >= 3 for r in before)
    variable = flags.get("ref_source", 0) > len(own) / 2 or negative >= 2 or (pre_signal and len(epochs) >= 2)
    if artifact:
        kind = "detector_artifact"
    elif moving:
        kind = "moving_object"
    elif variable:
        kind = "variable"
    else:
        kind = "transient"
        radius = galaxy_radius(survey.config.get("galaxy"), item["ra"], item["dec"])
        if radius is not None and radius < 1.5:
            kind = f"{survey.config['galaxy']['name']} nova candidate"
    if artifact or moving:
        status = "rejected"
    elif kind == "variable":
        status = "variable"      # listed and light-curved, but not raised as a transient alert
    elif same_night or len(independent_epochs) >= 2:
        status = "confirmed"     # two visits >= 20 min apart, or two nights, in like-for-like subtractions
    elif strongest is not None and strongest >= alert_sigma:
        status = "new"           # one strong visit: alert now, confirm with the next visit
    else:
        status = "unconfirmed"   # marginal, or only seen against another camera angle's reference
    snrs = [d.get("snr") or 0 for d in own]
    weights = np.array([max(s, 1) ** 2 for s in snrs])
    pos_err = None
    if own:
        scale = 1.0 / 3600
        spread = np.hypot([(d["ra"] - item["ra"]) * math.cos(math.radians(item["dec"])) / scale for d in own],
                          [(d["dec"] - item["dec"]) / scale for d in own])
        centroid = max(d["fwhm"] for d in own) / (2.355 * max(max(snrs), 1)) * 1.05
        pos_err = float(max(centroid, float(np.sqrt(np.sum(weights * spread ** 2) / np.sum(weights))) / math.sqrt(len(own))))
    mags = [r["mag"] for r in detected if r.get("mag") is not None]
    latest = detected[-1] if detected else None
    return {"status": status, "type": kind, "n_detections": len(detected), "n_visits_covered": len(covered),
            "n_independent_detections": len(independent),
            "n_epochs_detected": len(epochs), "same_night_confirmed": same_night, "multi_night": len(independent_epochs) >= 2,
            "max_snr": max([r["snr"] for r in covered], default=None), "negative_visits": negative,
            "first_detection_jd": first["jd"] if first else None, "first_detection_visit": first.get("visit") if first else None,
            "discovery_mag": first.get("mag") if first else None, "discovery_mag_err": first.get("mag_err") if first else None,
            "discovery_snr": first.get("snr") if first else None,
            "last_nondetection_jd": last_nondetection["jd"] if last_nondetection else None,
            "last_nondetection_limit": last_nondetection.get("lim_mag_5sigma") if last_nondetection else None,
            "latest_jd": latest["jd"] if latest else None, "latest_mag": latest.get("mag") if latest else None,
            "peak_mag": min(mags) if mags else None, "pos_err_arcsec": pos_err, "pre_discovery_signal": pre_signal,
            "reasons": dict(reasons), "flag_counts": dict(flags)}


def update_candidates(survey: Survey, *, reports: bool = True) -> list[dict]:
    """Associate detections, refresh forced light curves, write CSVs and raise alerts."""
    directory = survey.root / "candidates"
    store = _read_json(directory / "objects.json", {"objects": []})
    objects = store["objects"]
    records = sorted(survey.visits_state.values(), key=lambda r: r.get("jd_mid") or 0)
    detections = [d for r in records if r.get("status") == "done" for d in r.get("detections", [])]
    epochs_state = _read_json(survey.root / "tables" / "epochs.json", {})
    for meta in epochs_state.values():
        detections.extend(meta.get("detections", []))
    for detection in detections:
        detection["flags"] = [f for f in detection.get("flags", []) if f != "detector_repeat"]
    artifacts = _detector_artifacts([d for d in detections if d["status"] == "pass"])
    for detection in detections:
        if detection["id"] in artifacts:
            detection["flags"].append("detector_repeat")
    passing = [d for d in detections if d["status"] == "pass"]
    for item in objects:
        item["detections"] = [i for i in item["detections"] if any(d["id"] == i for d in passing)]
    objects[:] = [item for item in objects if item["detections"]]
    _associate(passing, objects, survey.config["match_radius_arcsec"])
    # Rejected detections at a candidate's position mark visits whose forced
    # photometry there is an artifact (hot pixel, star residual, moving object).
    artifact_reasons = {"sharp", "star_residual", "moving", "dipole", "bad_pixel", "single_frame", "inconsistent_flux",
                        "saturated_star", "single_visit"}
    for item in objects:
        item["rejected_visits"] = {}
    for detection in detections:
        if detection["status"] == "pass" or detection.get("level") == "epoch" or not set(detection.get("reasons", [])) & artifact_reasons:
            continue
        for item in objects:
            if _separation_arcsec(detection, item) <= survey.config["match_radius_arcsec"]:
                item["rejected_visits"][detection["visit"]] = sorted(set(detection["reasons"]) & artifact_reasons)
    by_id = {d["id"]: d for d in passing}
    for item in objects:
        own = [by_id[i] for i in item["detections"] if i in by_id]
        weights = np.array([max(d.get("snr") or 1, 1) ** 2 for d in own])
        item["ra"] = float(np.sum(weights * [d["ra"] for d in own]) / weights.sum())
        item["dec"] = float(np.sum(weights * [d["dec"] for d in own]) / weights.sum())
    _forced_photometry(survey, objects, records)
    alerts = []
    prefix = re.sub(r"[^A-Za-z0-9]+", "", survey.config["name"]) or "S"
    used = {item["object"] for item in objects if item.get("object")}
    for item in objects:
        summary = _summarise(survey, item, by_id)
        previous = item.get("summary", {}).get("status")
        item["summary"] = summary
        if not item.get("object"):
            day = time.strftime("%y%m%d", time.gmtime((summary["first_detection_jd"] - 2440587.5) * 86400)) if summary["first_detection_jd"] else "000000"
            number = 1
            while f"{prefix}-{day}-{number:02d}" in used:
                number += 1
            item["object"] = f"{prefix}-{day}-{number:02d}"
            used.add(item["object"])
        item["name"] = object_name(item["ra"], item["dec"])
        for detection_id in item["detections"]:
            if detection_id in by_id:
                by_id[detection_id]["object"] = item["object"]
        if summary["status"] in ("new", "confirmed") and summary["status"] != previous:
            alerts.append((item, previous))
    _write_outputs(survey, objects, detections, alerts)
    store["objects"] = objects
    store["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(directory / "objects.json", {"objects": [{k: v for k, v in o.items() if not k.startswith("_")} for o in objects],
                                             "updated_utc": store["updated_utc"]})
    if reports:
        from .survey_reports import write_reports
        write_reports(survey, objects, by_id)
    return objects


def _write_outputs(survey: Survey, objects: list[dict], detections: list[dict], alerts: list) -> None:
    directory = survey.root / "candidates"
    galaxy = survey.config.get("galaxy")
    rows = []
    for item in sorted(objects, key=lambda o: (o["summary"]["status"] != "confirmed", o["summary"]["status"] != "new",
                                                -(o["summary"].get("max_snr") or 0))):
        s = item["summary"]
        ra_hms, dec_dms = sexagesimal(item["ra"], item["dec"])
        lc_path = directory / "lc" / f"lc_{item['object']}.csv"
        site = None
        lc_rows = sorted(item["lc"].values(), key=lambda r: r.get("jd") or 0)
        jds = np.array([r["jd"] for r in lc_rows if r.get("jd") is not None])
        bjd = barycentric_julian_dates(jds, item["ra"], item["dec"], survey.site()) if jds.size else []
        for row, value in zip([r for r in lc_rows if r.get("jd") is not None], bjd):
            row["bjd_tdb"] = float(value)
            row["mjd"] = _mjd(row["jd"])
            row["utc"] = _iso(row["jd"])
        _write_csv(lc_path, lc_rows, LC_COLUMNS)
        flags = sorted(set(s["flag_counts"]) | set(s["reasons"]))
        rows.append({"object": item["object"], "name": item["name"], "field": item["field"], "status": s["status"], "type": s["type"],
                     "ra": item["ra"], "dec": item["dec"], "ra_hms": ra_hms, "dec_dms": dec_dms, "pos_err_arcsec": s["pos_err_arcsec"],
                     "galaxy_r": galaxy_radius(galaxy, item["ra"], item["dec"]),
                     "first_detection_utc": _iso(s["first_detection_jd"]), "first_detection_mjd": _mjd(s["first_detection_jd"]),
                     "first_detection_visit": s["first_detection_visit"], "discovery_mag": s["discovery_mag"],
                     "discovery_mag_err": s["discovery_mag_err"], "discovery_snr": s["discovery_snr"],
                     "last_nondetection_utc": _iso(s["last_nondetection_jd"]), "last_nondetection_mjd": _mjd(s["last_nondetection_jd"]),
                     "last_nondetection_limit": s["last_nondetection_limit"], "latest_utc": _iso(s["latest_jd"]),
                     "latest_mag": s["latest_mag"], "peak_mag": s["peak_mag"], "n_detections": s["n_detections"],
                     "n_visits_covered": s["n_visits_covered"], "n_epochs_detected": s["n_epochs_detected"],
                     "same_night_confirmed": s["same_night_confirmed"], "multi_night": s["multi_night"], "max_snr": s["max_snr"],
                     "negative_visits": s["negative_visits"], "flags": flags,
                     "notes": "pre-discovery signal in forced photometry" if s["pre_discovery_signal"] else "",
                     "lc_file": survey.relative(lc_path), "report": f"candidates/{item['object']}/report.txt"})
    _write_csv(directory / "candidates_all.csv", rows, CANDIDATE_COLUMNS)
    for detection in detections:
        if "_object" in detection:
            detection["object"] = detection.pop("_object").get("object")
        detection.setdefault("level", "visit")
    _write_csv(directory / "detections.csv", sorted(detections, key=lambda d: (d.get("jd") or 0, d["id"])), DETECTION_COLUMNS)
    if alerts:
        path = directory / "alerts.csv"
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        lines = [] if existing else ["utc,object,name,status,previous,type,ra_hms,dec_dms,mag,snr,first_detection_utc,n_detections"]
        for item, previous in alerts:
            s = item["summary"]
            ra_hms, dec_dms = sexagesimal(item["ra"], item["dec"])
            mag = s["latest_mag"] if s["latest_mag"] is not None else s["discovery_mag"]
            lines.append(",".join(str(v) for v in (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), item["object"], item["name"],
                                                     s["status"], previous or "", s["type"], ra_hms, dec_dms,
                                                     "" if mag is None else f"{mag:.2f}", "" if s["max_snr"] is None else f"{s['max_snr']:.1f}",
                                                     _iso(s["first_detection_jd"]) or "", s["n_detections"])))
            banner = "CONFIRMED" if s["status"] == "confirmed" else "NEW"
            message = (f"{banner} CANDIDATE {item['object']} {item['name']} ({s['type']}) at {ra_hms} {dec_dms}"
                       + (f", mag {mag:.2f}" if mag is not None else "") + f", {s['n_detections']} detection(s)")
            survey.log(f"*** {message} ***")
            _notify(survey, message)
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")


def _notify(survey: Survey, message: str) -> None:
    """Optional push alert: survey.json "alert_webhook" (ntfy topic URL, Discord or Slack webhook)."""
    url = str(survey.config.get("alert_webhook") or "").strip()
    if not url.startswith("https://"):
        return
    import json as _json
    from urllib.request import Request, urlopen
    if "ntfy" in url:
        payload, content_type = message.encode("utf-8"), "text/plain; charset=utf-8"
    else:
        payload, content_type = _json.dumps({"text": message, "content": message}).encode("utf-8"), "application/json"
    try:
        with urlopen(Request(url, data=payload, headers={"Content-Type": content_type, "User-Agent": "NEON-survey"}), timeout=10):
            pass
    except Exception as exc:  # an alert failure must never stop the search
        survey.log(f"alert webhook failed ({type(exc).__name__}); alert kept in alerts.csv")


# ------------------------------------------------------------------ tables

FRAME_COLUMNS = ["visit", "epoch", "night", "field", "frame", "sha256", "jd", "mjd", "bjd_tdb", "exposure_s", "filter", "gain",
                 "offset", "airmass", "fwhm_px", "sky_adu_s", "noise_adu_s", "gain_e_est", "stars", "phot_scale", "map_rms_px",
                 "map_matches", "rotation_deg", "solved_ra", "solved_dec", "flags", "visit_status"]
VISIT_COLUMNS = ["visit", "epoch", "night", "field", "status", "utc", "jd", "mjd", "bjd_tdb", "n_frames", "frames_used", "exposure_s",
                 "filter", "gain", "offset", "fwhm_px", "fwhm_arcsec", "difference_fwhm_px", "kernel_direction", "kernel_stamps",
                 "kernel_chi2", "kernel_scale", "zp", "zp_err", "zp_stars", "lim_mag_5sigma", "coverage_fraction",
                 "noise_factor", "peaks", "n_pass", "reference", "seconds", "message"]
EPOCH_COLUMNS = ["epoch", "night", "n_frames", "n_visits", "visits_done", "fields", "first_utc", "last_utc", "lim_mag_visit_median",
                 "lim_mag_night_stack", "night_stack_candidates", "archived", "archive"]


def write_tables(survey: Survey, plan: list[dict]) -> None:
    from .survey_archive import load_index
    tables = survey.root / "tables"
    site = survey.site()
    frames, visits = [], []
    records = survey.visits_state
    index = {entry["id"]: entry for entry in load_index(survey.root).get("epochs", [])}
    epochs_state = _read_json(tables / "epochs.json", {})
    epoch_rows = []
    for epoch in plan:
        done = [records.get(v["id"]) for v in epoch["visits"] if (records.get(v["id"]) or {}).get("status") == "done"]
        field_ids = sorted({r["field"] for r in done if r.get("field")})
        dates = []
        for visit in epoch["visits"]:
            record = records.get(visit["id"]) or {}
            metrics = {m["sha256"]: m for m in record.get("frame_metrics", [])}
            ra = record.get("ra") or (survey.field(record["field"])["ra"] if record.get("field") else None)
            dec = record.get("dec") or (survey.field(record["field"])["dec"] if record.get("field") else None)
            jds = np.array([f.jd for f in visit["frames"]])
            bjd = barycentric_julian_dates(jds, ra, dec, site) if ra is not None else [None] * len(jds)
            for frame, value in zip(visit["frames"], bjd):
                m = metrics.get(frame.sha256, {})
                row = {"visit": visit["id"], "epoch": epoch["id"], "night": epoch["night"], "field": record.get("field"),
                       "frame": frame.name, "sha256": frame.sha256, "jd": frame.jd, "mjd": _mjd(frame.jd), "bjd_tdb": value,
                       "exposure_s": frame.exposure, "filter": frame.filter, "gain": frame.gain, "offset": frame.offset,
                       "airmass": m.get("airmass"), "fwhm_px": m.get("fwhm"), "sky_adu_s": m.get("sky"), "noise_adu_s": m.get("noise"),
                       "gain_e_est": m.get("gain_e"), "stars": m.get("stars"), "phot_scale": m.get("scale"), "map_rms_px": m.get("map_rms"),
                       "map_matches": m.get("map_matches"), "rotation_deg": m.get("rotation_deg"), "solved_ra": m.get("solved_ra"),
                       "solved_dec": m.get("solved_dec"), "flags": m.get("flags", []), "visit_status": record.get("status", "pending")}
                frames.append(row)
                dates.append(row)
            vjd = visit["jd_mid"]
            vbjd = barycentric_julian_dates(np.array([vjd]), ra, dec, site)[0] if ra is not None else None
            kernel = record.get("kernel") or {}
            visits.append({"visit": visit["id"], "epoch": epoch["id"], "night": epoch["night"], "field": record.get("field"),
                           "status": record.get("status", "pending"), "utc": _iso(vjd), "jd": vjd, "mjd": _mjd(vjd), "bjd_tdb": vbjd,
                           "n_frames": len(visit["frames"]), "frames_used": record.get("frames_used"),
                           "exposure_s": sum(f.exposure or 0 for f in visit["frames"]), "filter": visit["filter"],
                           "gain": visit["gain"], "offset": visit["offset"], "fwhm_px": record.get("fwhm"),
                           "fwhm_arcsec": record.get("fwhm_arcsec"), "difference_fwhm_px": record.get("difference_fwhm"),
                           "kernel_direction": kernel.get("direction"), "kernel_stamps": kernel.get("stamps"),
                           "kernel_chi2": kernel.get("chi2"), "kernel_scale": kernel.get("scale"), "zp": record.get("zp"),
                           "zp_err": record.get("zp_err"), "zp_stars": record.get("zp_stars"), "lim_mag_5sigma": record.get("lim_mag_5sigma"),
                           "coverage_fraction": record.get("coverage_fraction"), "noise_factor": record.get("noise_factor_median"),
                           "peaks": record.get("peaks"), "n_pass": record.get("n_pass"), "reference": record.get("reference"),
                           "seconds": record.get("seconds"), "message": record.get("message")})
        for field_id in field_ids:
            field_dates = [d for d in dates if d["field"] == field_id]
            _write_csv(survey.epoch_dir(field_id, epoch["id"]) / "dates.csv", field_dates,
                       ["frame", "visit", "jd", "mjd", "bjd_tdb", "exposure_s", "airmass", "fwhm_px", "visit_status"])
        limits = [r["lim_mag_5sigma"] for r in done if r.get("lim_mag_5sigma") is not None]
        stacks = [epochs_state.get(f"{epoch['id']}_{f}") for f in field_ids]
        stacks = [s for s in stacks if s]
        archived = index.get(epoch["id"])
        epoch_rows.append({"epoch": epoch["id"], "night": epoch["night"], "n_frames": len(epoch["frames"]),
                           "n_visits": len(epoch["visits"]), "visits_done": len(done), "fields": field_ids,
                           "first_utc": _iso(min(f.jd for f in epoch["frames"])), "last_utc": _iso(max(f.jd for f in epoch["frames"])),
                           "lim_mag_visit_median": float(np.median(limits)) if limits else None,
                           "lim_mag_night_stack": min((s["lim_mag_5sigma"] for s in stacks if s.get("lim_mag_5sigma")), default=None),
                           "night_stack_candidates": sum(s.get("n_pass", 0) for s in stacks), "archived": bool(archived),
                           "archive": f"epochs/{archived['archive']}" if archived else ""})
    _write_csv(tables / "frames.csv", frames, FRAME_COLUMNS)
    _write_csv(tables / "visits.csv", visits, VISIT_COLUMNS)
    _write_csv(tables / "epochs.csv", epoch_rows, EPOCH_COLUMNS)
    injections = [dict(r, visit=record["id"], epoch=record["epoch"]) for record in records.values() for r in record.get("injections", [])]
    if injections:
        _write_csv(tables / "injections.csv", injections, ["visit", "epoch", "x", "y", "flux", "mag", "ref_level", "recovered", "snr"])
    _write_provenance(survey)


def _write_provenance(survey: Survey) -> None:
    import platform
    import scipy
    import astropy
    commit = None
    try:
        import subprocess
        repository = Path(__file__).resolve().parents[2]
        commit = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
        dirty = subprocess.run(["git", "-C", str(repository), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=20).stdout.strip()
        commit = f"{commit}{' (uncommitted changes)' if dirty else ''}" if commit else None
    except Exception:
        pass
    references = {}
    for item in survey.fields["fields"]:
        reference = survey.reference(item["id"])
        if reference is not None:
            references[item["id"]] = {k: reference.meta.get(k) for k in ("id", "created_utc", "nights", "fwhm", "astrometry",
                                                                           "photometry", "limiting_mag_5sigma", "anchor_visit")}
            references[item["id"]]["visits"] = [v["visit"] for v in reference.meta.get("visits", [])]
    _write_json(survey.root / "tables" / "provenance.json", {
        "pipeline": PIPELINE_VERSION, "software_commit": commit, "python": sys.version.split()[0],
        "numpy": np.__version__, "scipy": scipy.__version__, "astropy": astropy.__version__, "platform": platform.platform(),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": survey.config,
        "calibration": survey.calibration.manifest, "references": references,
        "methods": {
            "calibration": "Master darks (sigma-clipped mean); darks interpolated linearly in exposure between the two nearest masters; "
                           "flats normalised per frame after matching dark-flat subtraction; bad-pixel mask from the longest dark and the flats.",
            "registration": "ASTAP plate solution seeds a polynomial (order 2-3) grid-to-detector map refined on reference stars; cubic-spline resampling.",
            "stacking": "Visit exposures scaled to the reference flux scale by aperture photometry of bright stars; inverse-variance mean with 5-sigma per-pixel rejection.",
            "subtraction": "Alard & Lupton (1998) Gaussian-polynomial kernel fitted on isolated stars per tile and blended bilinearly; the narrower-PSF image is convolved.",
            "detection": "PSF matched-filter score image normalised by its empirical local noise (128 px tiles); peaks at or above detection_sigma.",
            "vetting": "Persistence in >= min_frames single exposures (frame_sigma) with chi-square flux consistency; no motion within the visit; PSF-like shape; no dipole; masks.",
            "photometry": "Gaussian PSF-fit flux with local background; zero point against Gaia DR3 G per visit (instrumental luminance calibrated to G, no colour term applied).",
            "astrometry": "Reference grid WCS refitted to Gaia DR3 (proper motion to the reference epoch) as TAN-SIP; rms residual recorded as the systematic.",
        }})


# ------------------------------------------------------------------ driver

def _stale_epochs(survey: Survey) -> set[tuple[str, str]]:
    """Field-epochs whose night stack does not include every processed visit (e.g. after a stopped run)."""
    state = _read_json(survey.root / "tables" / "epochs.json", {})
    done = defaultdict(set)
    for record in survey.visits_state.values():
        if record.get("status") == "done" and record.get("field"):
            done[(record["field"], record["epoch"])].add(record["id"])
    return {key for key, visits in done.items() if set((state.get(f"{key[1]}_{key[0]}") or {}).get("visits", [])) != visits}


def _needs_processing(survey: Survey, visit: dict, reprocess: bool) -> bool:
    record = survey.visits_state.get(visit["id"])
    if reprocess or record is None or record.get("key") != visit["key"] or record.get("pipeline") != PIPELINE_VERSION:
        return True
    if record.get("status") == "no_reference":
        field_id = survey.visit_field(visit)
        return (field_id is not None and survey.reference(field_id) is not None) or survey.fallback_reference(visit) is not None
    if record.get("status") == "done":
        own = record.get("pointing_field")
        if own and own != record.get("field") and survey.reference(own) is not None:
            return True          # its own orientation now has a reference
        reference = survey.reference(record["field"]) if record.get("field") else None
        return reference is not None and record.get("reference") != reference.id
    return False


def run_survey(root: Path, *, epochs: list[str] | None = None, rebuild_reference: bool = False, reprocess: bool = False,
               pack: bool = False, injections: int | None = None, log=print, verbose: bool = False,
               progress=lambda _: None) -> dict:
    """``progress(fraction)`` is called between visits; it may raise to stop at a visit boundary."""
    survey = Survey(root, log, verbose)
    survey.calibration.build()
    plan = survey.inventory()
    survey.log(f"Inventory: {sum(len(e['frames']) for e in plan)} frame(s) in {len(plan)} epoch(s), "
               f"{sum(len(e['visits']) for e in plan)} visit(s)")
    survey.define_fields(plan)
    for item in survey.fields["fields"]:
        if rebuild_reference or survey.reference(item["id"]) is None:
            build_reference(survey, item["id"], plan, force=rebuild_reference)
    count = injections if injections is not None else int(survey.config.get("injections_per_visit") or 0)
    touched = set()
    queue = [visit for epoch in plan if not epochs or epoch["id"] in epochs for visit in epoch["visits"]
             if _needs_processing(survey, visit, reprocess)]
    survey.log(f"{len(queue)} visit(s) to process")
    for number, visit in enumerate(queue):
        progress(number / max(1, len(queue)))
        try:
            record = process_visit(survey, visit, injections=count)
        except Exception as exc:  # one bad visit must not stop the night
            survey.log(f"{visit['id']}: FAILED ({type(exc).__name__}: {exc})")
            record = _store(survey, dict(_visit_record(survey, visit, survey.visit_field(visit)), status="failed",
                                         message=f"{type(exc).__name__}: {exc}"))
        if record.get("status") == "done":
            touched.add((record["field"], record["epoch"]))
    progress(1.0)
    for field_id, epoch_id in sorted(touched | _stale_epochs(survey)):
        epoch_products(survey, field_id, epoch_id)
    objects = update_candidates(survey)
    write_tables(survey, plan)
    if pack:
        tonight = survey.current_night()
        for epoch in plan:
            if epoch["night"] == tonight:
                continue
            for field_id in {r["field"] for r in survey.visits_state.values() if r.get("epoch") == epoch["id"] and r.get("field")}:
                pack_epoch(survey, field_id, epoch["id"])
    return status(survey, objects)


def status(survey: Survey, objects: list[dict] | None = None) -> dict:
    objects = objects if objects is not None else _read_json(survey.root / "candidates" / "objects.json", {"objects": []})["objects"]
    records = list(survey.visits_state.values())
    counts = defaultdict(int)
    for record in records:
        counts[record.get("status")] += 1
    summary = defaultdict(int)
    for item in objects:
        summary[(item.get("summary") or {}).get("status")] += 1
    return {"root": str(survey.root), "visits": dict(counts), "fields": [{k: v for k, v in f.items()} for f in survey.fields["fields"]],
            "candidates": dict(summary), "candidates_csv": str(survey.root / "candidates" / "candidates_all.csv"),
            "index_html": str(survey.root / "candidates" / "index.html")}


def _pull_cloud(survey: Survey, state: dict) -> None:
    """Receive frames uploaded from the telescope to Cloudflare R2 (optional, verified by SHA-256)."""
    r2 = survey.config.get("r2") or {}
    if not r2.get("enabled") or time.time() - state.get("last", 0) < max(60.0, float(r2.get("poll_seconds", 60))):
        return
    state["last"] = time.time()
    from .cloud_sync import pull_once
    from .epoch_survey import native_path
    try:
        stats = pull_once({"r2_endpoint": r2["endpoint"], "r2_bucket": r2["bucket"], "r2_prefix": r2.get("prefix", "m31/"),
                           "input_dir": str(native_path(r2["inbox"])), "output_dir": str(survey.root / "work" / "r2")},
                          log=survey.log)
        if stats.get("downloaded") or stats.get("errors"):
            survey.log(f"R2: {stats.get('downloaded', 0)} frame(s) received" + (f"; {len(stats['errors'])} error(s)" if stats.get("errors") else ""))
    except Exception as exc:
        survey.log(f"R2 receive failed ({type(exc).__name__}: {exc}); local folders are still watched")


def watch_survey(root: Path, *, poll_seconds: float = 30.0, quiet_minutes: float = 4.0, settle_seconds: float = 20.0,
                 stop: threading.Event | None = None, log=print, verbose: bool = False) -> None:
    """Process each visit as soon as it closes; alert on new and same-night-confirmed candidates."""
    stop = stop or threading.Event()
    survey = Survey(root, log, verbose)
    survey.calibration.build()
    r2 = survey.config.get("r2") or {}
    if r2.get("enabled") and r2.get("inbox") and r2["inbox"] not in survey.config["sources"]:
        survey.config["sources"] = list(survey.config["sources"]) + [r2["inbox"]]
    survey.log(f"Watching {', '.join(map(str, survey.config['sources']))} (poll {poll_seconds:g} s)"
               + ("; receiving from R2" if r2.get("enabled") else ""))
    cloud: dict = {}
    while not stop.is_set():
        try:
            _pull_cloud(survey, cloud)
            plan = survey.inventory(settle_seconds=settle_seconds)
            survey.define_fields(plan)
            touched = set()
            for epoch in plan:
                for visit in epoch["visits"]:
                    closed = (len(visit["frames"]) >= survey.config["frames_per_visit"]
                              or (_now_jd() - visit["jd_end"]) * 1440 > quiet_minutes)
                    if not closed or not _needs_processing(survey, visit, False):
                        continue
                    try:
                        record = process_visit(survey, visit, injections=int(survey.config.get("injections_per_visit") or 0))
                    except Exception as exc:
                        survey.log(f"{visit['id']}: FAILED ({type(exc).__name__}: {exc})")
                        record = _store(survey, dict(_visit_record(survey, visit, survey.visit_field(visit)), status="failed",
                                                     message=f"{type(exc).__name__}: {exc}"))
                    if record.get("status") == "done":
                        touched.add((record["field"], record["epoch"]))
                        update_candidates(survey)
                    elif record.get("status") == "no_reference":
                        survey.log(f"{visit['id']}: waiting for a reference (run survey-run once visits from "
                                   f"{survey.config['reference']['min_nights']}+ nights exist)")
            for field_id, epoch_id in sorted(touched):
                epoch_products(survey, field_id, epoch_id)
            if touched:
                update_candidates(survey)
                write_tables(survey, plan)
        except Exception as exc:  # keep watching through transient I/O errors
            survey.log(f"watch: {type(exc).__name__}: {exc}")
        stop.wait(poll_seconds)
