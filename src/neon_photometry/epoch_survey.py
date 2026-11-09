"""Nightly-epoch transient survey, organised like the TESS blind-search pipeline.

One observing night is one epoch (e001, e002, ...). Each visit (normally three
back-to-back exposures, repeated about hourly) is calibrated, registered onto
a fixed per-field sky grid, stacked, PSF-matched and subtracted from a deep
reference, and searched for new point sources. Detections must persist in at
least two of the visit's individual exposures, stay put (moving objects are
flagged) and look like the PSF. Detections are associated across visits and
nights into candidates with forced-photometry light curves, so a candidate
seen in two hourly visits is confirmed on the night of discovery.

Layout under the survey root::

    survey.json                         settings
    epochs/                             raw frames, lossless tarballs (survey_archive)
    calibration/                        master darks, flat, bad-pixel mask, calibration.json
    fields/fields.json                  field centres and grids
    fields/f01/ref/                     ref.fits, ref_var.fits, ref_mask.fits, ref_stars.csv, gaia.csv, ref.json
    fields/f01/e005/                    visits/<visit>/{sci,diff,var,mask}.fits.fz (packed into images.tar),
                                        dates.csv, epoch_{diff,var}.fits.fz, rms_epoch_e005.fits.fz
    candidates/                         candidates_all.csv, detections.csv, alerts.csv, objects.json,
                                        lc/lc_<object>.csv, <object>/ (stamps, light curve, report), index.html
    tables/                             frames.csv, visits.csv, epochs.csv, injections.csv, provenance.json
    logs/survey.log

Raw frames are lossless. Derived images (stacks, differences, variances) can
be regenerated, so they are stored with RICE quantisation q=4 (noise added
about 0.04 sigma, +0.1% total) unless ``derived_quantize`` is 0.

Nothing here contacts a reporting service. With ``photometric_catalog: gaia``
a Gaia DR3 cone around each field centre is fetched once from VizieR for the
zero point and astrometry, and cached in the field directory.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from astropy.time import Time
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import fit_wcs_from_points, proj_plane_pixel_scales
import astropy.units as u
from scipy import ndimage
from scipy.spatial import cKDTree

from . import dia
from .alignment import _match_rigid
from .calibration import build_bad_pixel_mask, combine_frames, create_master_flat, observing_night
from .fitsio import FITS_SUFFIXES, header_has_wcs, infer_frame_type, observation_site, read_fits
from .survey_archive import (SurveyFrame, archived_frames, epoch_archive, group_visits, is_archive_member, load_index,
                             member_path, plan_epochs, read_member_bytes, scan_sources, separation_arcmin)
from .wcs_solver import _read_astap_wcs_header, _windows_path_from_wsl, find_plate_solver, running_under_wsl

PIPELINE_VERSION = "epoch-survey 1.3"
SURVEY_FILE = "survey.json"
Log = Callable[[str], None]

DEFAULTS: dict = {
    "name": "survey",
    "objects": [],
    "sources": [],
    "exclude": ["Bulb_Shoot"],
    "calibration": {"darks": [], "flats": [], "dark_flats": []},
    "visit_gap_minutes": 20.0,
    "pointing_jump_arcmin": 8.0,
    "frames_per_visit": 3,
    "min_frames": 2,
    "detection_sigma": 5.0,
    "alert_sigma": 6.0,
    "frame_sigma": 2.5,
    "epoch_detection_sigma": 5.0,
    "match_radius_arcsec": 2.0,
    "field_radius_arcmin": 15.0,
    "grid_margin": 0.03,
    "reference": {"max_visits": 15, "max_per_night": 5, "min_nights": 2, "epochs": None, "fwhm_tolerance": 1.35},
    "derived_quantize": 4.0,
    "photometric_catalog": "gaia",
    "catalog_checks": False,
    "observer_code": "",
    "solver": "auto",
    "saturation_adu": 64000.0,
    "injections_per_visit": 0,
    "alert_webhook": "",
    "galaxy": None,
}
M31 = {"name": "M31", "ra": 10.684708, "dec": 41.26875, "pa_deg": 38.0, "a_arcmin": 95.0, "b_arcmin": 30.0}
KNOWN_GALAXIES = {"m31": M31, "andromeda": M31}


# --------------------------------------------------------------- small helpers

def native_path(value) -> Path:
    """A path written on Windows (D:\\...) or WSL (/mnt/d/...) for this OS."""
    text = str(value)
    if os.name == "nt":
        match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", text)
        if match:
            return Path(f"{match.group(1).upper()}:/{match.group(2)}")
    else:
        match = re.match(r"^([a-zA-Z]):[\\/](.*)$", text)
        if match:
            return Path(f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}")
    return Path(text)


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _replace(temporary: Path, path: Path) -> None:
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.25 * (attempt + 1))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    _replace(temporary, path)


def _write_json(path: Path, value) -> None:
    _write_text(path, json.dumps(_clean(value), indent=2, allow_nan=False))


def _read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {}
        for key in columns:
            value = _clean(row.get(key))
            if isinstance(value, (list, dict)):
                value = ";".join(map(str, value)) if isinstance(value, list) else json.dumps(value)
            elif isinstance(value, float):
                value = f"{value:.10g}"
            clean[key] = "" if value is None else value
        writer.writerow(clean)
    _write_text(path, buffer.getvalue())


def _mjd(jd):
    return None if jd is None else float(jd) - 2400000.5


def _iso(jd):
    return None if jd is None else Time(float(jd), format="jd", scale="utc").isot + "Z"


def sexagesimal(ra: float, dec: float) -> tuple[str, str]:
    coordinate = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
    return (coordinate.ra.to_string(unit=u.hourangle, sep=":", precision=3, pad=True),
            coordinate.dec.to_string(unit=u.deg, sep=":", precision=2, alwayssign=True, pad=True))


def object_name(ra: float, dec: float, prefix: str = "J") -> str:
    coordinate = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
    ra_text = coordinate.ra.to_string(unit=u.hourangle, sep="", precision=2, pad=True)
    dec_text = coordinate.dec.to_string(unit=u.deg, sep="", precision=1, alwayssign=True, pad=True)
    return f"{prefix}{ra_text}{dec_text}"


def galaxy_radius(galaxy: dict | None, ra: float, dec: float) -> float | None:
    """Elliptical radius in units of the isophotal semi-major axis."""
    if not galaxy:
        return None
    cos_dec = math.cos(math.radians(galaxy["dec"]))
    east = (ra - galaxy["ra"]) * cos_dec * 60
    north = (dec - galaxy["dec"]) * 60
    angle = math.radians(galaxy["pa_deg"])
    major = east * math.sin(angle) + north * math.cos(angle)
    minor = east * math.cos(angle) - north * math.sin(angle)
    return math.hypot(major / galaxy["a_arcmin"], minor / galaxy["b_arcmin"])


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in (override or {}).items():
        result[key] = _merge(base[key], value) if isinstance(base.get(key), dict) and isinstance(value, dict) else value
    return result


def load_config(root: Path) -> dict:
    root = native_path(root)
    config = _merge(DEFAULTS, _read_json(root / SURVEY_FILE, {}))
    if config.get("galaxy") is None:
        for name in config.get("objects", []):
            if re.sub(r"[^a-z0-9]", "", str(name).lower()) in KNOWN_GALAXIES:
                config["galaxy"] = KNOWN_GALAXIES[re.sub(r"[^a-z0-9]", "", str(name).lower())]
                break
    return config


def init_survey(root: Path, **settings) -> dict:
    """Create or update survey.json; unspecified settings keep their values."""
    root = native_path(root)
    current = _read_json(root / SURVEY_FILE, {})
    for key, value in settings.items():
        if value is not None:
            current[key] = value
    current.setdefault("created_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(root / SURVEY_FILE, current)
    return load_config(root)


def _files(entries: Iterable) -> list[Path]:
    paths = []
    for entry in entries:
        entry = native_path(entry)
        if entry.is_dir():
            paths.extend(p for p in sorted(entry.rglob("*")) if p.suffix.lower() in FITS_SUFFIXES)
        elif entry.suffix.lower() in FITS_SUFFIXES and entry.exists():
            paths.append(entry)
    return list(dict.fromkeys(paths))


def _header(path) -> fits.Header:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        return fits.getheader(path)


def _settings(header) -> tuple:
    return (str(header.get("GAIN")), str(header.get("OFFSET")), str(header.get("XBINNING", 1)),
            int(header.get("NAXIS2", 0)), int(header.get("NAXIS1", 0)))


def _exposure(header) -> float:
    return float(header.get("EXPTIME", header.get("EXPOSURE", 0)) or 0)


def write_compressed(path: Path, data: np.ndarray, header: fits.Header, quantize: float) -> None:
    """Tile-compressed FITS: lossless for integers, RICE q=quantize for floats (0 = lossless)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(data.dtype, np.integer):
        hdu = fits.CompImageHDU(data, header, compression_type="RICE_1")
    elif quantize and quantize > 0:
        hdu = fits.CompImageHDU(np.asarray(data, np.float32), header, compression_type="RICE_1",
                                quantize_level=float(quantize), quantize_method=2)
    else:
        hdu = fits.CompImageHDU(np.asarray(data, np.float32), header, compression_type="GZIP_2", quantize_level=0)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(temporary, overwrite=True)
    _replace(temporary, path)


# ---------------------------------------------------------------- calibration

class SurveyCalibration:
    """Master darks per (gain, offset, binning, exposure), flats per filter, bad pixels.

    A light whose exposure has no matching dark gets a dark interpolated
    linearly in time between the two nearest master darks of the same
    settings (bias + dark current x t), which is exact for a linear sensor.
    Without a dark at the light's gain, the shortest same-offset dark serves
    as a pedestal proxy and the frame is flagged.
    """

    def __init__(self, survey: "Survey"):
        self.survey = survey
        self.directory = survey.root / "calibration"
        self.manifest = _read_json(self.directory / "calibration.json", {})
        self._arrays: dict[str, np.ndarray] = {}
        self._darks: dict = {}

    def _inputs(self) -> dict:
        config = self.survey.config["calibration"]
        return {kind: [str(p) for p in _files(config.get(kind, []))] for kind in ("darks", "flats", "dark_flats")}

    @staticmethod
    def _fingerprint(inputs: dict) -> str:
        digest = hashlib.sha256()
        for kind in sorted(inputs):
            for name in inputs[kind]:
                try:
                    stat = Path(name).stat()
                    digest.update(f"{kind}|{Path(name).name}|{stat.st_size}|{int(stat.st_mtime)}\n".encode())
                except OSError:
                    digest.update(f"{kind}|{name}|missing\n".encode())
        return digest.hexdigest()[:16]

    def build(self, force: bool = False) -> dict:
        inputs = self._inputs()
        fingerprint = self._fingerprint(inputs)
        if not force and self.manifest.get("fingerprint") == fingerprint and all(
                (self.directory / item["file"]).exists() for item in self.manifest.get("darks", []) + self.manifest.get("flats", [])):
            return self.manifest
        log = self.survey.log
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = {"fingerprint": fingerprint, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pipeline": PIPELINE_VERSION, "darks": [], "flats": [], "bad_pixels": None}
        groups = defaultdict(list)
        for name in inputs["darks"]:
            header = _header(name)
            if infer_frame_type(Path(name), header) == "dark":
                groups[(*_settings(header), round(_exposure(header), 4))].append(Path(name))
        longest = None
        masters = {}
        for key, paths in sorted(groups.items(), key=str):
            stats: dict = {}
            masters[key] = (combine_frames(paths, f"{key[-1]:g} s dark", log, stats=stats), stats, paths)
        # Dark signal can only grow with exposure. A shorter "dark" that is
        # brighter than a longer one at the same settings saw light (cap off,
        # light leak) and would subtract false signal from every light.
        manifest["rejected_darks"] = []
        for key, (master, stats, paths) in list(masters.items()):
            level = float(np.median(master[::8, ::8]))
            for other, (other_master, _, _) in masters.items():
                if other[:-1] == key[:-1] and other[-1] > key[-1]:
                    other_level = float(np.median(other_master[::8, ::8]))
                    if level > other_level + 200:
                        log(f"WARNING: {key[-1]:g} s darks ({len(paths)} frames, e.g. {paths[0].parent}) have median "
                            f"{level:.0f} ADU, brighter than the {other[-1]:g} s darks ({other_level:.0f} ADU): they saw light. "
                            "Excluded from calibration.")
                        manifest["rejected_darks"].append({"exposure": key[-1], "median": level, "reference_median": other_level,
                                                           "folder": str(paths[0].parent), "count": len(paths)})
                        masters.pop(key)
                        break
        for (gain, offset, binning, height, width, exposure), (master, stats, paths) in sorted(masters.items(), key=str):
            name = f"dark_g{gain}_o{offset}_b{binning}_{exposure:g}s.fits"
            temps = [float(_header(p).get("CCD-TEMP", np.nan)) for p in paths]
            header = fits.Header({"IMAGETYP": "MASTER DARK", "EXPTIME": exposure, "GAIN": gain, "OFFSET": offset,
                                  "XBINNING": binning, "NCOMBINE": len(paths), "CCD-TEMP": float(np.nanmean(temps)),
                                  "DARKNOIS": stats.get("temporal_noise", 0.0)})
            fits.PrimaryHDU(master, header).writeto(self.directory / name, overwrite=True)
            manifest["darks"].append({"file": name, "gain": gain, "offset": offset, "binning": binning,
                                      "shape": [height, width], "exposure": exposure, "count": len(paths),
                                      "temperature": float(np.nanmean(temps)), "temporal_noise": stats.get("temporal_noise"),
                                      "pedestal": float(np.percentile(master[::8, ::8], 1)),
                                      "median": float(np.median(master[::8, ::8])), "inputs": [p.name for p in paths]})
            if longest is None or exposure > longest[0]:
                longest = (exposure, master, stats.get("temporal_noise"))
        by_filter = defaultdict(list)
        for name in inputs["flats"]:
            header = _header(name)
            if infer_frame_type(Path(name), header) == "flat":
                by_filter[(str(header.get("FILTER", "")), *_settings(header)[2:])].append(Path(name))
        dark_flats = defaultdict(list)
        for name in inputs["dark_flats"]:
            dark_flats[str(_header(name).get("FILTER", ""))].append(Path(name))
        flats = []
        for (filter_name, binning, height, width), paths in sorted(by_filter.items(), key=str):
            invalid: list = []
            flat = create_master_flat(paths, np.zeros((height, width), np.float32), log,
                                      dark_flat_paths=dark_flats.get(filter_name, []), invalid_pixels=invalid)
            name = f"flat_{re.sub(r'[^A-Za-z0-9]+', '_', filter_name) or 'none'}_b{binning}.fits"
            fits.PrimaryHDU(flat.astype(np.float32), fits.Header({"IMAGETYP": "MASTER FLAT", "FILTER": filter_name,
                                                                  "NCOMBINE": len(paths)})).writeto(self.directory / name, overwrite=True)
            nights = sorted({n for n in (observing_night(_header(p)) for p in paths) if n})
            manifest["flats"].append({"file": name, "filter": filter_name, "binning": binning, "shape": [height, width],
                                      "count": len(paths), "dark_flats": len(dark_flats.get(filter_name, [])),
                                      "nights": nights, "inputs": [p.name for p in paths]})
            flats.append((flat, invalid[0] if invalid else None))
        if longest is not None or flats:
            mask = build_bad_pixel_mask(longest[1] if longest else None, [f for f, _ in flats],
                                        flat_invalid=[i for _, i in flats if i is not None],
                                        dark_noise=longest[2] if longest else None)
            fits.PrimaryHDU(mask.astype(np.uint8)).writeto(self.directory / "badpix.fits", overwrite=True)
            manifest["bad_pixels"] = {"file": "badpix.fits", "count": int(np.count_nonzero(mask)),
                                      "from_dark_exposure": longest[0] if longest else None}
        _write_json(self.directory / "calibration.json", manifest)
        self.manifest, self._arrays, self._darks = manifest, {}, {}
        log(f"Calibration: {len(manifest['darks'])} master dark(s), {len(manifest['flats'])} master flat(s), "
            f"{(manifest['bad_pixels'] or {}).get('count', 0)} bad pixel(s)")
        return manifest

    def _array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = fits.getdata(self.directory / name).astype(np.float32)
        return self._arrays[name]

    def read_noise(self, header) -> float:
        gain, offset, binning, height, width = _settings(header)
        candidates = [d for d in self.manifest.get("darks", []) if (d["gain"], d["offset"], d["binning"]) == (gain, offset, binning)]
        candidates.sort(key=lambda d: d["exposure"])
        return float(candidates[0].get("temporal_noise") or 0.0) if candidates else 0.0

    def dark(self, header) -> tuple[np.ndarray | None, str]:
        gain, offset, binning, height, width = _settings(header)
        exposure = _exposure(header)
        key = (gain, offset, binning, height, width, round(exposure, 3))
        if key in self._darks:
            return self._darks[key]
        darks = sorted((d for d in self.manifest.get("darks", []) if (d["gain"], d["offset"], d["binning"]) == (gain, offset, binning)
                        and tuple(d["shape"]) == (height, width)), key=lambda d: d["exposure"])
        result: tuple[np.ndarray | None, str]
        exact = [d for d in darks if math.isclose(d["exposure"], exposure, rel_tol=0.01)]
        if exact:
            result = (self._array(exact[0]["file"]), f"matched {exact[0]['exposure']:g} s dark")
        elif len(darks) >= 2:
            below = [d for d in darks if d["exposure"] < exposure]
            above = [d for d in darks if d["exposure"] > exposure]
            first, second = ((below[-1], above[0]) if below and above else (darks[0], darks[1]) if not below else (darks[-2], darks[-1]))
            fraction = (exposure - first["exposure"]) / (second["exposure"] - first["exposure"])
            low, high = self._array(first["file"]), self._array(second["file"])
            result = ((low + np.float32(fraction) * (high - low)).astype(np.float32),
                      f"interpolated {first['exposure']:g}/{second['exposure']:g} s darks")
        elif darks:
            # One exposure only: scale the thermal part linearly about the
            # pedestal (the 1st percentile of the master, ~bias level).
            item = darks[0]
            pedestal = float(item.get("pedestal", 0.0))
            factor = exposure / item["exposure"]
            master = self._array(item["file"])
            result = ((pedestal + (master - pedestal) * np.float32(factor)).astype(np.float32),
                      f"scaled {item['exposure']:g} s dark (x{factor:.3f} about pedestal {pedestal:.0f} ADU)")
        else:
            # No dark at this gain: subtract only the pedestal of a same-offset
            # dark; hot pixels are left to the bad-pixel mask.
            proxy = sorted((d for d in self.manifest.get("darks", []) if d["offset"] == offset and d["binning"] == binning
                            and tuple(d["shape"]) == (height, width)), key=lambda d: d["exposure"])
            result = ((np.full((height, width), proxy[0].get("pedestal", 0.0), np.float32),
                       f"pedestal proxy {proxy[0].get('pedestal', 0.0):.0f} ADU from gain {proxy[0]['gain']} darks (no dark at gain {gain})")
                      if proxy else (None, "no dark"))
        self._darks[key] = result
        return result

    def flat(self, header) -> np.ndarray | None:
        filter_name = str(header.get("FILTER", ""))
        binning = str(header.get("XBINNING", 1))
        for item in self.manifest.get("flats", []):
            if item["filter"].casefold() == filter_name.casefold() and item["binning"] == binning:
                return self._array(item["file"])
        return None

    def bad_pixels(self, shape) -> np.ndarray:
        bad = self.manifest.get("bad_pixels")
        if bad and (self.directory / bad["file"]).exists():
            mask = fits.getdata(self.directory / bad["file"])
            if mask.shape == tuple(shape):
                return mask > 0
        return np.zeros(shape, bool)


# ------------------------------------------------------------ frame handling

@dataclass
class Frame:
    record: SurveyFrame
    header: fits.Header
    data: np.ndarray          # background-subtracted ADU/s, 0 at bad pixels
    variance: np.ndarray      # (ADU/s)^2
    bad: np.ndarray
    saturated: np.ndarray
    stars: dia.StarList
    fwhm: float
    sky: float                # ADU/s
    noise: float              # ADU/s per pixel
    gain_e: float
    flags: list


def prepare_frame(survey: "Survey", record: SurveyFrame) -> Frame:
    raw, header = read_fits(record.source)
    saturated = raw >= survey.config["saturation_adu"]
    calibration = survey.calibration
    flags = []
    dark, label = calibration.dark(header)
    data = raw - dark if dark is not None else raw.copy()
    if not label.startswith("matched"):
        flags.append(f"dark:{label}")
    flat = calibration.flat(header)
    if flat is not None and flat.shape == data.shape:
        data /= flat
    else:
        flags.append("no_flat")
    bad = calibration.bad_pixels(data.shape) | ~np.isfinite(data)
    sky, noise = dia.background(data, bad | saturated, tile=128)
    residual = data - sky
    level = float(np.median(sky))
    sigma = float(np.median(noise))
    read_noise = calibration.read_noise(header)
    excess = sigma ** 2 - read_noise ** 2
    gain_e = float(np.clip(level / excess, 0.02, 100)) if excess > 0 and level > 0 else 1.0
    exposure = max(_exposure(header), 1e-3)
    variance = (noise.astype(np.float32) ** 2 + np.clip(residual, 0, None) / gain_e) / exposure ** 2
    residual /= exposure
    residual[bad] = 0.0
    stars = dia.find_stars(residual, noise=noise / exposure, fwhm=3.0, threshold=10.0, max_stars=2500,
                           saturated=saturated, bad=bad)
    fwhm = dia.measure_fwhm(residual, stars)
    if not np.isfinite(fwhm):
        fwhm = float(np.median(stars.fwhm)) if len(stars) else 3.0
        flags.append("fwhm_from_moments")
    return Frame(record, header, residual.astype(np.float32), variance.astype(np.float32), bad, saturated, stars,
                 float(fwhm), level / exposure, sigma / exposure, gain_e, flags)


def _wcs_map(grid_wcs: WCS, frame_wcs: WCS, grid_shape) -> dia.PolyMap:
    """Polynomial grid -> frame pixel map sampled from two celestial WCS."""
    ys, xs = np.meshgrid(np.linspace(0, grid_shape[0] - 1, 24), np.linspace(0, grid_shape[1] - 1, 40), indexing="ij")
    ra, dec = grid_wcs.pixel_to_world_values(xs.ravel(), ys.ravel())
    fx, fy = frame_wcs.world_to_pixel_values(ra, dec)
    return dia.PolyMap.fit(np.column_stack([xs.ravel(), ys.ravel()]), np.column_stack([fx, fy]), order=3, clip=10)


def _rigid_map(reference_xy: np.ndarray, frame_xy: np.ndarray, grid_shape) -> dia.PolyMap | None:
    """Star-pattern match at any rotation when no WCS is available."""
    best, runner_up, _ = _match_rigid(reference_xy[:150], frame_xy[:150], tuple(grid_shape))
    score, count, error, rotation, shift = best
    if count < 8 or error > 2 or score < 1.5 * runner_up[0]:
        return None
    centre = (np.asarray(grid_shape[::-1], float) - 1) / 2
    lattice = np.array([[x, y] for x in np.linspace(0, grid_shape[1], 6) for y in np.linspace(0, grid_shape[0], 4)])
    frame = (lattice - centre - shift) @ rotation + centre   # inverse of ref = R (p - c) + c + t
    return dia.PolyMap.fit(lattice, frame, order=1)


# ------------------------------------------------------------------ the survey

class Survey:
    def __init__(self, root: Path, log: Log = print, verbose: bool = False):
        self.root = native_path(root)
        self.config = load_config(self.root)
        self._sink = log
        self.verbose = verbose
        self._lock = threading.RLock()
        self._calibration: SurveyCalibration | None = None
        self._references: dict[str, "Reference"] = {}
        self.visits_state: dict = _read_json(self.root / "tables" / "visits.json", {})
        self.solutions: dict = _read_json(self.root / "tables" / "solutions.json", {})
        self.fields: dict = _read_json(self.root / "fields" / "fields.json", {"fields": []})
        self._solver = None
        self._jd_by_sha: dict[str, float] = {}
        self._site = None
        self._any_frame: str | None = None

    def site(self) -> tuple[float, float, float] | None:
        """Observatory (lat, east lon, height) from survey.json or a frame header."""
        if self._site is None:
            configured = self.config.get("site")
            if configured:
                self._site = tuple(float(v) for v in configured)
            elif self._any_frame:
                from .fitsio import read_header
                try:
                    self._site = observation_site(read_header(self._any_frame)) or False
                except (OSError, ValueError):
                    self._site = False
        return self._site or None

    def current_night(self) -> str | None:
        site = self.site()
        header = fits.Header({"DATE-OBS": Time.now().utc.isot})
        if site:
            header["SITELONG"] = site[1]
        return observing_night(header)

    # ---- logging and paths
    def log(self, message: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            path = self.root / "logs" / "survey.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(f"{stamp} {message}\n")
        except OSError:
            pass
        self._sink(message)

    def detail(self, message: str) -> None:
        if self.verbose:
            self.log("  " + message)

    def relative(self, path: Path) -> str:
        try:
            return Path(os.path.relpath(path, self.root)).as_posix()
        except ValueError:
            return str(path)

    def absolute(self, relative: str) -> Path:
        return self.root / Path(relative)

    def field_dir(self, field_id: str) -> Path:
        return self.root / "fields" / field_id

    def epoch_dir(self, field_id: str, epoch_id: str) -> Path:
        return self.field_dir(field_id) / epoch_id

    @property
    def calibration(self) -> SurveyCalibration:
        if self._calibration is None:
            self._calibration = SurveyCalibration(self)
        return self._calibration

    def save_state(self) -> None:
        with self._lock:
            _write_json(self.root / "tables" / "visits.json", self.visits_state)
            _write_json(self.root / "tables" / "solutions.json", self.solutions)
            _write_json(self.root / "fields" / "fields.json", self.fields)

    # ---- inventory
    def inventory(self, settle_seconds: float = 0.0) -> list[dict]:
        """Every survey frame, from the sources and the epoch archive, as epochs and visits."""
        config = self.config
        cache_path = self.root / "tables" / "scan_cache.json"
        cache = _read_json(cache_path, {})
        scanned, notes = scan_sources([native_path(s) for s in config["sources"]], config["objects"],
                                      exclude=config["exclude"], cache=cache, settle_seconds=settle_seconds)
        _write_json(cache_path, cache)
        for note in notes:
            self.detail(f"scan: {note}")
        have = {frame.sha256 for frame in scanned}
        frames = list(scanned)
        for entry in load_index(self.root).get("epochs", []):
            archive = epoch_archive(self.root, entry)
            if archive.exists() and any(item["sha256"] not in have for item in entry.get("frames", [])):
                extra = [f for f in archived_frames(archive) if f.sha256 not in have]
                frames.extend(extra)
                have.update(f.sha256 for f in extra)
        plan = plan_epochs(frames, self.root, config["visit_gap_minutes"])
        per_visit = int(config["frames_per_visit"])
        for epoch in plan:
            visits = []
            for group in group_visits(epoch["frames"], config["visit_gap_minutes"], config["pointing_jump_arcmin"]):
                chunks = [group] if len(group) <= per_visit + 1 else [group[i:i + per_visit] for i in range(0, len(group), per_visit)]
                if len(chunks) > 1 and len(chunks[-1]) == 1:
                    chunks[-2] = chunks[-2] + chunks.pop()
                for chunk in chunks:
                    number = len(visits) + 1
                    jds = [f.jd for f in chunk if f.jd]
                    visits.append({"id": f"{epoch['id']}_v{number:02d}", "epoch": epoch["id"], "night": epoch["night"],
                                   "frames": chunk, "key": hashlib.sha256("".join(f.sha256 for f in chunk).encode()).hexdigest()[:16],
                                   "jd_start": min(jds), "jd_end": max(jds), "jd_mid": float(np.mean(jds)),
                                   "exposure": chunk[0].exposure, "filter": chunk[0].filter, "gain": chunk[0].gain,
                                   "offset": chunk[0].offset})
            epoch["visits"] = visits
        self._jd_by_sha = {f.sha256: f.jd for epoch in plan for f in epoch["frames"]}
        if plan and plan[0]["frames"]:
            self._any_frame = plan[0]["frames"][0].source
        return plan

    # ---- plate solving
    def _plate_solver(self):
        if self._solver is None:
            found = find_plate_solver(self.config.get("solver", "auto"))
            self._solver = found if found and found[0] == "astap" else False
        return self._solver or None

    def solve(self, record: SurveyFrame) -> dict | None:
        """ASTAP solution and quick quality of one raw frame (cached by content hash)."""
        cached = self.solutions.get(record.sha256)
        if cached is not None:
            return cached or None
        solver = self._plate_solver()
        work = self.root / "work" / "solve"
        work.mkdir(parents=True, exist_ok=True)
        target = work / f"{record.sha256[:16]}.fits"
        data, header = read_fits(record.source)
        keep = fits.Header()
        for key in ("FOCALLEN", "XPIXSZ", "YPIXSZ", "XBINNING", "YBINNING", "OBJCTRA", "OBJCTDEC", "RA", "DEC",
                    "DATE-OBS", "EXPTIME", "FILTER"):
            if key in header:
                keep[key] = header[key]
        result: dict = {}
        sky, noise = dia.background(data, tile=128)
        residual = data - sky
        stars = dia.find_stars(residual, noise=noise, fwhm=3.0, threshold=10.0, max_stars=800,
                               saturated=data >= self.config["saturation_adu"])
        exposure = max(_exposure(header), 1e-3)
        result.update(fwhm=dia.measure_fwhm(residual, stars), stars=len(stars), sky=float(np.median(sky)) / exposure,
                      noise=float(np.median(noise)) / exposure, exposure=exposure)
        header_wcs = None
        if header_has_wcs(header):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                header_wcs = WCS(header).celestial
        if header_wcs is not None:
            # Solved at capture time (or synthetic data): no plate solve needed.
            ra, dec = header_wcs.pixel_to_world_values((data.shape[1] - 1) / 2, (data.shape[0] - 1) / 2)
            matrix = header_wcs.pixel_scale_matrix
            result.update(ra=float(ra), dec=float(dec), scale_arcsec=float(np.sqrt(abs(np.linalg.det(matrix))) * 3600),
                          rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[1, 1]))),
                          wcs=header_wcs.to_header(relax=True).tostring(sep="\n"), shape=list(data.shape), wcs_source="header")
        elif solver:
            fits.PrimaryHDU(data.astype(np.float32), keep).writeto(target, overwrite=True)
            argument = _windows_path_from_wsl(target) if running_under_wsl() and solver[1].lower().endswith(".exe") else str(target)
            try:
                subprocess.run([solver[1], "-f", argument, "-r", "30", "-z", "2"], capture_output=True, text=True,
                               timeout=180, check=False)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FITSFixedWarning)
                    solved = _read_astap_wcs_header(target.with_suffix(".wcs"))
                    wcs = WCS(solved)
                ra, dec = wcs.pixel_to_world_values((data.shape[1] - 1) / 2, (data.shape[0] - 1) / 2)
                matrix = wcs.pixel_scale_matrix
                result.update(ra=float(ra), dec=float(dec), scale_arcsec=float(np.sqrt(abs(np.linalg.det(matrix))) * 3600),
                              rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[1, 1]))),
                              wcs=solved.tostring(sep="\n"), shape=list(data.shape))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.detail(f"ASTAP could not solve {record.name}: {exc}")
            finally:
                for suffix in (".fits", ".wcs", ".ini"):
                    target.with_suffix(suffix).unlink(missing_ok=True)
        with self._lock:
            self.solutions[record.sha256] = _clean(result)
        return result

    @staticmethod
    def solution_wcs(solution: dict | None) -> WCS | None:
        if not solution or not solution.get("wcs"):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            return WCS(fits.Header.fromstring(solution["wcs"], sep="\n"))

    # ---- fields
    # A field is a sky position *and* a camera orientation: across a meridian
    # flip the camera turns 180 degrees, so the PSF asymmetry, the flat-field
    # errors and detector defects all land differently on the sky. Each
    # orientation gets its own reference so subtractions are like-for-like.
    ROTATION_TOLERANCE_DEG = 20.0

    @staticmethod
    def _rotation_difference(first, second) -> float:
        if first is None or second is None:
            return 0.0
        return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)

    def assign_field(self, ra: float | None, dec: float | None, rotation: float | None = None) -> str | None:
        if ra is None or dec is None:
            return None
        best = None
        for item in self.fields["fields"]:
            distance = separation_arcmin((ra, dec), (item["ra"], item["dec"]))
            if (distance <= self.config["field_radius_arcmin"]
                    and self._rotation_difference(rotation, item.get("rotation")) <= self.ROTATION_TOLERANCE_DEG
                    and (best is None or distance < best[0])):
                best = (distance, item["id"])
        return best[1] if best else None

    def define_fields(self, plan: list[dict]) -> None:
        """Cluster plate-solved visit centres and orientations into fields (existing fields are kept)."""
        changed = False
        for epoch in plan:
            for visit in epoch["visits"]:
                solution = self.solve(visit["frames"][0])
                if not solution or "ra" not in solution:
                    continue
                rotation = solution.get("rotation_deg")
                if self.assign_field(solution["ra"], solution["dec"], rotation) is None:
                    number = len(self.fields["fields"]) + 1
                    self.fields["fields"].append({"id": f"f{number:02d}", "ra": solution["ra"], "dec": solution["dec"],
                                                  "rotation": rotation,
                                                  "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    self.log(f"New field f{number:02d} centred at RA {solution['ra']:.4f} Dec {solution['dec']:+.4f}, "
                             f"camera angle {rotation if rotation is None else round(rotation, 1)} deg")
                    changed = True
        if changed:
            self.save_state()

    def field(self, field_id: str) -> dict:
        return next(item for item in self.fields["fields"] if item["id"] == field_id)

    def visit_field(self, visit: dict) -> str | None:
        solution = self.solve(visit["frames"][0])
        if solution and "ra" in solution:
            return self.assign_field(solution["ra"], solution["dec"], solution.get("rotation_deg"))
        return None

    def fallback_reference(self, visit: dict, exclude: str | None = None) -> str | None:
        """Another field's reference covering this visit (e.g. a night with an unusual camera angle)."""
        solution = self.solve(visit["frames"][0]) or {}
        options = []
        for item in self.fields["fields"]:
            if item["id"] == exclude or self.reference(item["id"]) is None:
                continue
            distance = separation_arcmin((solution.get("ra"), solution.get("dec")), (item["ra"], item["dec"])) if "ra" in solution else 0.0
            if distance <= self.config["field_radius_arcmin"]:
                options.append((self._rotation_difference(solution.get("rotation_deg"), item.get("rotation")), distance, item["id"]))
        return min(options)[2] if options else None

    # ---- references
    def reference(self, field_id: str) -> "Reference | None":
        if field_id not in self._references:
            path = self.field_dir(field_id) / "ref" / "ref.fits"
            if not path.exists():
                return None
            self._references[field_id] = Reference.load(path.parent)
        return self._references[field_id]


# --------------------------------------------------------------- reference image

@dataclass
class Reference:
    directory: Path
    data: np.ndarray
    variance: np.ndarray
    mask: np.ndarray            # bit 1 no data, 2 saturated
    header: fits.Header
    wcs: WCS
    stars: dict                 # columns as numpy arrays
    gaia: dict | None
    meta: dict

    @property
    def shape(self):
        return self.data.shape

    @property
    def fwhm(self) -> float:
        return float(self.meta["fwhm"])

    @property
    def id(self) -> str:
        return self.meta["id"]

    def star_list(self, unsaturated: bool = True, limit: int | None = None) -> dia.StarList:
        keep = ~self.stars["saturated"] if unsaturated else np.ones(len(self.stars["x"]), bool)
        index = np.nonzero(keep)[0][:limit]
        return dia.StarList(self.stars["x"][index], self.stars["y"][index], self.stars["flux"][index],
                            self.stars["flux"][index], np.full(index.size, self.fwhm), self.stars["saturated"][index])

    @classmethod
    def load(cls, directory: Path) -> "Reference":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            data, header = fits.getdata(directory / "ref.fits", header=True)
            wcs = WCS(header).celestial
        variance = fits.getdata(directory / "ref_var.fits")
        mask = fits.getdata(directory / "ref_mask.fits")
        stars = _read_columns(directory / "ref_stars.csv")
        stars["saturated"] = stars["saturated"].astype(bool)
        gaia = _read_columns(directory / "gaia_matched.csv") if (directory / "gaia_matched.csv").exists() else None
        meta = _read_json(directory / "ref.json", {})
        return cls(directory, data.astype(np.float32), variance.astype(np.float32), mask.astype(np.uint8), header, wcs,
                   stars, gaia, meta)


def _read_columns(path: Path) -> dict:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return {}
    columns = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        try:
            columns[key] = np.array([float(v) if v not in ("", "None") else np.nan for v in values])
        except ValueError:
            columns[key] = np.array(values, dtype=object)
    return columns


def _grid(field: dict, solutions: list[dict], margin: float) -> tuple[WCS, tuple[int, int]]:
    """North-up TAN grid at the native scale covering the given frame footprints."""
    scale = float(np.median([s["scale_arcsec"] for s in solutions])) / 3600
    corners = []
    for solution in solutions:
        wcs = Survey.solution_wcs(solution)
        height, width = solution["shape"]
        xs, ys = np.array([0, width - 1, 0, width - 1]), np.array([0, 0, height - 1, height - 1])
        corners.append(np.column_stack(wcs.pixel_to_world_values(xs, ys)))
    corners = np.concatenate(corners)
    probe = WCS(naxis=2)
    probe.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    probe.wcs.crval = [field["ra"], field["dec"]]
    probe.wcs.crpix = [0, 0]
    probe.wcs.cdelt = [-scale, scale]
    px, py = probe.world_to_pixel_values(corners[:, 0], corners[:, 1])
    # The footprint common to most frames, padded: robust to a stray rotated frame.
    x0, x1 = np.percentile(px, [10, 90])
    y0, y1 = np.percentile(py, [10, 90])
    width = int(math.ceil((x1 - x0) * (1 + 2 * margin)))
    height = int(math.ceil((y1 - y0) * (1 + 2 * margin)))
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [field["ra"], field["dec"]]
    grid.wcs.cdelt = [-scale, scale]
    # The probe's reference point sits at 0-based pixel -1; centre the footprint on the grid.
    grid.wcs.crpix = [(width - 1) / 2 - (x0 + x1) / 2, (height - 1) / 2 - (y0 + y1) / 2]
    grid.wcs.radesys = "ICRS"
    return grid, (height, width)


def _aperture_fluxes(image: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    fluxes = np.full(len(xy), np.nan)
    half = int(math.ceil(3 * radius)) + 1
    height, width = image.shape
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    for index, (x, y) in enumerate(xy):
        ix, iy = int(round(x)), int(round(y))
        if not (half <= ix < width - half and half <= iy < height - half):
            continue
        cut = image[iy - half:iy + half + 1, ix - half:ix + half + 1]
        distance = np.hypot(xx - (x - ix), yy - (y - iy))
        inner, ring = distance <= radius, (distance >= 2 * radius) & (distance <= 3 * radius)
        if not np.isfinite(cut[inner]).all() or np.isfinite(cut[ring]).sum() < 10:
            continue
        fluxes[index] = float(np.sum(cut[inner] - np.nanmedian(cut[ring])))
    return fluxes


def _photometric_scale(image: np.ndarray, reference: np.ndarray, xy: np.ndarray, radius: float) -> tuple[float, float, int]:
    """Median flux ratio image/reference over bright stars."""
    a = _aperture_fluxes(image, xy, radius)
    b = _aperture_fluxes(reference, xy, radius)
    good = np.isfinite(a) & np.isfinite(b) & (b > 0)
    if good.sum() < 5:
        return float("nan"), float("nan"), int(good.sum())
    ratio = a[good] / b[good]
    median = float(np.median(ratio))
    keep = np.abs(ratio - median) < 3 * max(dia.robust_sigma(ratio), 1e-3)
    return float(np.median(ratio[keep])), float(dia.robust_sigma(ratio[keep]) / math.sqrt(max(keep.sum(), 1))), int(keep.sum())


def map_frame(survey: Survey, frame: Frame, grid_wcs: WCS, grid_shape, catalog_xy: np.ndarray | None) -> dia.PolyMap | None:
    """Grid -> detector pixel map for one frame: WCS (or star pattern) seed, refined on stars."""
    wcs = survey.solution_wcs(survey.solve(frame.record))
    initial = _wcs_map(grid_wcs, wcs, grid_shape) if wcs is not None else None
    if initial is None and catalog_xy is not None and len(catalog_xy) >= 20:
        initial = _rigid_map(catalog_xy, frame.stars.xy, grid_shape)
    if initial is None:
        return None
    if catalog_xy is None or len(catalog_xy) < 20 or len(frame.stars) < 20:
        return initial
    try:
        refined = dia.refine_map(initial, frame.stars.xy, catalog_xy, order=3 if len(catalog_xy) > 400 else 2)
    except ValueError as exc:
        survey.detail(f"{frame.record.name}: star refinement failed ({exc}); using the WCS map")
        return initial
    if refined.matches < 25 or refined.rms > 0.6:
        survey.detail(f"{frame.record.name}: weak star match ({refined.matches} stars, rms {refined.rms:.2f} px)")
        return initial if wcs is not None else None
    return refined


@dataclass
class Aligned:
    frame: Frame
    mapping: dia.PolyMap
    data: np.ndarray
    variance: np.ndarray
    bad: np.ndarray
    saturated: np.ndarray
    scale: float = 1.0
    scale_error: float = float("nan")


def align_frame(frame: Frame, mapping: dia.PolyMap, grid_shape) -> Aligned:
    images = {"data": (frame.data, 3), "variance": (frame.variance, 1), "bad": (frame.bad.astype(np.float32), 1),
              "saturated": (ndimage.binary_dilation(frame.saturated, iterations=2).astype(np.float32), 1)}
    out = dia.resample(images, mapping, grid_shape)
    data, variance = out["data"], out["variance"]
    bad = out["bad"] > 0.01
    data[bad] = np.nan
    variance[bad] = np.nan
    return Aligned(frame, mapping, data, variance, bad | ~np.isfinite(data), out["saturated"] > 0.01)


def stack(aligned: list[Aligned]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted mean with per-pixel outlier rejection (cosmic rays, satellites)."""
    data = np.stack([a.data for a in aligned])
    variance = np.stack([a.variance for a in aligned])
    valid = np.isfinite(data) & np.isfinite(variance) & (variance > 0)
    present = valid.copy()
    if len(aligned) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(np.where(valid, data, np.nan), axis=0)
            # A few per cent tolerance keeps star cores (small PSF changes)
            # while cosmic rays and satellite trails are rejected.
            z = np.abs(data - median) / np.sqrt(np.where(valid, variance, np.inf) + (0.05 * median) ** 2)
        valid &= ~(z > 5)
        valid |= present & ~valid.any(axis=0)
    weights = np.array([1.0 / max(np.nanmedian(a.variance), 1e-20) for a in aligned], dtype=np.float32)[:, None, None]
    w = np.where(valid, weights, 0)
    total = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(total > 0, (w * np.nan_to_num(data)).sum(axis=0) / total, np.nan)
        var = np.where(total > 0, (w ** 2 * np.nan_to_num(variance)).sum(axis=0) / total ** 2, np.nan)
    return mean.astype(np.float32), var.astype(np.float32), present.sum(axis=0).astype(np.uint8)


# ------------------------------------------------------------- Gaia catalogue

def fetch_gaia(ra: float, dec: float, radius_arcmin: float, mag_limit: float = 18.0, log: Log = print) -> list[dict]:
    """Gaia DR3 cone from VizieR (coordinates only are sent)."""
    from astropy.io.votable import parse_single_table
    from .survey_catalogs import ENDPOINTS, _fetch
    params = {"-source": "I/355/gaiadr3", "-c": f"{ra:.6f} {dec:+.6f}", "-c.rm": f"{radius_arcmin:.2f}",
              "-out": "Source RA_ICRS DE_ICRS Gmag e_Gmag BPmag RPmag pmRA pmDE Plx", "-out.max": "40000",
              "Gmag": f"<{mag_limit}"}
    data = _fetch(ENDPOINTS["vizier"], params, timeout=90)
    table = parse_single_table(io.BytesIO(data)).to_table()
    rows = []
    for row in table:
        def value(name):
            item = row[name]
            return None if np.ma.is_masked(item) else float(item)
        rows.append({"source_id": str(row["Source"]), "ra": value("RA_ICRS"), "dec": value("DE_ICRS"),
                     "g": value("Gmag"), "g_err": value("e_Gmag"), "bp": value("BPmag"), "rp": value("RPmag"),
                     "pmra": value("pmRA"), "pmdec": value("pmDE"), "parallax": value("Plx")})
    log(f"Gaia DR3: {len(rows)} star(s) to G<{mag_limit} within {radius_arcmin:.1f}' of {ra:.4f} {dec:+.4f}")
    return rows


GAIA_COLUMNS = ["source_id", "ra", "dec", "g", "g_err", "bp", "rp", "pmra", "pmdec", "parallax"]


def field_gaia(survey: Survey, field: dict, radius_arcmin: float) -> list[dict] | None:
    if (survey.config.get("photometric_catalog") or "").lower() != "gaia":
        return None
    path = survey.field_dir(field["id"]) / "gaia.csv"
    if path.exists():
        columns = _read_columns(path)
        return [dict(zip(columns, values)) for values in zip(*columns.values())] if columns else []
    try:
        rows = fetch_gaia(field["ra"], field["dec"], radius_arcmin, log=survey.log)
    except Exception as exc:  # network is optional; magnitudes stay instrumental without it
        survey.log(f"Gaia catalogue unavailable ({type(exc).__name__}: {exc}); magnitudes will be instrumental")
        return None
    _write_csv(path, rows, GAIA_COLUMNS)
    return rows


def _gaia_at_epoch(rows: list[dict], jd: float) -> tuple[np.ndarray, np.ndarray]:
    years = (jd - 2457389.0) / 365.25    # Gaia DR3 epoch J2016.0
    ra = np.array([r["ra"] for r in rows], float)
    dec = np.array([r["dec"] for r in rows], float)
    pmra = np.nan_to_num(np.array([r["pmra"] if r["pmra"] is not None else np.nan for r in rows], float))
    pmdec = np.nan_to_num(np.array([r["pmdec"] if r["pmdec"] is not None else np.nan for r in rows], float))
    return ra + pmra * years / 3.6e6 / np.cos(np.radians(dec)), dec + pmdec * years / 3.6e6


def calibrate_photometry(image, variance, fwhm, xy, gaia_g, gaia_color) -> dict:
    """Zero point m = ZP - 2.5 log10(PSF flux) against Gaia G, with a colour term for reference."""
    zps, colors, errors = [], [], []
    for (x, y), g, color in zip(xy, gaia_g, gaia_color):
        measured = dia.psf_flux(image, variance, x, y, fwhm)
        if measured is None or measured.flux <= 0 or measured.snr < 30:
            continue
        zps.append(g + 2.5 * math.log10(measured.flux))
        colors.append(color)
        errors.append(1.0857 / measured.snr)
    if len(zps) < 5:
        return {"zp": None, "zp_err": None, "stars": len(zps)}
    zps, colors = np.array(zps), np.array(colors, float)
    median = float(np.median(zps))
    keep = np.abs(zps - median) < max(3 * dia.robust_sigma(zps), 0.05)
    zp = float(np.median(zps[keep]))
    result = {"zp": zp, "zp_err": float(1.2533 * dia.robust_sigma(zps[keep]) / math.sqrt(keep.sum())),
              "zp_scatter": float(dia.robust_sigma(zps[keep])), "stars": int(keep.sum())}
    usable = keep & np.isfinite(colors)
    if usable.sum() >= 20:
        slope, intercept = np.polyfit(colors[usable], zps[usable], 1)
        result.update(color_term=float(slope), color_zero=float(intercept),
                      color_note="ZP = color_zero + color_term * (BP-RP); magnitudes use the colour-independent median ZP")
    return result


# ------------------------------------------------------------ reference build

def _visit_quality(survey: Survey, visit: dict) -> dict | None:
    solution = survey.solve(visit["frames"][0])
    if not solution or "ra" not in solution or not np.isfinite(solution.get("fwhm") or np.nan):
        return None
    return solution


def build_reference(survey: Survey, field_id: str, plan: list[dict], *, force: bool = False) -> Reference | None:
    """Deep reference from the sharpest visits, spread over several nights."""
    settings = survey.config["reference"]
    field = survey.field(field_id)
    directory = survey.field_dir(field_id) / "ref"
    if (directory / "ref.fits").exists() and not force:
        return survey.reference(field_id)
    candidates = []
    for epoch in plan:
        if settings.get("epochs") and epoch["id"] not in settings["epochs"]:
            continue
        for visit in epoch["visits"]:
            if len(visit["frames"]) < survey.config["min_frames"] or survey.visit_field(visit) != field_id:
                continue
            quality = _visit_quality(survey, visit)
            if quality:
                candidates.append((visit, quality))
    if not candidates:
        survey.log(f"{field_id}: no solved visits for a reference")
        return None
    # The dominant camera settings; mixing gains or exposures is allowed later
    # for subtraction, but the reference should be homogeneous.
    # Settings used on the most nights win (one long run on a single night
    # must not define the reference), then the most frames.
    nights_by_setting, frames_by_setting = defaultdict(set), defaultdict(int)
    for visit, _ in candidates:
        key = (visit["gain"], visit["offset"], visit["exposure"])
        nights_by_setting[key].add(visit["night"])
        frames_by_setting[key] += len(visit["frames"])
    dominant = max(frames_by_setting, key=lambda key: (len(nights_by_setting[key]), frames_by_setting[key]))
    candidates = [(v, q) for v, q in candidates if (v["gain"], v["offset"], v["exposure"]) == dominant]
    best_fwhm = min(q["fwhm"] for _, q in candidates)
    candidates = sorted((item for item in candidates if item[1]["fwhm"] <= settings["fwhm_tolerance"] * best_fwhm),
                        key=lambda item: item[1]["fwhm"])
    chosen, per_night = [], defaultdict(int)
    for visit, quality in candidates:
        if per_night[visit["night"]] >= settings["max_per_night"]:
            continue
        chosen.append((visit, quality))
        per_night[visit["night"]] += 1
        if len(chosen) >= settings["max_visits"]:
            break
    nights = sorted({v["night"] for v, _ in chosen})
    if len(nights) < settings["min_nights"]:
        # A one-night reference would absorb anything that lasts the night.
        survey.log(f"{field_id}: only {len(nights)} night(s) of matching visits (need {settings['min_nights']}); no reference yet. "
                   "Its visits are subtracted against an overlapping field's reference meanwhile.")
        return None
    survey.log(f"{field_id}: building reference from {len(chosen)} visit(s) over {len(nights)} night(s) "
               f"(gain {dominant[0]}, offset {dominant[1]}, {dominant[2]:g} s; FWHM {best_fwhm:.2f}-"
               f"{max(q['fwhm'] for _, q in chosen):.2f} px)")
    solutions = [survey.solve(f) for visit, _ in chosen for f in visit["frames"]]
    solutions = [s for s in solutions if s and "wcs" in s]
    grid_wcs, grid_shape = _grid(field, solutions, survey.config["grid_margin"])
    survey.log(f"{field_id}: grid {grid_shape[1]}x{grid_shape[0]} px at {solutions[0]['scale_arcsec']:.3f}\"/px")
    work = directory / "work"
    work.mkdir(parents=True, exist_ok=True)
    catalog = None
    stacks = []
    for iteration in (1, 2):
        # Iteration 1 maps with plate solutions; iteration 2 refines every frame
        # on the stars of the first reference.
        use = chosen[:max(4, len(chosen) // 2)] if iteration == 1 else chosen
        stacks = []
        anchor = None
        for visit, quality in use:
            frames = [prepare_frame(survey, f) for f in visit["frames"]]
            aligned = []
            for frame in frames:
                mapping = map_frame(survey, frame, grid_wcs, grid_shape, catalog)
                if mapping is not None:
                    aligned.append(align_frame(frame, mapping, grid_shape))
            if len(aligned) < survey.config["min_frames"]:
                continue
            mean, variance, count = stack(aligned)
            saturated = np.any([a.saturated for a in aligned], axis=0)
            fwhm = float(np.median([a.frame.fwhm for a in aligned]))
            if anchor is None:
                anchor = mean
                anchor_stars = dia.find_stars(np.nan_to_num(mean), fwhm=fwhm, threshold=20, max_stars=400) if catalog is None else None
                scale, error = 1.0, 0.0
            else:
                xy = catalog[:400] if catalog is not None else anchor_stars.xy
                scale, error, _ = _photometric_scale(mean, anchor, xy, 2.0 * fwhm)
                if not np.isfinite(scale) or scale <= 0:
                    survey.log(f"{visit['id']}: no photometric scale against the anchor visit; skipped")
                    continue
            index = len(stacks)
            np.save(work / f"data_{index}.npy", (mean / scale).astype(np.float32))
            np.save(work / f"var_{index}.npy", (variance / scale ** 2).astype(np.float32))
            np.save(work / f"sat_{index}.npy", saturated)
            noise = float(np.sqrt(np.nanmedian(variance))) / scale
            stacks.append({"visit": visit["id"], "night": visit["night"], "scale": scale, "scale_error": error,
                           "fwhm": fwhm, "noise": noise, "frames": [a.frame.record.sha256 for a in aligned],
                           "map_rms": [a.mapping.rms for a in aligned], "map_matches": [a.mapping.matches for a in aligned]})
            survey.detail(f"reference input {visit['id']}: FWHM {fwhm:.2f} px, scale {scale:.4f}, "
                          f"map rms {np.nanmedian([a.mapping.rms for a in aligned]):.3f} px")
        if len(stacks) < 2:
            survey.log(f"{field_id}: fewer than two usable visits; no reference")
            return None
        data, variance, mask, coverage = _combine_stacks(work, stacks, grid_shape)
        fwhm = float(np.median([s["fwhm"] for s in stacks]))
        stars = dia.find_stars(np.nan_to_num(data), fwhm=fwhm, threshold=8.0, max_stars=4000,
                               saturated=(mask & 2) > 0, bad=(mask & 1) > 0)
        catalog = stars.xy[~stars.saturated]
        survey.log(f"{field_id}: reference iteration {iteration}: {len(stacks)} visit(s), {len(stars)} star(s), "
                   f"FWHM {dia.measure_fwhm(np.nan_to_num(data), stars):.2f} px")
    measured_fwhm = dia.measure_fwhm(np.nan_to_num(data), stars)
    fwhm = measured_fwhm if np.isfinite(measured_fwhm) else fwhm
    # Astrometry and photometry against Gaia.
    meta = {"id": hashlib.sha256("".join(f for s in stacks for f in s["frames"]).encode()).hexdigest()[:12],
            "field": field_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pipeline": PIPELINE_VERSION,
            "visits": stacks, "nights": sorted({s["night"] for s in stacks}), "fwhm": fwhm, "units": "ADU/s of the anchor visit",
            "anchor_visit": stacks[0]["visit"], "settings": {"gain": dominant[0], "offset": dominant[1], "exposure": dominant[2]},
            "pixel_scale_arcsec": float(np.mean(proj_plane_pixel_scales(grid_wcs))) * 3600,
            "shape": list(grid_shape), "last_jd": max(survey_frame_jd(survey, s["frames"]) for s in stacks)}
    half_diagonal = math.hypot(*grid_shape) / 2 * float(np.mean(proj_plane_pixel_scales(grid_wcs))) * 60
    gaia_rows = field_gaia(survey, field, half_diagonal + 2)
    star_ra, star_dec = grid_wcs.pixel_to_world_values(stars.x, stars.y)
    gaia_columns = None
    if gaia_rows:
        jd_mid = float(np.mean([survey_frame_jd(survey, s["frames"]) for s in stacks]))
        g_ra, g_dec = _gaia_at_epoch(gaia_rows, jd_mid)
        gx, gy = grid_wcs.world_to_pixel_values(g_ra, g_dec)
        star_index, gaia_index = dia.match_points(stars.xy, np.column_stack([gx, gy]), 3.0)
        clean = ~stars.saturated[star_index]
        if clean.sum() >= 30:
            sky = SkyCoord(g_ra[gaia_index[clean]] * u.deg, g_dec[gaia_index[clean]] * u.deg)
            refined = fit_wcs_from_points((stars.x[star_index[clean]], stars.y[star_index[clean]]), sky,
                                          proj_point=SkyCoord(field["ra"] * u.deg, field["dec"] * u.deg),
                                          projection="TAN", sip_degree=3)
            fit_ra, fit_dec = refined.pixel_to_world_values(stars.x[star_index[clean]], stars.y[star_index[clean]])
            residual = SkyCoord(fit_ra * u.deg, fit_dec * u.deg).separation(sky).arcsec
            before_ra, before_dec = grid_wcs.pixel_to_world_values(stars.x[star_index[clean]], stars.y[star_index[clean]])
            before = SkyCoord(before_ra * u.deg, before_dec * u.deg).separation(sky).arcsec
            meta["astrometry"] = {"catalog": "Gaia DR3 (proper motion to the reference epoch)", "stars": int(clean.sum()),
                                  "rms_arcsec": float(np.sqrt(np.mean(residual ** 2))),
                                  "median_arcsec": float(np.median(residual)), "before_refit_rms_arcsec": float(np.sqrt(np.mean(before ** 2))),
                                  "model": "TAN-SIP degree 3"}
            grid_wcs = refined
            star_ra, star_dec = grid_wcs.pixel_to_world_values(stars.x, stars.y)
            survey.log(f"{field_id}: astrometry vs Gaia DR3: {clean.sum()} stars, rms {meta['astrometry']['rms_arcsec']:.3f}\" "
                       f"(plate solutions {meta['astrometry']['before_refit_rms_arcsec']:.3f}\")")
        gx, gy = grid_wcs.world_to_pixel_values(g_ra, g_dec)
        g = np.array([r["g"] for r in gaia_rows], float)
        color = np.array([(r["bp"] - r["rp"]) if r["bp"] is not None and r["rp"] is not None else np.nan for r in gaia_rows], float)
        inside = (gx > 20) & (gx < grid_shape[1] - 20) & (gy > 20) & (gy < grid_shape[0] - 20)
        tree = cKDTree(np.column_stack([gx, gy]))
        neighbours = np.array([len(tree.query_ball_point((x, y), 8.0)) for x, y in zip(gx, gy)])
        saturated_ref = (mask & 2) > 0
        ix, iy = np.clip(np.round(gx).astype(int), 0, grid_shape[1] - 1), np.clip(np.round(gy).astype(int), 0, grid_shape[0] - 1)
        usable = inside & (neighbours == 1) & (g > 11.5) & (g < 17.5) & ~saturated_ref[iy, ix]
        photometry = calibrate_photometry(data, variance, fwhm, np.column_stack([gx[usable], gy[usable]]), g[usable], color[usable])
        meta["photometry"] = {"catalog": "Gaia DR3 G", "band": "G (Gaia-calibrated luminance)", **photometry,
                              "method": "Gaussian PSF-fit flux on the reference; the same estimator is used for differences"}
        if photometry.get("zp") is not None:
            survey.log(f"{field_id}: zero point G = {photometry['zp']:.3f} +/- {photometry['zp_err']:.3f} "
                       f"({photometry['stars']} stars, scatter {photometry['zp_scatter']:.3f} mag)")
        gaia_columns = {"source_id": [r["source_id"] for r in gaia_rows], "x": gx, "y": gy, "g": g, "bp_rp": color,
                        "isolated": (neighbours == 1).astype(int), "inside": inside.astype(int)}
    # Products
    header = grid_wcs.to_header(relax=True)
    header["BUNIT"] = "ADU/s"
    header["REFID"] = meta["id"]
    header["NVISITS"] = len(stacks)
    header["FWHM"] = (fwhm, "pixels")
    header["PIPELINE"] = PIPELINE_VERSION
    if meta.get("photometry", {}).get("zp") is not None:
        header["MAGZP"] = (meta["photometry"]["zp"], "G = MAGZP - 2.5 log10(PSF flux ADU/s)")
    fits.PrimaryHDU(data, header).writeto(directory / "ref.fits", overwrite=True)
    fits.PrimaryHDU(variance, header).writeto(directory / "ref_var.fits", overwrite=True)
    fits.PrimaryHDU(mask, header).writeto(directory / "ref_mask.fits", overwrite=True)
    fits.PrimaryHDU(coverage, header).writeto(directory / "ref_cov.fits", overwrite=True)
    zp = meta.get("photometry", {}).get("zp")
    psf = [dia.psf_flux(data, variance, x, y, fwhm) for x, y in zip(stars.x, stars.y)]
    rows = [{"id": i + 1, "x": stars.x[i], "y": stars.y[i], "ra": star_ra[i], "dec": star_dec[i], "flux": stars.flux[i],
             "psf_flux": p.flux if p else None, "psf_flux_err": p.error if p else None,
             "mag": (zp - 2.5 * math.log10(p.flux)) if (zp is not None and p and p.flux > 0) else None,
             "fwhm": stars.fwhm[i], "saturated": int(stars.saturated[i])} for i, p in enumerate(psf)]
    _write_csv(directory / "ref_stars.csv", rows, ["id", "x", "y", "ra", "dec", "flux", "psf_flux", "psf_flux_err", "mag", "fwhm", "saturated"])
    if gaia_columns is not None:
        _write_csv(directory / "gaia_matched.csv", [dict(zip(gaia_columns, values)) for values in zip(*gaia_columns.values())],
                   list(gaia_columns))
    # Depth: 5-sigma point-source limit from blank-position PSF fits.
    meta["limiting_mag_5sigma"] = _limiting_mag(data, variance, fwhm, zp, ((mask & 1) == 0))
    _write_json(directory / "ref.json", meta)
    shutil.rmtree(work, ignore_errors=True)
    survey._references.pop(field_id, None)
    field["reference"] = {"id": meta["id"], "visits": len(stacks), "nights": meta["nights"], "fwhm": fwhm,
                          "zp": zp, "shape": list(grid_shape)}
    survey.save_state()
    survey.log(f"{field_id}: reference {meta['id']} written ({directory}); 5-sigma depth "
               f"{meta['limiting_mag_5sigma']['median'] if meta['limiting_mag_5sigma'] else 'n/a'}")
    return survey.reference(field_id)


def survey_frame_jd(survey: Survey, shas: list[str]) -> float:
    values = [survey._jd_by_sha.get(s) for s in shas] if hasattr(survey, "_jd_by_sha") else []
    values = [v for v in values if v]
    return float(np.mean(values)) if values else float("nan")


def _combine_stacks(work: Path, stacks: list[dict], shape) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sigma-clipped weighted mean of visit stacks, streamed in row blocks."""
    data = [np.load(work / f"data_{i}.npy", mmap_mode="r") for i in range(len(stacks))]
    variance = [np.load(work / f"var_{i}.npy", mmap_mode="r") for i in range(len(stacks))]
    saturated = [np.load(work / f"sat_{i}.npy", mmap_mode="r") for i in range(len(stacks))]
    weights = np.array([1.0 / (s["noise"] ** 2 * s["fwhm"] ** 2) for s in stacks], np.float32)[:, None, None]
    result = np.full(shape, np.nan, np.float32)
    result_var = np.full(shape, np.nan, np.float32)
    mask = np.zeros(shape, np.uint8)
    coverage = np.zeros(shape, np.uint8)
    for start in range(0, shape[0], 128):
        stop = min(shape[0], start + 128)
        values = np.stack([d[start:stop] for d in data])
        var = np.stack([v[start:stop] for v in variance])
        present = np.isfinite(values) & np.isfinite(var) & (var > 0)
        valid = present.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(np.where(valid, values, np.nan), axis=0)
            if len(stacks) >= 3:
                # Seeing differences change star cores by several per cent;
                # only departures beyond that (transients, satellites) are clipped.
                tolerance = np.sqrt(np.where(valid, var, np.inf) + (0.08 * median) ** 2)
                valid &= ~(np.abs(values - median) > 4 * tolerance)
                valid |= present & ~valid.any(axis=0)
        w = np.where(valid, weights, 0)
        total = w.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[start:stop] = np.where(total > 0, (w * np.nan_to_num(values)).sum(axis=0) / total, np.nan)
            result_var[start:stop] = np.where(total > 0, (w ** 2 * np.nan_to_num(var)).sum(axis=0) / total ** 2, np.nan)
        count = present.sum(axis=0)
        coverage[start:stop] = np.minimum(count, 255)
        mask[start:stop] |= np.where(count < max(2, len(stacks) // 3), 1, 0).astype(np.uint8)
        mask[start:stop] |= np.where(np.any([s[start:stop] for s in saturated], axis=0), 2, 0).astype(np.uint8)
    del data, variance, saturated
    return result, result_var, mask, coverage


def _limiting_mag(image, variance, fwhm, zp, valid, samples: int = 400, correction=None) -> dict | None:
    rng = np.random.default_rng(12345)
    ys, xs = np.nonzero(valid[::8, ::8])
    if not ys.size:
        return None
    pick = rng.choice(ys.size, size=min(samples, ys.size), replace=False)
    errors = []
    for y, x in zip(ys[pick] * 8, xs[pick] * 8):
        measured = dia.psf_flux(image, variance, float(x), float(y), fwhm)
        if measured is not None and np.isfinite(measured.error) and measured.error > 0:
            factor = float(correction[y, x]) if correction is not None and np.isfinite(correction[y, x]) else 1.0
            errors.append(measured.error * factor)
    if len(errors) < 20:
        return None
    errors = np.array(errors)
    flux = 5 * np.percentile(errors, [10, 50, 90])
    if zp is None:
        return {"flux_5sigma": float(flux[1]), "median": None}
    mags = zp - 2.5 * np.log10(flux)
    return {"flux_5sigma": float(flux[1]), "median": float(mags[1]), "deep_10pct": float(mags[0]), "shallow_90pct": float(mags[2])}
