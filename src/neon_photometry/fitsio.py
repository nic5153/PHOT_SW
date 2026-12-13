from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.exceptions import AstropyUserWarning, AstropyWarning
from astropy.wcs import FITSFixedWarning, WCS

from .models import FrameRecord


FITS_SUFFIXES = {".fits", ".fit", ".fts"}
SEQUENCE_PATTERN = re.compile(r"_(\d+)_Bin\d+x\d+", re.IGNORECASE)


def frame_sort_key(path: Path) -> tuple[int, int | str, str]:
    """Sort camera frames by acquisition sequence when filenames expose it."""
    match = SEQUENCE_PATTERN.search(path.name)
    if match:
        return (0, int(match.group(1)), path.name.casefold())
    return (1, path.name.casefold(), path.as_posix().casefold())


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


def open_fits(path: Path | str) -> fits.HDUList:
    """Open a FITS file, or a frame inside an uncompressed raw-frame tarball (``x.tar::member``)."""
    if "::" in str(path):
        from .archives import is_seekable_member, open_member

        if is_seekable_member(path):
            return open_member(path)
    return fits.open(path, memmap=False)


def read_fits(path: Path) -> tuple[np.ndarray, fits.Header]:
    # Camera software occasionally writes repairable FITS cards. Astropy still
    # validates the file; these notices do not need to flood the workstation log.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with open_fits(path) as hdul:
            for hdu in hdul:
                if hdu.data is not None and np.asarray(hdu.data).ndim == 2:
                    return np.asarray(hdu.data, dtype=np.float32), hdu.header.copy()
    raise ValueError(f"No 2D image HDU found in {path}")


def read_header(path: Path | str) -> fits.Header:
    """Header of the first 2D image HDU (works for members of uncompressed tarballs too)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with open_fits(path) as hdul:
            for hdu in hdul:
                if hdu.header.get("NAXIS", 0) == 2 or hdu.header.get("ZNAXIS", 0) == 2 or getattr(hdu, "is_image", False) and hdu.data is not None:
                    return hdu.header.copy()
            return hdul[0].header.copy()


def write_fits(
    path: Path, data: np.ndarray, header: fits.Header | dict[str, object]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=fits.Header(header)).writeto(
        path, overwrite=True
    )


_SCALE_KEYS = ("CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2")
# A solved image's pixel scale; capture programs that write only the mount's
# pointing (CTYPE, CRVAL, CRPIX and no scale) leave astropy's default of
# 1 degree per pixel, which is not a plate solution.
MAX_PIXEL_SCALE_DEG = 0.5


def header_has_wcs(header: fits.Header) -> bool:
    """True for a real celestial WCS: projection, reference point and a plausible pixel scale."""
    if not any(key in header for key in _SCALE_KEYS):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
            if not wcs.has_celestial:
                return False
            from astropy.wcs.utils import proj_plane_pixel_scales
            scales = proj_plane_pixel_scales(wcs.celestial)
        return bool(np.all(np.isfinite(scales)) and np.all(scales > 0) and np.all(scales < MAX_PIXEL_SCALE_DEG))
    except Exception:
        return False


def header_has_wcs_hint(header: fits.Header) -> bool:
    """Fast staging check for celestial WCS without constructing an Astropy WCS."""
    ctype1 = str(header.get("CTYPE1", "")).upper()
    ctype2 = str(header.get("CTYPE2", "")).upper()
    return (
        ("RA" in ctype1 and "DEC" in ctype2)
        or ("DEC" in ctype1 and "RA" in ctype2)
    ) and "CRPIX1" in header and "CRPIX2" in header and any(key in header for key in _SCALE_KEYS)


def observation_jd(header: fits.Header) -> float | None:
    """UTC midpoint JD. Never silently label barycentric TDB as UTC JD."""
    try:
        scale = str(header.get("TIMESYS", "UTC")).strip().lower()
        if "DATE-AVG" in header:
            return float(Time(header["DATE-AVG"], scale=scale).utc.jd)
        if "JD-AVG" in header:
            return float(Time(float(header["JD-AVG"]), format="jd", scale=scale).utc.jd)
        if "MJD-AVG" in header:
            return float(Time(float(header["MJD-AVG"]), format="mjd", scale=scale).utc.jd)
        if "DATE-OBS" in header:
            start = Time(header["DATE-OBS"], scale=scale).utc.jd
        elif "MJD-OBS" in header:
            start = Time(float(header["MJD-OBS"]), format="mjd", scale=scale).utc.jd
        elif "JD" in header:
            start = Time(float(header["JD"]), format="jd", scale=scale).utc.jd
        else:
            return None
        exposure = float(header.get("EXPTIME", header.get("EXPOSURE", 0)))
        return float(start + max(0.0, exposure) / 172800.0)
    except (TypeError, ValueError):
        return None


def raw_aperture_peaks(
    path: Path,
    positions: list[tuple[float, float]],
    radius: float,
) -> tuple[tuple[int, int], list[float]]:
    """Image shape and the largest pixel inside each circular aperture.

    Reads only the cutouts, so checking raw lights for saturation does not
    load whole frames. Scaling keywords (BZERO for unsigned 16-bit) apply.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=False, lazy_load_hdus=True) as hdul:
            hdu = next(
                (item for item in hdul if int(item.header.get("NAXIS", 0)) == 2
                 and int(item.header.get("NAXIS1", 0)) > 0 and int(item.header.get("NAXIS2", 0)) > 0),
                None,
            )
            if hdu is None:
                raise ValueError(f"No 2D image HDU found in {path}")
            height, width = int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"])
            peaks = []
            for x, y in positions:
                if not np.isfinite([x, y, radius]).all():
                    peaks.append(float("nan"))
                    continue
                x0, x1 = max(0, int(np.floor(x - radius))), min(width, int(np.ceil(x + radius)) + 1)
                y0, y1 = max(0, int(np.floor(y - radius))), min(height, int(np.ceil(y + radius)) + 1)
                if x1 <= x0 or y1 <= y0:
                    peaks.append(float("nan"))
                    continue
                cutout = np.asarray(hdu.section[y0:y1, x0:x1], dtype=np.float64)
                yy, xx = np.indices(cutout.shape)
                inside = ((xx + x0 - x) ** 2 + (yy + y0 - y) ** 2 <= radius**2) & np.isfinite(cutout)
                peaks.append(float(np.max(cutout[inside])) if inside.any() else float("nan"))
    return (height, width), peaks


SITE_KEYS = (
    ("SITELAT", "SITELONG", "ELEVATIO"),
    ("LAT-OBS", "LONG-OBS", "ALT-OBS"),
    ("OBSGEO-B", "OBSGEO-L", "OBSGEO-H"),
)


def _header_degrees(value: object) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return None
        degrees = float(Angle(text, unit=u.deg).deg)
    except (TypeError, ValueError):
        return None
    return degrees if np.isfinite(degrees) else None


def observation_site(header: fits.Header) -> tuple[float, float, float] | None:
    """Geodetic (latitude, east longitude, height m) of the observatory."""
    for lat_key, lon_key, height_key in SITE_KEYS:
        if lat_key not in header or lon_key not in header:
            continue
        latitude, longitude = _header_degrees(header[lat_key]), _header_degrees(header[lon_key])
        if latitude is None or longitude is None or abs(latitude) > 90:
            continue
        try:
            height = float(header.get(height_key, 0.0))
        except (TypeError, ValueError):
            height = 0.0
        return latitude, float(Angle(longitude, unit=u.deg).wrap_at(180 * u.deg).deg), height if np.isfinite(height) else 0.0
    return None


def header_pointing(header: fits.Header) -> tuple[float, float] | None:
    """Telescope pointing (RA, Dec degrees) from OBJCTRA (hours) / OBJCTDEC."""
    if "OBJCTRA" not in header or "OBJCTDEC" not in header:
        return None
    try:
        ra = float(Angle(str(header["OBJCTRA"]).strip(), unit=u.hourangle).deg)
        dec = float(Angle(str(header["OBJCTDEC"]).strip(), unit=u.deg).deg)
    except (TypeError, ValueError):
        return None
    if not np.isfinite([ra, dec]).all() or abs(dec) > 90:
        return None
    return ra % 360.0, dec


def pixel_sky_position(header: fits.Header, x: float, y: float) -> tuple[float, float] | None:
    """ICRS (RA, Dec) degrees of a 0-based pixel through the header WCS."""
    if not header_has_wcs(header):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        ra, dec = WCS(header).celestial.pixel_to_world_values(x, y)
    if not np.isfinite([ra, dec]).all():
        return None
    return float(ra) % 360.0, float(dec)


@contextmanager
def _offline_earth_orientation():
    """Use bundled IERS tables; never download during photometry.

    Extrapolated UT1 and polar motion move the observatory by metres, i.e.
    microseconds of light travel time, far below exposure-timing errors.
    """
    with ExitStack() as stack:
        for name, value in (("auto_download", False), ("auto_max_age", None),
                            ("iers_degraded_accuracy", "ignore")):
            try:
                stack.enter_context(iers.conf.set_temp(name, value))
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore", AstropyWarning)
        yield


def _location(site: tuple[float, float, float] | None) -> EarthLocation:
    if site is None:
        return EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m)
    latitude, longitude, height = site
    return EarthLocation.from_geodetic(longitude * u.deg, latitude * u.deg, height * u.m)


def barycentric_julian_dates(
    jd_utc: np.ndarray,
    ra_deg: float,
    dec_deg: float,
    site: tuple[float, float, float] | None,
) -> np.ndarray:
    """BJD_TDB of UTC Julian dates for a target; without a site, the geocentre (<= 21 ms)."""
    jd_utc = np.atleast_1d(np.asarray(jd_utc, dtype=np.float64))
    with _offline_earth_orientation():
        times = Time(jd_utc, format="jd", scale="utc", location=_location(site))
        target = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")
        return np.asarray((times.tdb + times.light_travel_time(target, "barycentric")).jd, dtype=np.float64)


def computed_airmass(
    jd_utc: np.ndarray,
    ra_deg: float,
    dec_deg: float,
    site: tuple[float, float, float],
) -> np.ndarray:
    """Young (1994) airmass from the geometric zenith angle; NaN below the horizon."""
    jd_utc = np.atleast_1d(np.asarray(jd_utc, dtype=np.float64))
    with _offline_earth_orientation():
        times = Time(jd_utc, format="jd", scale="utc")
        horizontal = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs").transform_to(
            AltAz(obstime=times, location=_location(site))
        )
    altitude = np.asarray(horizontal.alt.deg, dtype=np.float64)
    cos_z = np.sin(np.deg2rad(altitude))
    airmass = (1.002432 * cos_z**2 + 0.148386 * cos_z + 0.0096467) / (
        cos_z**3 + 0.149864 * cos_z**2 + 0.0102963 * cos_z + 0.000303978
    )
    return np.where(altitude > 0, airmass, np.nan)


DARK_FLAT_PATTERN = re.compile(r"dark[\s_\-]*flats?|flats?[\s_\-]*darks?")
FOLDER_FRAME_TYPES = {
    "dark": "dark", "darks": "dark", "flat": "flat", "flats": "flat",
    "bias": "bias", "biases": "bias", "light": "light", "lights": "light", "science": "light",
}
DECLARED_FRAME_TYPES = (("bias", "bias"), ("zero", "bias"), ("dark", "dark"), ("flat", "flat"),
                        ("light", "light"), ("science", "light"), ("object", "light"))


def _folder_frame_type(folder: str) -> str | None:
    word = re.sub(r"[^a-z]", "", folder.lower())
    word = re.sub(r"(frames?|fields?)$", "", word)
    return FOLDER_FRAME_TYPES.get(word)


def infer_frame_type(path: Path, header: fits.Header) -> str:
    declared = str(
        header.get("IMAGETYP")
        or header.get("FRAME")
        or header.get("OBSTYPE")
        or ""
    ).lower()
    name = path.name.lower()
    folders = [part.lower() for part in path.parent.parts]
    # Dark flats first: several capture programs (APT among them) label them
    # "Flat Frame" and rely on the folder or file name to tell them apart.
    if any(DARK_FLAT_PATTERN.search(text) for text in (declared, name, *folders)):
        return "dark_flat"
    # The nearest organizing folder (Darks/, Flats/L/, Lights/) is the most
    # deliberate hint. Whole folder names are matched, never substrings of
    # the full path, so a run stored under e.g. "DarkSky/" stays correct.
    for folder in reversed(folders):
        kind = _folder_frame_type(folder)
        if kind:
            return kind
    for token, kind in DECLARED_FRAME_TYPES:
        if token in declared:
            return kind
    for token, kind in (("dark", "dark"), ("flat", "flat"), ("bias", "bias"), ("light", "light")):
        if token in name:
            return kind
    return "unclassified"


def discover_fits(root: Path, *, exclude_roots=(), exclude_generated=False,
                  include_archives: bool = True) -> list[FrameRecord]:
    """FITS frames under ``root``; with ``include_archives`` also the frames inside raw-frame tarballs.

    A frame in a tarball is listed as ``<archive>::<member>`` with its header
    read from the tarball; calibration extracts it when a run needs it.
    """
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    from .archives import is_archive
    excluded = [Path(p).resolve() for p in exclude_roots if p]
    files, archives = [], []
    for directory, subdirs, names in os.walk(root):
        folder = Path(directory)
        if any(folder.resolve().is_relative_to(p) for p in excluded) or (exclude_generated and any(n in names for n in ('calibration_manifest.json', 'calibration_inputs.json'))):
            subdirs[:] = []
            continue
        files.extend(folder/name for name in names if Path(name).suffix.lower() in FITS_SUFFIXES)
        if include_archives:
            archives.extend(folder / name for name in names if is_archive(name))
    files.sort(key=frame_sort_key)
    workers = min(16, max(4, (os.cpu_count() or 4) * 2))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(_stage_fits_file, files))
        archived = [record for group in executor.map(_archive_records, sorted(archives)) for record in group]
    if not archived:
        return records
    return sorted(records + archived, key=lambda record: frame_sort_key(Path(record.path)))


def _archive_records(archive: Path) -> list[FrameRecord]:
    """Records of the FITS frames inside a raw-frame tarball, classified by member path and header."""
    from .archives import archive_frame_headers, member_path
    archive = archive.resolve()
    records = []
    for member, header in archive_frame_headers(archive):
        path = member_path(archive, member)
        if header is None:
            records.append(FrameRecord(path=path, frame_type="invalid"))
            continue
        # Folder names inside the tarball (Lights/, Darks/...) classify the frame like on disk.
        records.append(_record_from_header(path, archive.parent.joinpath(*member.split("/")), header))
    return records


def _record_from_header(path: str, location: Path, header: fits.Header) -> FrameRecord:
    naxis1, naxis2 = int(header.get("NAXIS1", 0) or 0), int(header.get("NAXIS2", 0) or 0)
    return FrameRecord(
        path=path,
        frame_type=infer_frame_type(location, header),
        exposure=float(header.get('EXPTIME', header.get('EXPOSURE'))) if ('EXPTIME' in header or 'EXPOSURE' in header) else None,
        filter_name=str(header["FILTER"]) if "FILTER" in header else None,
        date_obs=str(header["DATE-OBS"]) if "DATE-OBS" in header else None,
        shape=(naxis2, naxis1) if naxis1 > 0 and naxis2 > 0 else None,
        has_wcs=header_has_wcs_hint(header),
    )


def _stage_fits_file(path: Path) -> FrameRecord:
    """Use organized observing-run paths immediately; inspect ambiguous files."""
    return _inspect_fits_header(path)


def _inspect_fits_header(path: Path) -> FrameRecord:
    """Read manifest metadata without materializing the FITS pixel array."""
    resolved = str(path.resolve())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", VerifyWarning)
            warnings.simplefilter("ignore", AstropyUserWarning)
            with fits.open(
                path,
                memmap=True,
                lazy_load_hdus=True,
                do_not_scale_image_data=True,
            ) as hdul:
                primary_header = hdul[0].header
                image_header = next(
                    (
                        hdu.header
                        for hdu in hdul
                        if int(hdu.header.get("NAXIS", 0)) == 2
                        and int(hdu.header.get("NAXIS1", 0)) > 0
                        and int(hdu.header.get("NAXIS2", 0)) > 0
                    ),
                    None,
                )
                if image_header is None:
                    raise ValueError(f"No 2D image HDU found in {path}")
                header = primary_header.copy()
                header.extend(image_header, update=True)
                return FrameRecord(
                    path=resolved,
                    frame_type=infer_frame_type(path, header),
                    exposure=float(header.get('EXPTIME', header.get('EXPOSURE'))) if ('EXPTIME' in header or 'EXPOSURE' in header) else None,
                    filter_name=str(header["FILTER"]) if "FILTER" in header else None,
                    date_obs=str(header["DATE-OBS"]) if "DATE-OBS" in header else None,
                    shape=(int(image_header["NAXIS2"]), int(image_header["NAXIS1"])),
                    has_wcs=header_has_wcs_hint(header),
                )
    except Exception:
        return FrameRecord(path=resolved, frame_type="invalid")
