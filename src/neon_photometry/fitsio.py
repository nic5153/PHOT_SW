from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import warnings

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from astropy.time import Time
from astropy.utils.exceptions import AstropyUserWarning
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


def read_fits(path: Path) -> tuple[np.ndarray, fits.Header]:
    # Camera software occasionally writes repairable FITS cards. Astropy still
    # validates the file; these notices do not need to flood the workstation log.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None and np.asarray(hdu.data).ndim == 2:
                    return np.asarray(hdu.data, dtype=np.float32), hdu.header.copy()
    raise ValueError(f"No 2D image HDU found in {path}")


def write_fits(
    path: Path, data: np.ndarray, header: fits.Header | dict[str, object]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=fits.Header(header)).writeto(
        path, overwrite=True
    )


def header_has_wcs(header: fits.Header) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
        return bool(wcs.has_celestial)
    except Exception:
        return False


def header_has_wcs_hint(header: fits.Header) -> bool:
    """Fast staging check for celestial WCS without constructing an Astropy WCS."""
    ctype1 = str(header.get("CTYPE1", "")).upper()
    ctype2 = str(header.get("CTYPE2", "")).upper()
    return (
        ("RA" in ctype1 and "DEC" in ctype2)
        or ("DEC" in ctype1 and "RA" in ctype2)
    ) and "CRPIX1" in header and "CRPIX2" in header


def observation_jd(header: fits.Header) -> float | None:
    for key in ("BJD_TDB", "BJD", "JD"):
        if key in header:
            return float(header[key])
    if "MJD-OBS" in header:
        return float(header["MJD-OBS"]) + 2400000.5
    if "DATE-OBS" in header:
        try:
            return float(Time(header["DATE-OBS"], format="isot", scale="utc").jd)
        except ValueError:
            return None
    return None


def infer_frame_type(path: Path, header: fits.Header) -> str:
    declared = str(
        header.get("IMAGETYP")
        or header.get("FRAME")
        or header.get("OBSTYPE")
        or ""
    ).lower()
    # Include the full path so common observing-run layouts such as
    # Darks/, Flats/L/, and Lights/ classify correctly even when camera
    # filenames are opaque sequence numbers.
    combined = f"{declared} {path.as_posix().lower()}"
    if "dark" in combined:
        return "dark"
    if "flat" in combined:
        return "flat"
    if "bias" in combined:
        return "bias"
    if any(token in combined for token in ("light", "science", "object")):
        return "light"
    return "unclassified"


def discover_fits(root: Path) -> list[FrameRecord]:
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    files = sorted([
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in FITS_SUFFIXES
    ], key=frame_sort_key)
    workers = min(16, max(4, (os.cpu_count() or 4) * 2))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_stage_fits_file, files))


def _stage_fits_file(path: Path) -> FrameRecord:
    """Use organized observing-run paths immediately; inspect ambiguous files."""
    frame_type = infer_frame_type(path, fits.Header())
    if frame_type != "unclassified":
        return FrameRecord(path=str(path.resolve()), frame_type=frame_type)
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
                    exposure=float(header["EXPTIME"]) if "EXPTIME" in header else None,
                    filter_name=str(header["FILTER"]) if "FILTER" in header else None,
                    date_obs=str(header["DATE-OBS"]) if "DATE-OBS" in header else None,
                    shape=(int(image_header["NAXIS2"]), int(image_header["NAXIS1"])),
                    has_wcs=header_has_wcs_hint(header),
                )
    except Exception:
        return FrameRecord(path=resolved, frame_type="invalid")
