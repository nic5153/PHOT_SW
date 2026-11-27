from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
import re
import time
import warnings

import numpy as np
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from astropy.time import Time
import astropy.units as u

from .fitsio import read_fits
from .native import native_core


Log = Callable[[str], None]
VERBOSE_PREFIX = "  [verbose] "

# Version 2 masters (MASTVER card) are a winsorized sigma-clipped mean
# combined in row blocks. Version 1 had no card and was a full-frame median,
# which posterizes data quantized in coarse ADU steps and is noisier.
MASTER_CALIBRATION_VERSION = 2
MASTER_COMBINE = "WSCMEAN"
# On 21 real darks quantized in 16-ADU steps, 3-sigma clipping raised the
# master noise ~6% above a plain mean (it rejects genuine quantized samples);
# 5 sigma matched the mean and still removed cosmic rays.
MASTER_CLIP_SIGMA = 5.0
# 3: flats are combined with the sigma-clipped mean and fall back to a master
# bias when no dark flat or matching dark exists.
FLAT_CALIBRATION_VERSION = 3
COMBINE_MEMORY_MB = 256
# Peak working arrays per cube element in sigma_clipped_mean.
COMBINE_WORK_ARRAYS = 6
# 2: hot threshold in units of the darks' single-frame temporal noise.
BAD_PIXEL_MASK_VERSION = 2
BAD_PIXEL_MASK_NAME = "bad_pixel_mask.fits"
BAD_PIXEL_HOT = 1
BAD_PIXEL_LOW_RESPONSE = 2
BAD_PIXEL_HIGH_RESPONSE = 4
# Hot = dark excess above 25x the single-frame temporal noise of the darks
# (DARKNOIS). On the 21 IC5146 darks (noise ~17 ADU) that flags ~0.02% of
# pixels; a fixed ADU floor would depend on how the camera scales its data.
HOT_PIXEL_SIGMA = 25.0
# Fallback without DARKNOIS: multiples of the master dark's spatial noise.
HOT_PIXEL_SPATIAL_SIGMA = 10.0
HOT_PIXEL_MIN_ADU = 0.0
FLAT_LOW_RESPONSE = 0.5
FLAT_HIGH_RESPONSE = 1.5
BAD_PIXEL_TILE = 32
# Dark current roughly doubles every ~6 C for cooled CMOS sensors.
DARK_DOUBLING_C = 6.0


def _quiet(_message: str) -> None:
    return None


def verbose_logger(log: Log, enabled: bool) -> Log:
    """Return a detail logger that is silent unless verbose mode is on.

    Detail lines are indented and prefixed so the UI's stage tracker, which
    looks for lines beginning with "Stage ", ignores them.
    """
    if not enabled:
        return _quiet
    return lambda message: log(f"{VERBOSE_PREFIX}{time.strftime('%H:%M:%S')} {message}")


def image_stats(data: np.ndarray) -> str:
    sample = np.asarray(data[::4, ::4], dtype=np.float64)
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return "no finite pixels"
    median = float(np.median(finite))
    noise = float(1.4826 * np.median(np.abs(finite - median)))
    return (f"median {median:.4g}, robust noise {noise:.3g}, "
            f"min {float(finite.min()):.4g}, max {float(finite.max()):.4g}")


def _header_summary(header: fits.Header) -> str:
    parts = []
    for key, label in (("EXPTIME", "exp"), ("GAIN", "gain"), ("OFFSET", "offset"),
                       ("CCD-TEMP", "temp"), ("FILTER", "filter"), ("DATE-OBS", "date")):
        value = header.get(key, header.get("EXPOSURE") if key == "EXPTIME" else None)
        if value is not None:
            parts.append(f"{label}={value}")
    return " ".join(parts)


def observing_night(header: fits.Header | None) -> str | None:
    """Calendar date at local noon before the exposure (noon-to-noon nights).

    Uses SITELONG/LONG-OBS when present to estimate local solar time; without
    a longitude, UTC-12h keeps evening and morning exposures together for
    most sites.
    """
    if header is None or not header.get("DATE-OBS"):
        return None
    try:
        start = Time(str(header["DATE-OBS"]), scale="utc").to_datetime()
    except (ValueError, TypeError):
        return None
    offset_hours = 0.0
    for key in ("SITELONG", "LONG-OBS", "OBSGEO-L"):
        if key in header:
            try:
                offset_hours = float(Angle(str(header[key]).strip(), unit=u.deg).wrap_at(180 * u.deg).deg) / 15.0
                break
            except (ValueError, TypeError):
                continue
    return (start + timedelta(hours=offset_hours - 12.0)).date().isoformat()


@dataclass(frozen=True)
class _FitsImageLayout:
    path: Path
    shape: tuple[int, int]
    dtype: np.dtype
    data_offset: int
    scale: float
    zero: float


def _fits_image_layout(path: Path) -> _FitsImageLayout:
    """Locate one FITS image's raw pixel bytes for row-block streaming."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
            for hdu in hdul:
                if hdu.data is None or np.asarray(hdu.data).ndim != 2:
                    continue
                if isinstance(hdu, fits.CompImageHDU):
                    raise ValueError(f"Compressed FITS cannot be streamed by rows: {path}")
                return _FitsImageLayout(
                    path=path,
                    shape=tuple(np.asarray(hdu.data).shape),
                    dtype=np.asarray(hdu.data).dtype,
                    data_offset=int(hdu._data_offset),
                    scale=float(hdu.header.get("BSCALE", 1.0)),
                    zero=float(hdu.header.get("BZERO", 0.0)),
                )
    raise ValueError(f"No 2D image HDU found in {path}")


def _read_fits_rows(
    stream: object,
    layout: _FitsImageLayout,
    y0: int,
    y1: int,
) -> np.ndarray:
    height, width = layout.shape
    if not (0 <= y0 <= y1 <= height):
        raise ValueError(f"Invalid FITS row range for {layout.path}: {y0}:{y1}")
    count = (y1 - y0) * width
    stream.seek(layout.data_offset + y0 * width * layout.dtype.itemsize)
    rows = np.fromfile(stream, dtype=layout.dtype, count=count)
    if rows.size != count:
        raise ValueError(f"Could not read FITS row block: {layout.path}")
    rows = rows.reshape(y1 - y0, width)
    if layout.scale != 1.0 or layout.zero != 0.0:
        rows = rows * layout.scale + layout.zero
    return np.asarray(rows, dtype=np.float32)


class _RowReader:
    """Read float32 row blocks of one FITS image without loading it whole."""

    def __init__(self, path: Path, stack: ExitStack) -> None:
        self.path = Path(path)
        try:
            self.layout: _FitsImageLayout | None = _fits_image_layout(self.path)
        except ValueError as exc:
            if "Compressed" not in str(exc):
                raise
            self.layout = None
            self.data = read_fits(self.path)[0]
            self.shape = tuple(self.data.shape)
        else:
            self.shape = self.layout.shape
            self.stream = stack.enter_context(self.path.open("rb"))

    def rows(self, y0: int, y1: int) -> np.ndarray:
        if self.layout is None:
            return self.data[y0:y1]
        return _read_fits_rows(self.stream, self.layout, y0, y1)

    def sample(self, stride: int) -> np.ndarray:
        """Every stride-th pixel of every stride-th row."""
        if stride <= 1:
            return self.rows(0, self.shape[0])
        return np.stack([self.rows(y, y + 1)[0, ::stride] for y in range(0, self.shape[0], stride)])


def _sample_stride(shape: tuple[int, ...]) -> int:
    return 4 if shape[0] * shape[1] >= 1_000_000 else 1


def _median_of_valid(cube: np.ndarray, valid: np.ndarray, samples: np.ndarray) -> np.ndarray:
    if valid.all():
        return np.median(cube, axis=0)
    ordered = np.sort(cube, axis=0)  # NaN sorts last
    low = np.maximum(samples - 1, 0)[None] // 2
    high = samples[None] // 2
    return 0.5 * (np.take_along_axis(ordered, low, 0)[0] + np.take_along_axis(ordered, high, 0)[0])


def sigma_clipped_mean(
    cube: np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    low: float = MASTER_CLIP_SIGMA,
    high: float = MASTER_CLIP_SIGMA,
    iterations: int = 3,
    stats: dict | None = None,
) -> tuple[np.ndarray, int]:
    """Weighted winsorized sigma-clipped mean along axis 0; NaN marks no data.

    The clip scale is a per-pixel winsorized standard deviation (values beyond
    1.5 sigma are pulled in, then corrected by 1.134), floored at the block's
    median scale so pixels whose few quantized samples happen to agree are not
    clipped on a near-zero sigma. Pixels with fewer than three samples fall
    back to a weighted mean. Returns the image and the rejected sample count;
    ``stats["sigma_median"]`` receives that median per-pixel scale, the
    typical single-frame temporal noise.
    """
    cube = np.asarray(cube, dtype=np.float32)
    frame_shape = (cube.shape[0],) + (1,) * (cube.ndim - 1)
    weight = (np.ones(frame_shape, dtype=np.float32) if weights is None
              else np.asarray(weights, dtype=np.float32).reshape(frame_shape))
    valid = np.isfinite(cube)
    samples = valid.sum(axis=0)
    data = np.where(valid, cube, np.float32(0.0))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.full(samples.shape, np.nan, dtype=np.float32)
        keep = valid
        if cube.shape[0] >= 3:
            center = _median_of_valid(cube, valid, samples).astype(np.float32)
            mask = valid.astype(np.float32)
            count = np.maximum(samples, 1).astype(np.float32)
            dof = np.maximum(samples - 1, 1).astype(np.float32)
            work = data - center
            work *= mask
            np.square(work, out=work)
            sigma = np.sqrt(work.sum(axis=0) / dof)
            for _ in range(iterations):
                np.clip(data, center - 1.5 * sigma, center + 1.5 * sigma, out=work)
                work *= mask
                center = work.sum(axis=0) / count
                work -= center
                work *= mask
                np.square(work, out=work)
                sigma = 1.134 * np.sqrt(work.sum(axis=0) / dof)
            del work, mask
            clipped = samples >= 3
            floor = float(np.median(sigma[clipped])) if clipped.any() else 0.0
            if stats is not None and clipped.any() and np.isfinite(floor):
                stats["sigma_median"] = floor
            sigma = np.maximum(sigma, floor if np.isfinite(floor) else 0.0)
            keep = valid & (data >= center - low * sigma) & (data <= center + high * sigma)
            keep |= valid & ~clipped
        weighted = keep * weight
        total = weighted.sum(axis=0)
        weighted *= data
        result = weighted.sum(axis=0) / np.where(total > 0, total, 1.0)
        result = np.where(total > 0, result, center).astype(np.float32)
    result[samples == 0] = np.nan
    return result, int(samples.sum() - keep.sum())


def combine_frames(
    paths: Sequence[Path],
    label: str,
    log: Log,
    detail: Log = _quiet,
    *,
    prepare: Callable[[int, np.ndarray, int], np.ndarray] | None = None,
    low: float = MASTER_CLIP_SIGMA,
    high: float = MASTER_CLIP_SIGMA,
    target_memory_mb: int = COMBINE_MEMORY_MB,
    stats: dict | None = None,
) -> np.ndarray:
    """Sigma-clipped mean of FITS frames, streamed in row blocks.

    ``prepare(index, rows, y0)`` may transform each frame's rows (subtract a
    dark flat and normalize, for example) before combining. Peak memory stays
    near ``target_memory_mb`` whatever the frame count; a full np.stack of 50
    3840x2160 flats needed several GB. ``stats["temporal_noise"]`` receives
    the typical single-frame per-pixel noise when there are 3+ frames.
    """
    if not paths:
        raise ValueError(f"At least one {label} frame is required")
    with ExitStack() as stack:
        readers = [_RowReader(Path(path), stack) for path in paths]
        shape = readers[0].shape
        for reader in readers[1:]:
            if reader.shape != shape:
                raise ValueError(f"{label.title()} frame shape mismatch: {reader.path}")
        if detail is not _quiet:
            for reader in readers:
                detail(f"{label} input {reader.path.name}: {_header_summary(fits.getheader(reader.path))}; "
                       f"{image_stats(reader.sample(4 * _sample_stride(shape)))} (sparse sample)")
        height, width = shape
        bytes_per_row = max(len(readers) * width * 4 * COMBINE_WORK_ARRAYS, 1)
        chunk_rows = max(1, min(height, target_memory_mb * 1024 * 1024 // bytes_per_row))
        master = np.empty(shape, dtype=np.float32)
        rejected = 0
        block_sigmas = []
        for y0 in range(0, height, chunk_rows):
            y1 = min(height, y0 + chunk_rows)
            cube = np.empty((len(readers), y1 - y0, width), dtype=np.float32)
            for index, reader in enumerate(readers):
                rows = reader.rows(y0, y1)
                cube[index] = prepare(index, rows, y0) if prepare is not None else rows
            block_stats: dict = {}
            master[y0:y1], block_rejected = sigma_clipped_mean(cube, low=low, high=high, stats=block_stats)
            rejected += block_rejected
            if "sigma_median" in block_stats:
                block_sigmas.append(block_stats["sigma_median"])
    noise = float(np.median(block_sigmas)) if block_sigmas else None
    if stats is not None and noise is not None:
        stats["temporal_noise"] = noise
    log(f"Stacking {len(readers)} {label} frame(s) with sigma-clipped mean "
        f"({low:g}/{high:g} sigma; {rejected / max(len(readers) * height * width, 1):.3%} of samples rejected"
        + (f"; typical single-frame noise {noise:.4g})" if noise is not None else ")"))
    return master


def _exposure(header: fits.Header) -> float | None:
    value = header.get("EXPTIME", header.get("EXPOSURE"))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def _temperature(header: fits.Header) -> float | None:
    try:
        value = float(header["CCD-TEMP"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _master_cards(headers: Sequence[fits.Header], imagetyp: str) -> dict[str, object]:
    """Provenance and camera settings for a master, so a reused master can be matched."""
    cards: dict[str, object] = {
        "IMAGETYP": imagetyp, "NCOMBINE": len(headers), "MASTVER": MASTER_CALIBRATION_VERSION,
        "MASTCMB": MASTER_COMBINE, "MASTSIG": MASTER_CLIP_SIGMA,
    }
    exposures = [value for value in (_exposure(h) for h in headers) if value is not None]
    temperatures = [value for value in (_temperature(h) for h in headers) if value is not None]
    if exposures:
        cards["EXPTIME"] = float(np.median(exposures))
    if temperatures:
        cards["CCD-TEMP"] = float(np.median(temperatures))
    for key in ("GAIN", "OFFSET", "XBINNING", "YBINNING", *_MODE_KEYS, MODE_SOURCE_CARD):
        value = next((h[key] for h in headers if key in h), None)
        if value is not None:
            cards[key] = value
    return cards


# ------------------------------------------------------------ camera modes ---
# A frame's camera mode is what sets its pedestal, dark current and ADU scale
# apart from exposure and temperature: gain, offset, binning, image size and,
# where a card records them, the camera, readout mode and conversion-gain mode
# (HCG/LCG/HDR on Sony IMX585-class sensors). Darks and biases are matched
# to lights only within one mode.
_SETTING_KEYS = ("GAIN", "OFFSET", "XBINNING", "YBINNING", "NAXIS1", "NAXIS2")
# The frame's mode label (HCG/LCG/HDR) and where it came from, set by with_frame_mode.
MODE_LABEL_CARD = "NEONMODE"
MODE_SOURCE_CARD = "NEONMSRC"
_MODE_KEYS = ("INSTRUME", "READOUTM", "READMODE", "HCG", "HDR", MODE_LABEL_CARD)
MODE_LABELS = ("HCG", "LCG", "HDR")
MODE_SOURCES = {"folder": "folder name", "header": "header"}
_TRUE_WORDS, _FALSE_WORDS = {"T", "TRUE", "1", "ON", "YES", "Y"}, {"F", "FALSE", "0", "OFF", "NO", "N"}


def folder_camera_mode(path: Path | str) -> str | None:
    """HCG, LCG or HDR when a folder on the frame's path has exactly that name (any case; the nearest wins).

    The folder may sit at any depth: Lights/HCG/R/2s/x.fit and Lights/R/HCG/x.fit
    are both HCG. Only whole folder names count, never the file name or part
    of a folder name ('HCG_test', 'M31-HDR').
    """
    for part in reversed(Path(path).parent.parts):
        name = part.strip().upper()
        if name in MODE_LABELS:
            return name
    return None


def _card_flag(value: object) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    text = str(value).strip().upper()
    return True if text in _TRUE_WORDS else False if text in _FALSE_WORDS else None


def header_camera_mode(header: fits.Header) -> tuple[str, str] | None:
    """(HCG/LCG/HDR, the card that says so) when a header card names the conversion-gain mode.

    A READOUTM/READMODE value naming HCG, LCG or HDR (or high/low conversion
    gain), an HCG card (true: HCG, false: LCG) or a true HDR card. 'Default',
    which ToupTek's ASCOM driver writes whichever conversion gain is set in its
    own settings dialog, names nothing.
    """
    for key in ("READOUTM", "READMODE"):
        if key not in header:
            continue
        words = {word for word in re.split(r"[^A-Z0-9]+", str(header[key]).upper()) if word}
        named = sorted(words & set(MODE_LABELS))
        if len(named) == 1:
            return named[0], f"{key}={str(header[key]).strip()!r}"
        if "CONVERSION" in words and ("HIGH" in words) != ("LOW" in words):
            return ("HCG" if "HIGH" in words else "LCG"), f"{key}={str(header[key]).strip()!r}"
    if "HCG" in header and _card_flag(header["HCG"]) is not None:
        return ("HCG" if _card_flag(header["HCG"]) else "LCG"), f"HCG={header['HCG']}"
    if "HDR" in header and _card_flag(header["HDR"]):
        return "HDR", f"HDR={header['HDR']}"
    return None


def with_frame_mode(header: fits.Header, path: Path | str | None) -> fits.Header:
    """The header plus the frame's mode label: NEONMODE (HCG/LCG/HDR) and NEONMSRC (its source).

    A folder on the path named HCG, LCG or HDR (folder_camera_mode) comes
    first, then a header card naming the mode (header_camera_mode). A folder
    that disagrees with the header stops calibration. A frame with neither is
    returned unchanged and matched on its other settings, as before.
    """
    if path is None or MODE_LABEL_CARD in header:
        return header
    folder, recorded = folder_camera_mode(path), header_camera_mode(header)
    if folder and recorded and folder != recorded[0]:
        raise ValueError(f"{Path(path).name} is in a folder named {folder}, but its header records {recorded[0]} "
                         f"({recorded[1]}). Move the frame to the folder of its mode, or check the capture settings; "
                         "calibration does not guess which is right.")
    if folder:
        label, source = folder, "folder"
    elif recorded:
        label, source = recorded[0], "header"
    else:
        return header
    header = header.copy()
    header[MODE_LABEL_CARD] = (label, "camera mode HCG/LCG/HDR")
    header[MODE_SOURCE_CARD] = (source, "camera mode from a folder name or header card")
    return header


def frame_header(path: Path | str) -> fits.Header:
    """Primary header of a frame with its camera-mode label (with_frame_mode)."""
    return with_frame_mode(fits.getheader(path), path)


def _mode_value(key: str, value: object) -> str:
    if key in _SETTING_KEYS:
        try:
            number = float(value)  # GAIN='100' (a string) and GAIN=100 are one gain
        except (TypeError, ValueError):
            pass
        else:
            if np.isfinite(number):
                return f"{number:.6g}"
    return str(value).strip().upper()


@dataclass(frozen=True)
class CameraMode:
    """The camera-mode cards a frame records, normalized (see camera_mode).

    ``shown`` keeps the values as written, for labels; it takes no part in
    comparisons.
    """
    cards: tuple[tuple[str, str], ...] = ()
    shown: tuple[tuple[str, str], ...] = field(default=(), compare=False, hash=False, repr=False)

    def value(self, key: str) -> str | None:
        return dict(self.cards).get(key)

    @property
    def mode_label(self) -> str | None:
        """HCG/LCG/HDR from a mode folder or header card (with_frame_mode), if known."""
        return self.value(MODE_LABEL_CARD)

    def without(self, keys: Sequence[str]) -> "CameraMode":
        return CameraMode(tuple(item for item in self.cards if item[0] not in keys),
                          tuple(item for item in self.shown if item[0] not in keys))

    def differing_keys(self, other: "CameraMode", ignore: Sequence[str] = ()) -> list[str]:
        """Cards both modes record with different values."""
        mine, theirs = dict(self.cards), dict(other.cards)
        return [key for key in (*_SETTING_KEYS, *_MODE_KEYS)
                if key not in ignore and key in mine and key in theirs and mine[key] != theirs[key]]

    def differences(self, other: "CameraMode", ignore: Sequence[str] = ()) -> list[str]:
        """Cards both modes record with different values, as 'KEY a vs b'."""
        return [f"{key} {self.value(key)} vs {other.value(key)}" for key in self.differing_keys(other, ignore)]

    def compatible(self, other: "CameraMode", ignore: Sequence[str] = ()) -> bool:
        """No card that both record differs; a card only one side records cannot tell them apart."""
        return not self.differences(other, ignore)

    def label(self) -> str:
        values = {**dict(self.cards), **dict(self.shown)}
        parts = []
        for key, name in (("GAIN", "gain"), ("OFFSET", "offset")):
            if key in values:
                parts.append(f"{name} {values[key]}")
        if "XBINNING" in values or "YBINNING" in values:
            parts.append(f"bin {values.get('XBINNING', '?')}x{values.get('YBINNING', '?')}")
        if "NAXIS1" in values or "NAXIS2" in values:
            parts.append(f"{values.get('NAXIS1', '?')}x{values.get('NAXIS2', '?')} px")
        for key in ("READOUTM", "READMODE", "HCG", "HDR", "INSTRUME"):
            if key in values:
                parts.append(f"{key} {values[key]}")
        if MODE_LABEL_CARD in values:
            parts.append(str(values[MODE_LABEL_CARD]))
        return ", ".join(parts) or "no recorded camera settings"


def camera_mode(header: fits.Header) -> CameraMode:
    """Gain, offset, binning, image size and recorded readout/conversion-gain mode of a frame.

    Read the header with frame_header (or with_frame_mode) to include the
    HCG/LCG/HDR label from a mode folder or header card.
    """
    keys = [key for key in (*_SETTING_KEYS, *_MODE_KEYS) if key in header and header[key] is not None]
    shown = []
    for key in keys:
        if key not in _MODE_KEYS:
            continue
        text = str(header[key]).strip()
        source = MODE_SOURCES.get(str(header.get(MODE_SOURCE_CARD, "")).strip())
        shown.append((key, f"{text} (from {source})" if key == MODE_LABEL_CARD and source else text))
    return CameraMode(tuple((key, _mode_value(key, header[key])) for key in keys), tuple(shown))


def match_camera_mode(mode: CameraMode, candidates: Sequence[CameraMode],
                      ignore: Sequence[str] = ()) -> list[CameraMode]:
    """The candidate modes a frame in ``mode`` may be calibrated with.

    Those compatible with it; when several are, the one identical to it (or,
    failing that, identical apart from the ``ignore`` cards). More than one
    result means the frame's own cards cannot tell the candidates apart.
    """
    compatible = [candidate for candidate in candidates if mode.compatible(candidate, ignore)]
    if len(compatible) > 1:
        for same in ([candidate for candidate in compatible if candidate == mode],
                     [candidate for candidate in compatible if candidate.without(ignore) == mode.without(ignore)]):
            if len(same) == 1:
                return same
    return compatible


def group_by_mode(items: Sequence[tuple[object, fits.Header]]) -> list[tuple[CameraMode, list[object]]]:
    """Items grouped by the camera mode of their header, in first-seen order.

    When no two groups disagree on a card value (they differ at most in which
    cards they record), they are one mode, merged as before modes were kept
    apart. Otherwise each distinct mode is its own group.
    """
    groups: dict[CameraMode, list[object]] = {}
    for item, header in items:
        groups.setdefault(camera_mode(header), []).append(item)
    modes = list(groups)
    if len(modes) > 1 and all(first.compatible(second) for index, first in enumerate(modes) for second in modes[index + 1:]):
        merged: dict[str, str] = {}
        shown: dict[str, str] = {}
        for mode in modes:
            merged.update(mode.cards)
            shown.update(mode.shown)
        order = {key: index for index, key in enumerate((*_SETTING_KEYS, *_MODE_KEYS))}
        union = CameraMode(tuple(sorted(merged.items(), key=lambda item: order[item[0]])),
                           tuple(sorted(shown.items(), key=lambda item: order[item[0]])))
        return [(union, [item for mode in modes for item in groups[mode]])]
    return list(groups.items())


def _mode_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-")[:20]


def mode_tags(modes: Sequence[CameraMode]) -> dict[CameraMode, str]:
    """Short file-name tags naming what tells each mode apart from the others ('' for a single mode)."""
    unique = list(dict.fromkeys(modes))
    if len(unique) <= 1:
        return {mode: "" for mode in unique}
    differing = {key for key in (*_SETTING_KEYS, *_MODE_KEYS) if len({mode.value(key) for mode in unique}) > 1}
    tags: dict[CameraMode, str] = {}
    for mode in unique:
        parts: list[str] = []
        for key in (MODE_LABEL_CARD, "HCG", "HDR", "READOUTM", "READMODE", "GAIN", "OFFSET",
                    "XBINNING", "NAXIS1", "INSTRUME"):
            pair = {"XBINNING": ("XBINNING", "YBINNING"), "NAXIS1": ("NAXIS1", "NAXIS2")}.get(key, (key,))
            if not differing.intersection(pair):
                continue
            values = [mode.value(name) for name in pair]
            if key in ("XBINNING", "NAXIS1"):
                part = ("bin" if key == "XBINNING" else "") + "x".join(value or "na" for value in values)
            elif values[0] is None:
                part = f"no{key.lower()}"
            elif key in ("GAIN", "OFFSET", "HCG", "HDR"):
                part = f"{key.lower()}{_mode_slug(values[0])}"
            else:
                part = _mode_slug(values[0]) or key.lower()
            if part not in parts:
                parts.append(part)
        tag = "_".join(parts) or "mode"
        candidate, counter = tag, 2
        while candidate in tags.values():
            candidate, counter = f"{tag}-{counter}", counter + 1
        tags[mode] = candidate
    return tags


def _settings_match(first: fits.Header, second: fits.Header) -> bool:
    """Same gain, offset, binning, size and readout/conversion-gain mode where both record them."""
    return camera_mode(first).compatible(camera_mode(second))


def bias_matches(frame: fits.Header, bias: fits.Header) -> bool:
    """A bias fits a frame with the same gain, offset (pedestal), binning and mode."""
    return _settings_match(frame, bias)


def _flat_dark_matches(flat: fits.Header, dark: fits.Header) -> bool:
    """Reuse a light dark for a flat only when their exposure/settings match.

    Missing exposure metadata cannot establish a match. A numeric exposure
    ratio must not be used to scale a dark that still contains its bias pedestal.
    """
    flat_time, dark_time = _exposure(flat), _exposure(dark)
    if flat_time is None or dark_time is None or not np.isclose(flat_time, dark_time, rtol=1e-4, atol=1e-6):
        return False
    if not _settings_match(dark, flat):
        return False
    if "CCD-TEMP" in flat and "CCD-TEMP" in dark:
        try:
            if not np.isclose(float(flat["CCD-TEMP"]), float(dark["CCD-TEMP"]), rtol=0, atol=1.0):
                return False
        except (TypeError, ValueError):
            return False
    return True


def create_master_dark(paths: Sequence[Path], log: Log, shape: tuple[int, int] | None = None,
                       detail: Log = _quiet, provenance: dict | None = None) -> np.ndarray:
    if provenance is not None:
        provenance.update(NEONSKIP=not bool(paths), MASTVER=MASTER_CALIBRATION_VERSION)
    if not paths:
        if shape is None:
            raise ValueError("Light image shape is required when skipping dark calibration")
        log("Dark correction SKIPPED: no darks selected")
        return np.zeros(shape, dtype=np.float32)
    headers = [frame_header(path) for path in paths]
    stats: dict = {}
    master = combine_frames(paths, "dark", log, detail, stats=stats)
    if provenance is not None:
        provenance.update(_master_cards(headers, "MASTER DARK"))
        if "temporal_noise" in stats:
            provenance["DARKNOIS"] = round(float(stats["temporal_noise"]), 4)
    sample = master[::4, ::4]
    median = float(np.median(sample))
    noise = float(1.4826 * np.median(np.abs(sample - median)))
    hot = int(np.sum(master > median + max(20 * noise, 50)))
    # Clusters of hot pixels can look exactly like faint stars in a stretched
    # master dark. They sit on fixed detector pixels, which is what dark
    # subtraction removes.
    detail(f"master dark: {image_stats(master)}; {hot} hot pixel(s) above median+max(20 sigma, 50 ADU)")
    return master


def create_master_bias(paths: Sequence[Path], log: Log, detail: Log = _quiet,
                       provenance: dict | None = None) -> np.ndarray:
    """Sigma-clipped mean of bias frames, which must share one camera mode (camera_mode)."""
    headers = [frame_header(path) for path in paths]
    for path, header in zip(paths[1:], headers[1:]):
        if not _settings_match(headers[0], header):
            differences = camera_mode(header).differences(camera_mode(headers[0]))
            raise ValueError(f"Bias frames mix camera settings: {Path(path).name} differs from {Path(paths[0]).name} "
                             f"in gain, offset, binning, size or readout mode ({'; '.join(differences)}). "
                             "Select one matching bias group.")
    master = combine_frames(paths, "bias", log, detail)
    if provenance is not None:
        provenance.update(_master_cards(headers, "MASTER BIAS"))
        provenance.pop("EXPTIME", None)
    detail(f"master bias: {image_stats(master)}; {_header_summary(headers[0])}")
    return master


def dark_scale_factor(dark: fits.Header, light: fits.Header,
                      doubling_c: float = DARK_DOUBLING_C) -> tuple[float, str]:
    """Thermal-signal ratio light/dark from exposure time and sensor temperature."""
    factor, parts = 1.0, []
    dark_time, light_time = _exposure(dark), _exposure(light)
    if dark_time and light_time and not np.isclose(dark_time, light_time, rtol=1e-4):
        factor *= light_time / dark_time
        parts.append(f"exposure {light_time:g}/{dark_time:g} s")
    dark_temp, light_temp = _temperature(dark), _temperature(light)
    if dark_temp is not None and light_temp is not None and abs(light_temp - dark_temp) >= 0.5:
        factor *= 2.0 ** ((light_temp - dark_temp) / doubling_c)
        parts.append(f"temperature {light_temp:+.1f} vs {dark_temp:+.1f} C (doubling {doubling_c:g} C)")
    return factor, ", ".join(parts)


def scale_master_dark(master_dark: np.ndarray, master_bias: np.ndarray, factor: float) -> np.ndarray:
    """Bias plus the dark's thermal signal scaled by ``factor``."""
    return (master_bias + (master_dark - master_bias) * np.float32(factor)).astype(np.float32)


# A dark group "saw light" when its signal above bias grows this many times
# faster than the cleanest group's (and by this much), with structure.
DARK_LEAK_RATE_RATIO = 4.0
DARK_LEAK_MIN_RATE = 1.0          # ADU per second above the cleanest group
DARK_LEAK_MIN_STRUCTURE = 5.0     # ADU, 2-98% range of the 64-px block map
DARK_LEAK_STRUCTURE_SIGMA = 20.0  # ... and this many times the block-map noise
DARK_LEAK_MAX_TEMP_DIFF = 2.0     # C: rates are compared only at nearly equal sensor temperature
_LEAK_BLOCK = 64


def dark_signal_structure(master_dark: np.ndarray, master_bias: np.ndarray) -> tuple[float, float, float]:
    """Median signal above bias, and the 2-98% range and noise of its 64-px block-median map (ADU)."""
    signal = np.asarray(master_dark, dtype=np.float32) - np.asarray(master_bias, dtype=np.float32)
    height, width = signal.shape
    rows, columns = height // _LEAK_BLOCK, width // _LEAK_BLOCK
    if rows < 2 or columns < 2:
        return float(np.median(signal)), 0.0, 0.0
    blocks = np.median(signal[:rows * _LEAK_BLOCK, :columns * _LEAK_BLOCK]
                       .reshape(rows, _LEAK_BLOCK, columns, _LEAK_BLOCK).swapaxes(1, 2)
                       .reshape(rows, columns, -1), axis=2)
    # Noise of a block median, from the pixel noise (neighbouring-pixel differences
    # are blind to smooth structure, whatever its scale against the blocks).
    differences = np.diff(signal[::4], axis=1)[:, ::2].ravel()
    pixel_sigma = 1.4826 * float(np.median(np.abs(differences - np.median(differences)))) / np.sqrt(2.0)
    noise = 1.2533 * pixel_sigma / _LEAK_BLOCK
    return float(np.median(blocks)), float(np.subtract(*np.percentile(blocks, [98, 2]))), noise


def remove_dark_light(master_dark: np.ndarray, master_bias: np.ndarray, thermal_level: float) -> np.ndarray:
    """The master dark without the light that leaked into it.

    The leaked light is smooth: its 64-px block medians above bias are
    interpolated to every pixel and replaced by a uniform thermal level. Hot
    pixels and the pixel-to-pixel pattern, which a dark is for, are kept at
    their own exposure (scaling a shorter dark up would multiply its noise).
    """
    from scipy.ndimage import map_coordinates
    dark = np.asarray(master_dark, dtype=np.float32)
    signal = dark - np.asarray(master_bias, dtype=np.float32)
    height, width = signal.shape
    rows, columns = max(height // _LEAK_BLOCK, 1), max(width // _LEAK_BLOCK, 1)
    blocks = np.median(signal[:rows * _LEAK_BLOCK, :columns * _LEAK_BLOCK]
                       .reshape(rows, _LEAK_BLOCK, columns, _LEAK_BLOCK).swapaxes(1, 2)
                       .reshape(rows, columns, -1), axis=2)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    smooth = map_coordinates(blocks.astype(np.float32), [(yy + 0.5) / _LEAK_BLOCK - 0.5, (xx + 0.5) / _LEAK_BLOCK - 0.5],
                             order=1, mode="nearest")
    return (dark - smooth + np.float32(thermal_level)).astype(np.float32)


def find_light_leaked_darks(groups: Sequence[tuple[float | None, np.ndarray, fits.Header]],
                            master_bias: np.ndarray) -> dict[int, dict[str, float]]:
    """Dark groups (exposure, master, header) that saw light, by index, with the clean group to rebuild them from.

    Thermal dark current builds at one rate whatever the exposure, and is
    nearly uniform across the sensor (hot pixels and edge glow aside). Light
    reaching the sensor while darks are taken (a cap that is not light-tight,
    a lit room, a gap at the filter wheel) adds signal at its own rate and in
    a lumpy, flat-field-like pattern; subtracting such a dark stamps a
    negative copy of that pattern on every light, which no background model
    removes afterwards. A group counts as leaked when its rate above bias is
    at least 4x, and 1 ADU/s more than, the cleanest group's at nearly the same
    temperature, and its signal has large-scale structure (at least 5 ADU and
    20x its noise). A uniform pedestal difference or amp glow fails one test
    or the other.
    """
    measured = []
    for exposure, master, header in groups:
        if not exposure or exposure <= 0 or master is None or master.shape != master_bias.shape:
            measured.append(None)
            continue
        level, structure, noise = dark_signal_structure(master, master_bias)
        temperature = header.get("CCD-TEMP") if header is not None else None
        measured.append({"exposure": float(exposure), "rate": level / float(exposure), "structure": structure,
                         "noise": noise, "temperature": float(temperature) if temperature is not None else None})
    usable = [index for index, item in enumerate(measured) if item is not None]
    if len(usable) < 2:
        return {}
    clean = min(usable, key=lambda index: measured[index]["rate"])
    base = measured[clean]
    leaked = {}
    for index in usable:
        item = measured[index]
        if index == clean:
            continue
        if (item["temperature"] is not None and base["temperature"] is not None
                and abs(item["temperature"] - base["temperature"]) > DARK_LEAK_MAX_TEMP_DIFF):
            continue
        faster = (item["rate"] >= DARK_LEAK_RATE_RATIO * max(base["rate"], 0.0)
                  and item["rate"] - base["rate"] >= DARK_LEAK_MIN_RATE)
        lumpy = (item["structure"] >= DARK_LEAK_MIN_STRUCTURE
                 and item["structure"] >= DARK_LEAK_STRUCTURE_SIGMA * max(item["noise"], 1e-6))
        if faster and lumpy:
            leaked[index] = {"exposure": item["exposure"], "rate": item["rate"], "structure": item["structure"],
                             "clean_index": clean, "clean_exposure": base["exposure"], "clean_rate": base["rate"]}
    return leaked


def _one_mode(header: fits.Header, path: Path, candidates: list[tuple[object, fits.Header]],
              what: str, ambiguous: list[str] | None = None) -> list[tuple[object, fits.Header]]:
    """Candidates (each compatible with the frame) if they share one camera mode.

    Candidates of two conflicting modes can both suit the frame only when the
    frame records neither a mode folder nor the card that tells them apart.
    Then none is used: with ``ambiguous`` the modes are noted there, otherwise
    the frame is refused.
    """
    groups = group_by_mode([(candidate, candidate[1]) for candidate in candidates])
    if len(groups) <= 1:
        return candidates
    modes = " | ".join(mode.mode_label or mode.label() for mode, _ in groups)
    if ambiguous is not None:
        ambiguous.append(f"{Path(path).name} ({what}: {modes})")
        return []
    raise ValueError(
        f"{Path(path).name} ({camera_mode(header).label()}) matches {what} of several camera modes "
        f"({'; '.join(mode.label() for mode, _ in groups)}): neither a mode folder nor its header tells them "
        f"apart. Put each mode's frames in a folder named {', '.join(MODE_LABELS[:-1])} or {MODE_LABELS[-1]} "
        "(e.g. Flats/HCG/, DarkFlats/HCG/), or select only the frames of the flat's own mode.")


def create_master_flat(
    paths: Sequence[Path], master_dark: np.ndarray, log: Log,
    *, dark_paths: Sequence[Path] = (), provenance: dict | None = None,
    dark_flat_paths: Sequence[Path] = (), masters_dir: Path | None = None,
    detail: Log = _quiet, master_bias: np.ndarray | None = None,
    bias_header: fits.Header | None = None, invalid_pixels: list | None = None,
    light_darks: Sequence[tuple[np.ndarray, Sequence[Path]]] | None = None,
    biases: Sequence[tuple[np.ndarray, fits.Header]] | None = None,
) -> np.ndarray:
    """Normalize flats individually; their exposure need not match the lights.

    The pedestal is removed with, in order of preference, a matching dark-flat
    group, the light master dark when its metadata matches the flat, or a
    master bias with the flat's gain and offset. Otherwise the explicit
    uncorrected-flat fallback is kept and logged. ``invalid_pixels``, when
    given, receives the mask of non-positive pixels that were reset to 1.

    Every match is within the flat's camera mode (camera_mode, including the
    readout mode and an HCG/LCG/HDR mode folder). ``light_darks`` (master,
    frames) and ``biases`` (master, header), one per camera mode, replace
    ``master_dark``/``dark_paths`` and ``master_bias``/``bias_header`` as the
    candidates. A flat that cannot tell two modes' dark flats apart is
    refused; with two modes' light darks or biases it uses neither, with a
    warning (the uncorrected-flat fallback).
    """
    if provenance is not None:
        provenance.update(FLATVER=FLAT_CALIBRATION_VERSION, FLATDCOR="NONE", FLATNORM="PERFRAME",
                          MASTVER=MASTER_CALIBRATION_VERSION, FLATCMB=MASTER_COMBINE)
    if not paths:
        log("Flat correction SKIPPED: no flats selected")
        return np.ones_like(master_dark)
    if biases is None:
        biases = [(master_bias, bias_header)] if master_bias is not None and bias_header is not None else []
    for bias, _ in biases:
        if bias.shape != master_dark.shape:
            raise ValueError("Master bias shape does not match the light frames")
    if light_darks is None:
        light_darks = [(master_dark, dark_paths)]
    dark_sets = [(master, [frame_header(p) for p in members]) for master, members in light_darks if members]
    dark_flat_headers = [(Path(p), frame_header(p)) for p in dark_flat_paths]
    matched_masters: dict[tuple[Path, ...], np.ndarray] = {}
    corrections: list[np.ndarray | None] = []
    levels: list[float] = []
    sources: list[str] = []
    ambiguous: list[str] = []
    stride = _sample_stride(master_dark.shape)
    for path in paths:
        path = Path(path)
        header = frame_header(path)
        with ExitStack() as stack:
            reader = _RowReader(path, stack)
            if reader.shape != master_dark.shape:
                raise ValueError(f"Flat frame shape mismatch: {path}")
            sample = reader.sample(stride)
        matching = tuple(p for p, h in _one_mode(header, path, [(p, h) for p, h in dark_flat_headers
                                                                if _flat_dark_matches(header, h)], "dark flats"))
        light_dark = [] if matching else _one_mode(
            header, path, [(master, hs[0]) for master, hs in dark_sets
                           if all(_flat_dark_matches(header, h) for h in hs)], "light darks", ambiguous)
        bias = [] if matching or light_dark else _one_mode(
            header, path, [(b, h) for b, h in biases if bias_matches(header, h)], "master biases", ambiguous)
        if dark_flat_paths and not matching:
            raise ValueError(f"No matching dark flat for {path.name} (exposure {_exposure(header)} s). "
                             "Dark flats must match each flat's exposure, image size and recorded gain, offset, binning, readout mode and temperature. "
                             "Provide the matching group, or disable dark flats explicitly.")
        if matching:
            if matching not in matched_masters:
                correction = combine_frames(matching, 'dark flat', log, detail)
                if correction.shape != master_dark.shape:
                    raise ValueError(f'Dark-flat image shape mismatch for {path.name}')
                matched_masters[matching] = correction
                if masters_dir is not None:
                    from .fitsio import write_fits
                    import hashlib
                    key = hashlib.sha256('\n'.join(str(p.resolve()) for p in matching).encode()).hexdigest()[:12]
                    h = frame_header(matching[0]).copy()
                    h.update(_master_cards([frame_header(p) for p in matching], 'MASTER DARK FLAT'))
                    write_fits(masters_dir / f'master_dark_flat_{key}.fits', correction, h)
            correction = matched_masters[matching]
            source, correction_label = "DARKFLAT", f"minus matched dark-flat group ({len(matching)} frame(s))"
        elif light_dark:
            correction = light_dark[0][0]
            source, correction_label = "LIGHTDARK", "minus light master dark (matching exposure/settings)"
        elif bias:
            correction = bias[0][0]
            source, correction_label = "BIAS", "minus master bias (no matching dark flat or dark; gain/offset match)"
        else:
            correction = None
            source, correction_label = "NONE", "NO dark/bias subtraction"
        if correction is not None:
            sample = sample - correction[::stride, ::stride]
        finite = sample[np.isfinite(sample) & (sample > 0)]
        if finite.size == 0:
            raise ValueError(f"Flat has no positive finite pixels after calibration: {path.name}")
        level = float(np.median(finite))
        detail(f"flat {path.name}: {_header_summary(header)}; {correction_label}; "
               f"normalized by median {level:.5g}")
        corrections.append(correction)
        levels.append(level)
        sources.append(source)

    def prepare(index: int, rows: np.ndarray, y0: int) -> np.ndarray:
        correction = corrections[index]
        if correction is not None:
            rows = rows - correction[y0:y0 + rows.shape[0]]
        return rows / np.float32(levels[index])

    flat = combine_frames(paths, "individually normalized flat", log, detail, prepare=prepare)
    corrected = sum(source != "NONE" for source in sources)
    if corrected:
        counts = {name: sources.count(name) for name in ("DARKFLAT", "LIGHTDARK", "BIAS")}
        log(f"Flat dark subtraction: {corrected}/{len(paths)} frame(s) corrected "
            f"(dark flats {counts['DARKFLAT']}, matching light darks {counts['LIGHTDARK']}, master bias {counts['BIAS']})")
    if corrected != len(paths):
        log(f"WARNING: {len(paths)-corrected}/{len(paths)} flat frame(s) normalized without dark/bias subtraction: "
            "no matching dark exposure/settings or bias available. Flat exposures may differ from lights; "
            "the light master dark was not subtracted or scaled for unmatched flats.")
    if ambiguous:
        shown = "; ".join(ambiguous[:3]) + (f"; and {len(ambiguous) - 3} more" if len(ambiguous) > 3 else "")
        log(f"WARNING: {len(ambiguous)} flat check(s) found a dark or bias in more than one camera mode and used "
            f"neither, since the flat's path has no HCG/LCG/HDR folder and its header names no mode: {shown}. "
            "Put the flats in a folder named for the mode they were taken in (e.g. Flats/HCG/R/) to have that "
            "mode's bias subtracted.")
    if provenance is not None:
        used = [name for name in ("LIGHTDARK", "BIAS") if name in sources]
        provenance["FLATDCOR"] = "MATCHED" if corrected == len(paths) else "PARTIAL" if corrected else "NONE"
        provenance['FLATDSRC'] = 'DARKFLAT' if dark_flat_paths else '+'.join(used) if used else 'NONE'
        provenance['DFCOUNT'] = len(dark_flat_paths)
        provenance['FLATBIAS'] = sources.count("BIAS")
        provenance['NCOMBINE'] = len(paths)
    finite = flat[np.isfinite(flat) & (flat > 0)]
    flat /= float(np.median(finite))
    invalid = ~np.isfinite(flat) | (flat <= 0)
    flat[invalid] = 1.0
    if invalid_pixels is not None:
        invalid_pixels.append(invalid)
    if provenance is not None:
        provenance["FLATNBAD"] = int(np.count_nonzero(invalid))
        nights = sorted({night for night in (observing_night(fits.getheader(p)) for p in paths) if night})
        if nights:
            provenance["FLATNITE"] = ",".join(nights)
    detail(f"master flat: {image_stats(flat)} (1.0 = median response)")
    return flat


def _local_level(image: np.ndarray, tile: int = BAD_PIXEL_TILE) -> np.ndarray:
    """Tile medians expanded back to full resolution: the smooth local level."""
    height, width = image.shape
    rows, columns = -(-height // tile), -(-width // tile)
    padded = np.full((rows * tile, columns * tile), np.nan, dtype=np.float32)
    padded[:height, :width] = image
    tiles = padded.reshape(rows, tile, columns, tile).transpose(0, 2, 1, 3).reshape(rows, columns, tile * tile)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(tiles, axis=-1)
    return np.repeat(np.repeat(medians, tile, axis=0), tile, axis=1)[:height, :width]


def build_bad_pixel_mask(
    master_dark: np.ndarray | None,
    master_flats: Sequence[np.ndarray] = (),
    *,
    flat_invalid: Sequence[np.ndarray] = (),
    dark_noise: float | None = None,
    hot_sigma: float = HOT_PIXEL_SIGMA,
    hot_min_adu: float = HOT_PIXEL_MIN_ADU,
    low_response: float = FLAT_LOW_RESPONSE,
    high_response: float = FLAT_HIGH_RESPONSE,
    provenance: dict | None = None,
    detail: Log = _quiet,
) -> np.ndarray:
    """uint8 bit mask: 1 hot (master dark), 2 low and 4 high response (master flats).

    Hot pixels exceed the dark's local level by hot_sigma x ``dark_noise``
    (the darks' single-frame temporal noise, DARKNOIS), or without it by
    HOT_PIXEL_SPATIAL_SIGMA x the master's robust spatial noise, and by at
    least ``hot_min_adu``. Flat outliers are judged against the local flat
    level, so vignetting and dust shadows (a few to tens of percent) are not
    flagged; dead pixels (below ``low_response``) and the pixels a flat had
    to reset to 1 are.
    """
    arrays = [array for array in (master_dark, *master_flats) if array is not None]
    if not arrays:
        raise ValueError("A master dark or master flat is required for a bad-pixel mask")
    mask = np.zeros(arrays[0].shape, dtype=np.uint8)
    hot_threshold = None
    if master_dark is not None and np.any(master_dark):
        excess = np.asarray(master_dark, dtype=np.float32) - _local_level(master_dark)
        sample = excess[::4, ::4]
        sample = sample[np.isfinite(sample)]
        if dark_noise is not None and np.isfinite(dark_noise) and dark_noise > 0:
            scale = hot_sigma * float(dark_noise)
        else:
            spatial = float(1.4826 * np.median(np.abs(sample - np.median(sample)))) if sample.size else 0.0
            scale = HOT_PIXEL_SPATIAL_SIGMA * spatial
        # A tiny positive floor keeps a noise-free synthetic dark from flagging everything.
        hot_threshold = max(scale, hot_min_adu, 1e-3)
        mask[~np.isfinite(master_dark) | (excess > hot_threshold)] |= BAD_PIXEL_HOT
    for flat in master_flats:
        if flat is None or not np.any(flat != 1.0):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            response = flat / _local_level(flat)
        mask[~np.isfinite(response) | (response < low_response)] |= BAD_PIXEL_LOW_RESPONSE
        mask[response > high_response] |= BAD_PIXEL_HIGH_RESPONSE
    for invalid in flat_invalid:
        mask[invalid] |= BAD_PIXEL_LOW_RESPONSE
    counts = {
        "BPMHOT": int(np.count_nonzero(mask & BAD_PIXEL_HOT)),
        "BPMLOW": int(np.count_nonzero(mask & BAD_PIXEL_LOW_RESPONSE)),
        "BPMHIGH": int(np.count_nonzero(mask & BAD_PIXEL_HIGH_RESPONSE)),
    }
    if provenance is not None:
        provenance.update(IMAGETYP="BAD PIXEL MASK", BPMVER=BAD_PIXEL_MASK_VERSION, **counts,
                          BPMNBAD=int(np.count_nonzero(mask)), BPMFLO=low_response, BPMFHI=high_response)
        if hot_threshold is not None:
            provenance["BPMHADU"] = float(hot_threshold)
            provenance["BPMHREF"] = "DARKNOIS" if dark_noise else "SPATIAL"
    detail(f"bad-pixel mask: {counts['BPMHOT']} hot (threshold "
           f"{'n/a' if hot_threshold is None else f'{hot_threshold:.4g} ADU'}), {counts['BPMLOW']} low-response, "
           f"{counts['BPMHIGH']} high-response pixel(s) of {mask.size}")
    return mask


def write_bad_pixel_mask(path: Path, mask: np.ndarray, provenance: dict | None = None) -> None:
    header = fits.Header(provenance or {})
    header["COMMENT"] = "Bit 1: hot pixel (master dark); 2: low/dead response (master flat); 4: high response."
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(mask, dtype=np.uint8), header=header).writeto(path, overwrite=True)


def bad_pixel_mask_path(output_dir: Path) -> Path:
    return Path(output_dir) / "masters" / BAD_PIXEL_MASK_NAME


def load_bad_pixel_mask(output_dir: Path) -> np.ndarray | None:
    """The run's detector bad-pixel mask (uint8 bits, detector pixels), or None."""
    path = bad_pixel_mask_path(output_dir)
    if not path.exists():
        return None
    with fits.open(path, memmap=False) as hdul:
        return np.asarray(hdul[0].data, dtype=np.uint8)


def bad_pixels_in_aperture(
    mask: np.ndarray,
    x: float,
    y: float,
    radius: float,
    *,
    alignment: object | None = None,
    interpolation: str | None = None,
) -> int:
    """Count masked detector pixels that can contribute to a circular aperture.

    ``x``/``y`` are 0-based pixel coordinates of the image being measured. For
    an aligned frame, pass its ``FrameAlignment.from_header(header)`` and the
    header's ALNINTP: the centre is mapped back to detector pixels and the
    radius grows by the resampling footprint (1 px bilinear, 2 px cubic).
    """
    margin = 0.0
    if alignment is not None:
        x, y = alignment.detector_position(float(x), float(y), mask.shape)
        margin = 2.0 if str(interpolation or "bilinear").lower() == "cubic" else 1.0
    reach = float(radius) + margin
    height, width = mask.shape
    y0, y1 = max(0, int(np.floor(y - reach))), min(height, int(np.ceil(y + reach)) + 1)
    x0, x1 = max(0, int(np.floor(x - reach))), min(width, int(np.ceil(x + reach)) + 1)
    if y1 <= y0 or x1 <= x0:
        return 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= reach ** 2
    return int(np.count_nonzero(mask[y0:y1, x0:x1][inside]))


def cosmetic_correct(image: np.ndarray, mask: np.ndarray, radius: int = 2) -> tuple[np.ndarray, int]:
    """Replace masked pixels by the median of unmasked finite neighbours.

    Uses the (2 radius + 1)^2 window; a pixel with no good neighbour is kept.
    Returns the corrected copy and the number of pixels replaced.
    """
    if mask.shape != image.shape:
        raise ValueError("Bad-pixel mask shape does not match the image")
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return image, 0
    offsets = np.asarray([(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
                          if dy or dx])
    height, width = image.shape
    result = np.array(image, dtype=np.float32, copy=True)
    replaced = 0
    for start in range(0, ys.size, 100_000):
        py, px = ys[start:start + 100_000, None], xs[start:start + 100_000, None]
        ny, nx = py + offsets[None, :, 0], px + offsets[None, :, 1]
        inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
        ny, nx = np.clip(ny, 0, height - 1), np.clip(nx, 0, width - 1)
        values = np.asarray(image[ny, nx], dtype=np.float32)
        values[~inside | (mask[ny, nx] != 0) | ~np.isfinite(values)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(values, axis=1)
        good = np.isfinite(medians)
        result[py[good, 0], px[good, 0]] = medians[good]
        replaced += int(np.count_nonzero(good))
    return result, replaced


def calibrate_light(
    path: Path, master_dark: np.ndarray, master_flat: np.ndarray, detail: Log = _quiet,
    *, bad_pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, fits.Header]:
    light, header = read_fits(path)
    sample = light[::8, ::8]
    dark_sample = master_dark[::8, ::8]
    median = float(np.nanmedian(sample))
    noise = float(1.4826 * np.nanmedian(np.abs(sample - median)))
    if float(np.nanmedian(dark_sample)) > median + max(10 * noise, abs(median) * 0.5, 100):
        raise ValueError("Master dark is much brighter than this light: " + path.name
                         + ". Check dark acquisition/settings, or disable darks and use a new output directory.")
    calibrated = native_core.calibrate(light, master_dark, master_flat)
    cosmetic = ""
    if bad_pixel_mask is not None:
        calibrated, replaced = cosmetic_correct(calibrated, bad_pixel_mask)
        header["NEONCOSM"] = (replaced, "bad pixels replaced by neighbour median")
        cosmetic = f"; cosmetic correction replaced {replaced} pixel(s)"
    detail(f"calibrated {path.name}: {_header_summary(header)}; raw median {median:.5g}, "
           f"dark median {float(np.nanmedian(dark_sample)):.4g} -> {image_stats(calibrated)}{cosmetic}")
    return calibrated, header



def _offset(header: fits.Header) -> float | None:
    try:
        return float(header["OFFSET"])
    except (KeyError, TypeError, ValueError):
        return None


def pedestal_level(paths: Sequence[Path], limit: int = 25) -> float:
    """Median base level of near-zero-exposure frames (bias or dark flats)."""
    levels = []
    for path in list(paths)[:limit]:
        data, _ = read_fits(path)
        levels.append(float(np.nanmedian(data[::4, ::4])))
    if not levels:
        raise ValueError("No reference frames to measure the pedestal")
    return float(np.median(levels))


def offset_shifted_dark(master_dark: np.ndarray, dark_offset: float | None, light_offset: float | None,
                        light_pedestal: float, reference: str, log: Log) -> tuple[np.ndarray, dict[str, object]]:
    """Move a master dark to the lights' offset (camera pedestal).

    Offset only adds a constant base level; hot pixels, amp glow and the
    thermal pattern of an equal-exposure dark do not depend on it. The dark is
    shifted so its median equals the pedestal measured at the light offset
    (master bias or dark flats). The dark's own median thermal signal is
    therefore removed too: a small constant that differential photometry's
    sky annulus cancels, and that DSO background extraction removes.
    """
    dark_level = float(np.nanmedian(master_dark[::4, ::4]))
    shift = light_pedestal - dark_level
    log(f"WARNING: dark offset {dark_offset:g} differs from the lights' offset {light_offset:g}; "
        f"darks shifted by {shift:+.1f} ADU to the {light_pedestal:.1f} ADU pedestal measured from {reference}. "
        "Hot pixels and dark-current pattern are kept; the darks' mean dark current becomes a small constant "
        "error. Take darks at the lights' offset for the best calibration.")
    cards = {"DARKSHFT": (shift, "ADU added to move the dark to the light offset"),
             "DARKOFFS": (dark_offset, "offset of the dark frames"),
             "LIGHTOFF": (light_offset, "offset of the lights"),
             "PEDREF": (reference[:40], "pedestal source")}
    return (np.asarray(master_dark, dtype=np.float32) + np.float32(shift)), cards


DARK_OPTIMIZE_RANGE = (0.5, 1.5)


def fit_dark_scale(light: np.ndarray, master_dark: np.ndarray, flat: np.ndarray | None,
                   hot: tuple[np.ndarray, np.ndarray], level: float) -> tuple[float | None, int]:
    """Dark-current scale for one light, fitted on hot pixels (dark optimization).

    Darks taken slightly warmer or colder than the lights carry more or less
    dark current; on the IC5146/MGAB-V233 data they over-subtracted hot
    pixels by ~11% (best scale 0.87-0.91). Each hot pixel's excess over its
    local background in the flat-fielded light is compared with its excess
    in the dark; the median ratio is the scale. Returns (None, n) when too
    few hot pixels are usable.
    """
    rows, columns = hot
    height, width = light.shape
    inside = (rows >= 2) & (rows < height - 2) & (columns >= 2) & (columns < width - 2)
    rows, columns = rows[inside], columns[inside]
    if rows.size < 30:
        return None, int(rows.size)
    response = np.ones_like(light) if flat is None else np.where(np.abs(flat) > 1e-6, flat, 1.0)
    signal = (np.asarray(light, dtype=np.float64) - level) / response
    thermal = (np.asarray(master_dark, dtype=np.float64) - level) / response
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)]
    neighbours = np.stack([signal[rows + dy, columns + dx] for dy, dx in offsets], axis=1)
    neighbour_thermal = np.stack([thermal[rows + dy, columns + dx] for dy, dx in offsets], axis=1)
    # Hot neighbours (clusters) would bias the local background upward.
    neighbours[neighbour_thermal > 0.5 * thermal[rows, columns][:, None]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        background = np.nanmedian(neighbours, axis=1)
    excess, expected = signal[rows, columns] - background, thermal[rows, columns]
    usable = np.isfinite(excess) & (expected > 0)
    if usable.sum() < 30:
        return None, int(usable.sum())
    ratios = excess[usable] / expected[usable]
    return float(np.median(ratios)), int(usable.sum())


def validate_calibration_metadata(darks: Sequence[Path], flats: Sequence[Path], lights: Sequence[Path], log: Log,
                                  dark_flats: Sequence[Path] = (), *, allow_dark_scaling: bool = False,
                                  allow_offset_shift: bool = False, per_mode_masters: bool = False) -> None:
    """Validate light-dark matching; flats have their own exposure and offset.

    Darks are matched to lights only within one camera mode (camera_mode:
    gain, offset, binning, image size and, where recorded, the readout and
    conversion-gain mode, with the HCG/LCG/HDR folder-name fallback). With
    ``per_mode_masters`` (the caller builds master darks per mode, as
    run_calibration_pipeline does) the darks may span several modes and each
    light needs darks in its own; otherwise all darks must share one mode,
    since they become one master.

    Darks may come in several exposures (one master dark is built per
    exposure, e.g. short frames for star cores beside long frames); every light
    must match one of its mode's. With ``allow_dark_scaling`` (bias-subtracted
    darks scaled per light) other light exposures are accepted; the rest of
    the mode must match. With ``allow_offset_shift`` a different offset is
    accepted (the dark is later shifted to the lights' pedestal).
    """
    if not darks:
        if flats and not dark_flats:
            log("Flat normalization uses raw flats unless a matching master bias is available")
        return
    groups = group_by_mode([((Path(path), header), header) for path, header in
                            ((path, frame_header(path)) for path in darks)])
    if len(groups) > 1 and not per_mode_masters:
        (first, first_items), (other, other_items) = groups[0], groups[1]
        raise ValueError(
            f"Incompatible dark calibration: {other_items[0][0].name} differs from {first_items[0][0].name} in camera "
            f"mode ({'; '.join(other.differences(first))}). All darks become one master dark here; select the darks "
            "of one camera mode (gain, offset, binning, image size and readout/conversion-gain mode).")
    modes = [mode for mode, _ in groups]
    several = len(modes) > 1
    exposures = {mode: sorted({round(value, 6) for value in (_exposure(header) for _, header in items)
                               if value is not None}) for mode, items in groups}
    dark_temperatures = {mode: [value for value in (_temperature(header) for _, header in items) if value is not None]
                         for mode, items in groups}
    light_temperatures: dict[CameraMode, list[float]] = {}
    ignore = ("OFFSET",) if allow_offset_shift else ()

    def check_exposure(name: str, actual: float | None, mode: CameraMode | None) -> None:
        available = exposures[mode] if mode is not None else sorted({value for values in exposures.values()
                                                                    for value in values})
        if (allow_dark_scaling or actual is None or not available
                or any(np.isclose(actual, value, rtol=1e-4, atol=1e-4) for value in available)):
            return
        where = f" in camera mode {mode.label()}" if several and mode is not None else ""
        raise ValueError(
            f"Incompatible light calibration: {name} has EXPTIME={actual:g}, darks{where} have "
            f"{', '.join(f'{value:g}' for value in available)} s. Add darks at {actual:g} s{where and ' in that mode'} "
            f"(one master dark is built per {'camera mode and ' if several else ''}exposure), or enable dark "
            "scaling (needs bias frames at the darks' gain and offset). Choose a new output directory after "
            "changing darks.")

    for path in lights:
        header = frame_header(path)
        name, mode, actual = Path(path).name, camera_mode(header), _exposure(header)
        if not several:
            check_exposure(name, actual, None)
        matches = match_camera_mode(mode, modes, ignore)
        if not matches and not several:
            key = mode.differing_keys(modes[0], ignore)[0]
            remedy = (" Or enable 'Shift darks to the light offset' (needs bias frames or dark flats taken at the "
                      "lights' offset)." if key == "OFFSET" else "")
            raise ValueError(
                f"Incompatible light calibration: {name} has {key}={mode.value(key)}, dark has {modes[0].value(key)}: "
                f"no darks were taken in the light's camera mode ({mode.label()})"
                f"{'' if actual is None else f' at {actual:g} s'}, and darks are never used across camera modes. "
                "Use matching calibration frames, or disable the incompatible correction and choose a new output "
                "directory." + remedy)
        if not matches:
            closest = min(modes, key=lambda candidate: len(mode.differences(candidate, ignore)))
            raise ValueError(
                f"Incompatible light calibration: {name} ({'exposure unknown' if actual is None else f'{actual:g} s'}) "
                f"was taken in camera mode {mode.label()}, and no darks were taken in that mode (nearest: "
                f"{closest.label()}, differing in {'; '.join(mode.differences(closest, ignore))}). Add "
                f"{'' if actual is None else f'{actual:g} s '}darks in that mode: darks are never used across camera "
                "modes (gain, offset, binning, image size, readout or conversion-gain mode). Choose a new output "
                "directory after changing darks.")
        if len(matches) > 1:
            raise ValueError(
                f"Incompatible light calibration: {name} ({mode.label()}) matches darks of several camera modes "
                f"({' | '.join(candidate.label() for candidate in matches)}): its header does not record what tells "
                f"them apart. Put each mode's lights and darks in folders named {', '.join(MODE_LABELS[:-1])} "
                f"or {MODE_LABELS[-1]} (e.g. Lights/HCG/, Darks/HCG/), or calibrate each mode separately.")
        if several:
            check_exposure(name, actual, matches[0])
        temperature = _temperature(header)
        if temperature is not None:
            light_temperatures.setdefault(matches[0], []).append(temperature)
    for mode, lights_temps in light_temperatures.items():
        if not dark_temperatures[mode]:
            continue
        dark_temp = float(np.median(dark_temperatures[mode]))
        mismatched = [t for t in lights_temps if abs(t - dark_temp) > 1.0]
        whose = f"the {mode.label()} darks'" if several else "the darks'"
        if mismatched and allow_dark_scaling:
            log(f"Dark scaling: {len(mismatched)}/{len(lights_temps)} light(s) were taken more than 1 C "
                f"from {whose} {dark_temp:.1f} C; their bias-subtracted dark is scaled by temperature.")
        elif mismatched:
            # Dark current, and hot-pixel amplitude in particular, depends
            # strongly on temperature, so residual hot pixels may remain.
            log(f"WARNING: {len(mismatched)}/{len(lights_temps)} light(s) were taken more than 1 C "
                f"from {whose} {dark_temp:.1f} C (lights span {min(lights_temps):.1f} to "
                f"{max(lights_temps):.1f} C); hot pixels may not subtract cleanly in those frames.")
