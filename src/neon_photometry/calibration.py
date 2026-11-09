from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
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
    for key in ("GAIN", "OFFSET", "XBINNING", "YBINNING", "INSTRUME", "READMODE", "HCG", "HDR"):
        value = next((h[key] for h in headers if key in h), None)
        if value is not None:
            cards[key] = value
    return cards


_SETTING_KEYS = ("GAIN", "OFFSET", "XBINNING", "YBINNING", "NAXIS1", "NAXIS2")
_MODE_KEYS = ("INSTRUME", "READMODE", "HCG", "HDR")


def _settings_match(first: fits.Header, second: fits.Header) -> bool:
    """Same gain, offset, binning, size and readout mode where both record them."""
    for key in _SETTING_KEYS:
        expected, actual = first.get(key), second.get(key)
        if expected is not None and actual is not None:
            try:
                if not np.isclose(float(expected), float(actual), rtol=1e-4, atol=1e-4):
                    return False
            except (TypeError, ValueError):
                return False
    for key in _MODE_KEYS:
        if key in first and key in second and str(first[key]).strip().upper() != str(second[key]).strip().upper():
            return False
    return True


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
    headers = [fits.getheader(path) for path in paths]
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
    """Sigma-clipped mean of bias frames, which must share gain and offset."""
    headers = [fits.getheader(path) for path in paths]
    for path, header in zip(paths[1:], headers[1:]):
        if not _settings_match(headers[0], header):
            raise ValueError(f"Bias frames mix camera settings: {Path(path).name} differs from {Path(paths[0]).name} "
                             "in gain, offset, binning, size or readout mode. Select one matching bias group.")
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


def create_master_flat(
    paths: Sequence[Path], master_dark: np.ndarray, log: Log,
    *, dark_paths: Sequence[Path] = (), provenance: dict | None = None,
    dark_flat_paths: Sequence[Path] = (), masters_dir: Path | None = None,
    detail: Log = _quiet, master_bias: np.ndarray | None = None,
    bias_header: fits.Header | None = None, invalid_pixels: list | None = None,
) -> np.ndarray:
    """Normalize flats individually; their exposure need not match the lights.

    The pedestal is removed with, in order of preference, a matching dark-flat
    group, the light master dark when its metadata matches the flat, or a
    master bias with the flat's gain and offset. Otherwise the explicit
    uncorrected-flat fallback is kept and logged. ``invalid_pixels``, when
    given, receives the mask of non-positive pixels that were reset to 1.
    """
    if provenance is not None:
        provenance.update(FLATVER=FLAT_CALIBRATION_VERSION, FLATDCOR="NONE", FLATNORM="PERFRAME",
                          MASTVER=MASTER_CALIBRATION_VERSION, FLATCMB=MASTER_COMBINE)
    if not paths:
        log("Flat correction SKIPPED: no flats selected")
        return np.ones_like(master_dark)
    if master_bias is not None and master_bias.shape != master_dark.shape:
        raise ValueError("Master bias shape does not match the light frames")
    dark_headers = [fits.getheader(path) for path in dark_paths]
    dark_flat_headers = [(Path(p), fits.getheader(p)) for p in dark_flat_paths]
    matched_masters: dict[tuple[Path, ...], np.ndarray] = {}
    corrections: list[np.ndarray | None] = []
    levels: list[float] = []
    sources: list[str] = []
    stride = _sample_stride(master_dark.shape)
    for path in paths:
        path = Path(path)
        header = fits.getheader(path)
        with ExitStack() as stack:
            reader = _RowReader(path, stack)
            if reader.shape != master_dark.shape:
                raise ValueError(f"Flat frame shape mismatch: {path}")
            sample = reader.sample(stride)
        matching = tuple(p for p, h in dark_flat_headers if _flat_dark_matches(header, h))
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
                    h = fits.getheader(matching[0]).copy()
                    h.update(_master_cards([fits.getheader(p) for p in matching], 'MASTER DARK FLAT'))
                    write_fits(masters_dir / f'master_dark_flat_{key}.fits', correction, h)
            correction = matched_masters[matching]
            source, correction_label = "DARKFLAT", f"minus matched dark-flat group ({len(matching)} frame(s))"
        elif bool(dark_headers) and all(_flat_dark_matches(header, dark) for dark in dark_headers):
            correction = master_dark
            source, correction_label = "LIGHTDARK", "minus light master dark (matching exposure/settings)"
        elif master_bias is not None and bias_header is not None and bias_matches(header, bias_header):
            correction = master_bias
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
                                  allow_offset_shift: bool = False) -> None:
    """Validate light-dark matching; flats have their own exposure and offset.

    With ``allow_dark_scaling`` (bias-subtracted darks scaled per light) a
    different dark exposure is accepted; gain, offset and binning must match.
    With ``allow_offset_shift`` a different offset is accepted (the dark is
    later shifted to the lights' pedestal); gain and binning must still match.
    """
    if not darks:
        if flats and not dark_flats:
            log("Flat normalization uses raw flats unless a matching master bias is available")
        return
    reference = fits.getheader(darks[0])
    temperatures: dict[str, list[float]] = {"dark": [], "light": []}
    for label, paths in (("dark", darks), ("light", lights)):
        for path in paths:
            header = fits.getheader(path)
            for key in ("EXPTIME", "GAIN", "OFFSET", "XBINNING", "YBINNING"):
                if key == "EXPTIME" and allow_dark_scaling and label == "light":
                    continue
                if key == "OFFSET" and allow_offset_shift and label == "light":
                    continue
                expected, actual = (_exposure(reference), _exposure(header)) if key == "EXPTIME" else (reference.get(key), header.get(key))
                if expected is not None and actual is not None and not np.isclose(float(expected), float(actual), rtol=1e-4, atol=1e-4):
                    remedy = {
                        "OFFSET": " Or enable 'Shift darks to the light offset' (needs bias frames or dark flats taken at the lights' offset).",
                        "EXPTIME": " Or enable dark scaling (needs bias frames at the darks' gain and offset).",
                    }.get(key, "") if label == "light" else ""
                    raise ValueError(f"Incompatible {label} calibration: {path.name} has {key}={actual}, dark has {expected}. "
                                     "Use matching calibration frames, or disable the incompatible correction and choose a new output directory."
                                     + remedy)
            try:
                temperatures[label].append(float(header["CCD-TEMP"]))
            except (KeyError, TypeError, ValueError):
                pass
    if temperatures["dark"] and temperatures["light"]:
        dark_temp = float(np.median(temperatures["dark"]))
        mismatched = [t for t in temperatures["light"] if abs(t - dark_temp) > 1.0]
        if mismatched and allow_dark_scaling:
            log(f"Dark scaling: {len(mismatched)}/{len(temperatures['light'])} light(s) were taken more than 1 C "
                f"from the darks' {dark_temp:.1f} C; their bias-subtracted dark is scaled by temperature.")
        elif mismatched:
            # Dark current, and hot-pixel amplitude in particular, depends
            # strongly on temperature, so residual hot pixels may remain.
            log(f"WARNING: {len(mismatched)}/{len(temperatures['light'])} light(s) were taken more than 1 C "
                f"from the darks' {dark_temp:.1f} C (lights span {min(temperatures['light']):.1f} to "
                f"{max(temperatures['light']):.1f} C); hot pixels may not subtract cleanly in those frames.")
