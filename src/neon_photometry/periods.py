"""Period search for a periodic signal riding on a trend (superhumps, orbital humps, pulsations).

Built for dwarf-nova superhumps: each night's outburst trend is fitted
together with the periodic signal, so the decline does not leak into the
periodogram. The period comes from a least-squares Fourier fit with its
uncertainty; when nights are days apart every candidate alias is refitted
and compared by chi-square, and each long-enough night is also fitted on
its own (alias-free). Times of individual maxima give an O-C diagram
(superhump stages and period derivative). Check stars from the same run are
put through the identical analysis as a null test, and seeing and sky are
tested for power at the same frequency.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle
from scipy.optimize import least_squares

DEFAULTS = {"f_min": 2.0, "f_max": 40.0, "harmonics": 2, "detrend": "nightly", "clip_sigma": 5.0}
DETREND_MODES = ("nightly", "nightly_linear", "nightly_offset", "none")
NIGHT_GAP_DAYS = 0.25


@dataclass
class Series:
    t: np.ndarray       # BJD_TDB (or JD) days
    mag: np.ndarray     # differential magnitude, -2.5 log10(flux ratio)
    err: np.ndarray     # 1-sigma; NaN-free (estimated from scatter when absent)
    fwhm: np.ndarray
    sky: np.ndarray
    frame: list[str]
    label: str
    flux_label: str
    time_label: str
    has_errors: bool
    clipped: int = 0
    excluded: dict = field(default_factory=dict)  # frames left out by sky flag / airmass
    has_sky_flags: bool = True
    shift_x: np.ndarray | None = None  # star position on the detector (tracking drift, re-centring)
    shift_y: np.ndarray | None = None


def _column(rows, key):
    values = []
    for row in rows:
        try:
            values.append(float(row.get(key) or "nan"))
        except ValueError:
            values.append(np.nan)
    return np.asarray(values, dtype=np.float64)


def _flux_choice(rows, flux_method):
    """Column, error column and label. Automatic picks the deblended PSF flux for
    blended targets (the aperture holds neighbour light, which dilutes the
    signal and changes with seeing), otherwise the aperture flux."""
    blended = any((_column([row], "target_neighbours")[0] or 0) > 0 and "shared-PSF" in (row.get("psf_method") or "")
                  for row in rows[:5])
    choices = {
        "aperture": ("relative_aperture_flux", "relative_aperture_flux_err", "differential aperture flux"),
        "psf": ("relative_psf_flux", "relative_psf_flux_err", "differential PSF flux"),
    }
    if flux_method in ("auto", "", None):
        flux_method = "psf" if blended and np.isfinite(_column(rows, "relative_psf_flux")).sum() >= 10 else "aperture"
    key = flux_method.replace("_detrended", "")
    if key not in choices:
        raise ValueError(f"Unknown flux measurement for a period search: {flux_method}")
    column, error, label = choices[key]
    if key == "psf" and blended:
        label = "deblended PSF flux (neighbours fitted)"
    return column, error, label


SKY_FLAGS = ("cloud", "patchy cloud", "low altitude")


def read_series(csv_path: Path, flux_method: str = "auto", filter_name: str | None = None,
                label: str | None = None, *, exclude_flags=(), max_airmass: float | None = None) -> Series:
    """A target's light curve as differential magnitudes.

    ``exclude_flags`` drops frames whose pipeline ``sky_flag`` is listed
    (cloud, patchy cloud, low altitude); ``max_airmass`` drops frames
    observed lower in the sky. Counts are kept in ``Series.excluded``.
    """
    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    filters = {row.get("filter_name", "") for row in rows}
    if filter_name:
        rows = [row for row in rows if row.get("filter_name", "") == filter_name]
    elif len(filters) > 1:
        raise ValueError("Select a single filter for a period search; mixed bandpasses can mimic variability")
    if len(rows) < 10:
        raise ValueError("A period search needs at least 10 measurements")
    column, error_column, flux_label = _flux_choice(rows, flux_method)
    bjd, jd = _column(rows, "bjd_tdb"), _column(rows, "jd")
    t, time_label = (bjd, "BJD_TDB") if np.isfinite(bjd).sum() >= 0.9 * len(rows) else (jd, "JD (UTC)")
    flux, flux_err = _column(rows, column), _column(rows, error_column)
    saturated = np.asarray([row.get("target_saturated") == "True" for row in rows])
    ok = np.isfinite(t) & np.isfinite(flux) & (flux > 0) & ~saturated
    excluded = {}
    if exclude_flags:
        flags = np.asarray([(row.get("sky_flag") or "") for row in rows])
        for flag in sorted(set(exclude_flags)):
            hit = ok & (flags == flag)
            if hit.any():
                excluded[flag] = int(hit.sum())
            ok &= flags != flag
    if max_airmass:
        airmass = _column(rows, "airmass")
        high = ok & np.isfinite(airmass) & (airmass > max_airmass)
        if high.any():
            excluded[f"airmass above {max_airmass:g}"] = int(high.sum())
        ok &= ~high
    if ok.sum() < 10:
        raise ValueError(f"Fewer than 10 usable {flux_label} measurements"
                         + (f" after leaving out {', '.join(f'{n} {k}' for k, n in excluded.items())} frames"
                            if excluded else ""))
    mag = -2.5 * np.log10(flux[ok])
    err = 1.0857 * flux_err[ok] / flux[ok]
    has_errors = bool(np.isfinite(err).mean() > 0.9 and np.nanmedian(err) > 0)
    order = np.argsort(t[ok])
    series = Series(t[ok][order], mag[order], err[order], _column(rows, "frame_fwhm")[ok][order],
                    _column(rows, "target_background")[ok][order],
                    [rows[i]["frame"] for i in np.nonzero(ok)[0][order]],
                    label or Path(csv_path).parent.name, flux_label, time_label, has_errors)
    series.excluded = excluded
    series.shift_x = _column(rows, "shift_x")[ok][order]
    series.shift_y = _column(rows, "shift_y")[ok][order]
    if not has_errors:
        # Point-to-point scatter stands in for per-point errors.
        scatter = 1.4826 * np.median(np.abs(np.diff(series.mag))) / np.sqrt(2)
        series.err = np.full(series.mag.size, max(scatter, 1e-4))
    else:
        series.err = np.where(np.isfinite(series.err) & (series.err > 0), series.err, np.nanmedian(series.err))
    return series


def nights(t: np.ndarray, gap: float = NIGHT_GAP_DAYS) -> list[np.ndarray]:
    breaks = np.nonzero(np.diff(t) > gap)[0]
    edges = np.concatenate([[0], breaks + 1, [t.size]])
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


def _subset(series: Series, keep: np.ndarray, *, outliers: bool = False) -> Series:
    return Series(series.t[keep], series.mag[keep], series.err[keep], series.fwhm[keep], series.sky[keep],
                  [f for f, k in zip(series.frame, keep) if k], series.label, series.flux_label,
                  series.time_label, series.has_errors, series.clipped + (int((~keep).sum()) if outliers else 0),
                  dict(series.excluded), series.has_sky_flags,
                  series.shift_x[keep] if series.shift_x is not None else None,
                  series.shift_y[keep] if series.shift_y is not None else None)


def clip_outliers(series: Series, sigma: float) -> Series:
    """Drop points beyond ``sigma`` robust deviations from a running median (cosmic rays, satellites)."""
    keep = np.ones(series.t.size, bool)
    for idx in nights(series.t):
        values = series.mag[idx]
        running = np.array([np.median(values[max(0, i - 7):i + 8]) for i in range(values.size)])
        residual = values - running
        spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        if spread > 0:
            keep[idx] = np.abs(residual) < sigma * spread
    return _subset(series, keep, outliers=True)


def trend_design(t: np.ndarray, detrend: str) -> np.ndarray:
    """Columns of the per-night trend (a quadratic for nights longer than 0.15 d)."""
    if detrend not in DETREND_MODES:
        raise ValueError(f"Detrending must be one of {', '.join(DETREND_MODES)}")
    if detrend == "none":
        return np.ones((t.size, 1))
    columns = []
    for idx in nights(t):
        span = float(np.ptp(t[idx]))
        degree = {"nightly": 2 if span > 0.15 else 1, "nightly_linear": 1, "nightly_offset": 0}[detrend]
        if idx.size < 3 * (degree + 1):
            degree = 0
        middle = float(np.mean(t[idx]))
        for power in range(degree + 1):
            column = np.zeros(t.size)
            column[idx] = ((t[idx] - middle) / max(span, 1e-3)) ** power
            columns.append(column)
    return np.column_stack(columns)


REGRESSORS = ("fwhm", "sky", "shift_x", "shift_y")


def regressor_columns(series: Series, names) -> np.ndarray:
    """Standardised seeing / sky / detector-position columns, fitted alongside the trend to decorrelate them.

    Position matters when the mount drifts and re-centres: flat-field
    errors then turn the star's path across the detector into a periodic
    brightness change.
    """
    columns = []
    for name in names or ():
        if name not in REGRESSORS:
            raise ValueError(f"Can only decorrelate against {', '.join(REGRESSORS)}")
        values = getattr(series, name)
        if values is not None and np.isfinite(values).all() and np.std(values) > 0:
            columns.append((values - np.mean(values)) / np.std(values))
    return np.column_stack(columns) if columns else np.zeros((series.t.size, 0))


def periodogram(t, y, err, trend, frequencies, chunk=512) -> np.ndarray:
    """Fraction of the trend-only chi-square removed by adding a sinusoid at each frequency.

    The trend is refitted at every frequency together with the sinusoid, so
    a nightly decline cannot absorb or imitate the signal.
    """
    w = 1.0 / err
    yw, tw = y * w, trend * w[:, None]
    coefficients, *_ = np.linalg.lstsq(tw, yw, rcond=None)
    chi2_trend = float(np.sum((yw - tw @ coefficients) ** 2))
    power = np.empty(frequencies.size)
    tt = tw.T @ tw
    ty = tw.T @ yw
    for start in range(0, frequencies.size, chunk):
        f = frequencies[start:start + chunk]
        arg = 2 * np.pi * f[:, None] * (t - t[0])[None, :]
        s, c = np.sin(arg) * w, np.cos(arg) * w
        k = tw.shape[1]
        normal = np.empty((f.size, k + 2, k + 2))
        normal[:, :k, :k] = tt
        normal[:, :k, k] = s @ tw
        normal[:, :k, k + 1] = c @ tw
        normal[:, k, :k] = normal[:, :k, k]
        normal[:, k + 1, :k] = normal[:, :k, k + 1]
        normal[:, k, k] = np.sum(s * s, axis=1)
        normal[:, k + 1, k + 1] = np.sum(c * c, axis=1)
        normal[:, k, k + 1] = normal[:, k + 1, k] = np.sum(s * c, axis=1)
        rhs = np.empty((f.size, k + 2))
        rhs[:, :k] = ty
        rhs[:, k] = s @ yw
        rhs[:, k + 1] = c @ yw
        solution = np.linalg.solve(normal, rhs[..., None])[..., 0]
        chi2 = np.sum(yw ** 2) - np.sum(solution * rhs, axis=1)
        power[start:start + chunk] = 1.0 - chi2 / chi2_trend
    return power


def pdm_theta(t, y, frequencies, bins=16) -> np.ndarray:
    """Phase dispersion minimisation: binned variance over total variance (lower = better)."""
    total = np.var(y) * (y.size - 1)
    theta = np.empty(frequencies.size)
    for i, f in enumerate(frequencies):
        index = (((t - t[0]) * f) % 1.0 * bins).astype(int)
        counts = np.bincount(index, minlength=bins)
        sums = np.bincount(index, y, minlength=bins)
        squares = np.bincount(index, y * y, minlength=bins)
        within = np.sum(squares - np.where(counts > 0, sums ** 2 / np.maximum(counts, 1), 0.0))
        theta[i] = (within / max(y.size - bins, 1)) / (total / (y.size - 1))
    return theta


@dataclass
class PeriodFit:
    frequency: float
    frequency_err: float
    reduced_chi2: float
    t0: float                 # reference time of the Fourier series
    epoch_max: float          # a time of maximum light (minimum magnitude)
    full_amplitude: float     # peak-to-peak of the fitted profile [mag]
    coefficients: np.ndarray  # sin/cos pairs per harmonic
    trend: np.ndarray         # fitted trend at the data times
    rms: float
    points: int
    amplitude_err: float = float("nan")  # 1-sigma of the full amplitude [mag]

    @property
    def period(self) -> float:
        return 1.0 / self.frequency

    @property
    def period_err(self) -> float:
        return self.frequency_err / self.frequency ** 2

    def profile(self, phase: np.ndarray) -> np.ndarray:
        """Fitted signal (mag) at phase measured from ``t0``."""
        value = np.zeros_like(phase, dtype=np.float64)
        for k in range(len(self.coefficients) // 2):
            value += (self.coefficients[2 * k] * np.sin(2 * np.pi * (k + 1) * phase)
                      + self.coefficients[2 * k + 1] * np.cos(2 * np.pi * (k + 1) * phase))
        return value

    def as_dict(self) -> dict:
        return {"frequency_c_per_d": self.frequency, "frequency_err": self.frequency_err,
                "period_d": self.period, "period_err_d": self.period_err,
                "period_min": self.period * 1440.0, "period_err_min": self.period_err * 1440.0,
                "full_amplitude_mag": self.full_amplitude, "full_amplitude_err": self.amplitude_err,
                "epoch_max": self.epoch_max, "reduced_chi2": self.reduced_chi2, "rms_mag": self.rms,
                "points": self.points}


def _fourier(t, f, t0, harmonics):
    columns = []
    for k in range(1, harmonics + 1):
        arg = 2 * np.pi * k * f * (t - t0)
        columns += [np.sin(arg), np.cos(arg)]
    return np.column_stack(columns)


def fit_period(t, y, err, f0, trend, harmonics=2) -> PeriodFit:
    """Least-squares frequency with the trend and a Fourier series fitted alongside.

    The frequency error is the formal one scaled by the reduced chi-square,
    so underestimated point errors or red noise widen it rather than hide.
    """
    t0 = float(np.round(np.median(t), 2))
    w = 1.0 / err

    def solve(f):
        design = np.column_stack([trend, _fourier(t, f, t0, harmonics)])
        coefficients, *_ = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)
        return design, coefficients

    def residual(params):
        design, coefficients = solve(params[0])
        return (y - design @ coefficients) * w

    result = least_squares(residual, [f0], x_scale=[1e-3], diff_step=[1e-8])
    f = float(result.x[0])
    design, coefficients = solve(f)
    r = residual(result.x)
    dof = max(1, y.size - design.shape[1] - 1)
    reduced = float(np.sum(r ** 2) / dof)
    jac = result.jac
    f_err = float(np.sqrt(np.linalg.inv(jac.T @ jac)[0, 0] * max(reduced, 1.0)))
    k = trend.shape[1]
    fit = PeriodFit(f, f_err, reduced, t0, 0.0, 0.0, coefficients[k:], design[:, :k] @ coefficients[:k],
                    float(np.std(y - design @ coefficients)), int(y.size))
    phase = np.linspace(0.0, 1.0, 2000, endpoint=False)
    shape = fit.profile(phase)
    fit.full_amplitude = float(shape.max() - shape.min())
    fit.epoch_max = t0 + float(phase[np.argmin(shape)]) / f
    fit.amplitude_err = amplitude_error(err, reduced)
    return fit


def amplitude_error(err: np.ndarray, reduced_chi2: float = 1.0) -> float:
    """1-sigma error of a sinusoid's full (peak-to-peak) amplitude from these point errors."""
    return float(2.0 * np.sqrt(2.0 / np.sum(1.0 / err ** 2)) * np.sqrt(max(reduced_chi2, 1.0)))


def _local_maxima(power, frequencies, count=8, floor=0.4):
    inner = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
    index = np.nonzero(inner)[0] + 1
    index = index[power[index] >= floor * power.max()]
    return frequencies[index[np.argsort(power[index])[::-1][:count]]]


def maxima_times(series: Series, fit: PeriodFit, trend: np.ndarray, harmonics: int) -> list[dict]:
    """Time of each well-covered maximum, by sliding the fitted profile over that cycle.

    A cycle is used when at least 60% of its expected exposures exist and
    the data bracket the maximum. Errors come from the chi-square curvature
    scaled by the reduced chi-square.
    """
    period = fit.period
    cadence = float(np.median(np.diff(series.t))) if series.t.size > 1 else period
    residual = series.mag - trend
    first = int(np.ceil((series.t.min() - fit.epoch_max) / period - 0.5))
    last = int(np.floor((series.t.max() - fit.epoch_max) / period + 0.5))
    results = []
    shifts = np.linspace(-0.3, 0.3, 241) * period
    for cycle in range(first, last + 1):
        predicted = fit.epoch_max + cycle * period
        inside = np.abs(series.t - predicted) < 0.5 * period
        if inside.sum() < max(8, 0.6 * period / cadence):
            continue
        t, y, e = series.t[inside], residual[inside], series.err[inside]
        if not (t.min() < predicted - 0.15 * period and t.max() > predicted + 0.15 * period):
            continue
        chi2 = np.empty(shifts.size)
        for i, shift in enumerate(shifts):
            template = fit.profile((t - fit.t0 - shift) * fit.frequency)
            design = np.column_stack([np.ones(t.size), template]) / e[:, None]
            coefficients, *_ = np.linalg.lstsq(design, y / e, rcond=None)
            chi2[i] = np.sum((y / e - design @ coefficients) ** 2)
        best = int(np.argmin(chi2))
        if best in (0, shifts.size - 1):
            continue
        a, b, c = np.polyfit(shifts[best - 1:best + 2], chi2[best - 1:best + 2], 2)
        if a <= 0:
            continue
        shift = -b / (2 * a)
        reduced = max(chi2[best] / max(t.size - 2, 1), 1.0)
        error = float(np.sqrt(reduced / a))
        results.append({"cycle": cycle, "bjd_max": float(predicted + shift), "error_d": error, "points": int(t.size)})
    if len(results) >= 2:
        cycles = np.array([r["cycle"] for r in results], float)
        times = np.array([r["bjd_max"] for r in results])
        weights = 1.0 / np.array([r["error_d"] for r in results]) ** 2
        slope, intercept = np.polyfit(cycles, times, 1, w=np.sqrt(weights))
        for r in results:
            r["o_minus_c_d"] = float(r["bjd_max"] - (intercept + slope * r["cycle"]))
    return results


def ephemeris_from_maxima(maxima: list[dict]) -> dict | None:
    """Linear (and, with enough cycles, quadratic) ephemeris of the maxima."""
    if len(maxima) < 3:
        return None
    cycles = np.array([m["cycle"] for m in maxima], float)
    times = np.array([m["bjd_max"] for m in maxima])
    sigma = np.array([m["error_d"] for m in maxima])
    design = np.column_stack([np.ones_like(cycles), cycles])
    coefficients, *_ = np.linalg.lstsq(design / sigma[:, None], times / sigma, rcond=None)
    residual = (times - design @ coefficients) / sigma
    reduced = float(np.sum(residual ** 2) / max(len(cycles) - 2, 1))
    covariance = np.linalg.inv((design / sigma[:, None]).T @ (design / sigma[:, None])) * max(reduced, 1.0)
    result = {"epoch": float(coefficients[0]), "period_d": float(coefficients[1]),
              "period_err_d": float(np.sqrt(covariance[1, 1])), "reduced_chi2": reduced,
              "maxima": len(maxima), "cycle_span": int(np.ptp(cycles))}
    if len(maxima) >= 5 and np.ptp(cycles) >= 10:
        quad = np.column_stack([np.ones_like(cycles), cycles, cycles ** 2])
        q, *_ = np.linalg.lstsq(quad / sigma[:, None], times / sigma, rcond=None)
        q_res = (times - quad @ q) / sigma
        q_red = float(np.sum(q_res ** 2) / max(len(cycles) - 3, 1))
        q_cov = np.linalg.inv((quad / sigma[:, None]).T @ (quad / sigma[:, None])) * max(q_red, 1.0)
        result["pdot"] = float(2 * q[2] / q[1])
        result["pdot_err"] = float(2 * np.sqrt(q_cov[2, 2]) / q[1])
    return result


def _fap(series: Series, trend_fit: np.ndarray, frequency: float, f_min: float, f_max: float) -> float | None:
    try:
        residual = series.mag - trend_fit
        ls = LombScargle(series.t, residual, series.err)
        return float(ls.false_alarm_probability(ls.power(frequency), minimum_frequency=f_min,
                                                maximum_frequency=f_max, method="baluev"))
    except Exception:  # FAP is advisory; never block the analysis
        return None


def search(series: Series, *, f_min: float, f_max: float, harmonics: int, detrend: str,
           decorrelate=()) -> dict:
    """Periodogram, alias-resolved best period, per-night periods and maxima for one series."""
    if f_max <= f_min:
        raise ValueError("The maximum frequency must exceed the minimum frequency")
    baseline = float(np.ptp(series.t))
    if baseline * f_min < 1.0 and baseline * f_max < 2.0:
        raise ValueError("The data span fewer than two cycles of the fastest period searched")
    step = 1.0 / (20.0 * max(baseline, 1e-3))
    frequencies = np.arange(f_min, f_max, step)
    if frequencies.size > 400_000:
        frequencies = np.linspace(f_min, f_max, 400_000)
    regressors = regressor_columns(series, decorrelate)
    trend = np.column_stack([trend_design(series.t, detrend), regressors])
    power = periodogram(series.t, series.mag, series.err, trend, frequencies)
    candidates = _local_maxima(power, frequencies)
    fits = [fit_period(series.t, series.mag, series.err, f, trend, harmonics) for f in candidates]
    fits = [fit for fit in fits if f_min <= fit.frequency <= f_max]
    if not fits:
        raise ValueError("No periodic signal could be fitted in the selected frequency range")
    best = min(fits, key=lambda fit: fit.reduced_chi2)
    # Chi-square differences scaled by the best fit's reduced chi-square: a
    # rough relative likelihood of each alias when errors are underestimated.
    aliases = []
    for fit in sorted(fits, key=lambda fit: fit.reduced_chi2):
        delta = (fit.reduced_chi2 - best.reduced_chi2) * (fit.points - 1) / max(best.reduced_chi2, 1.0)
        aliases.append({**fit.as_dict(), "delta_chi2_scaled": float(delta),
                        "relative_likelihood": float(np.exp(-0.5 * delta))})
    per_night = []
    for idx in nights(series.t):
        span = float(np.ptp(series.t[idx]))
        if span * best.frequency < 1.5 or idx.size < 20:
            continue
        night_trend = np.column_stack([trend_design(series.t[idx], detrend), regressors[idx]])
        fit = fit_period(series.t[idx], series.mag[idx], series.err[idx], best.frequency, night_trend, harmonics)
        per_night.append({"start": float(series.t[idx][0]), "hours": span * 24, "points": int(idx.size),
                          "cycles": span * fit.frequency, **fit.as_dict()})
    detrended = series.mag - best.trend
    theta = pdm_theta(series.t, detrended, frequencies[::max(1, frequencies.size // 20000)])
    maxima = maxima_times(series, best, best.trend, harmonics)
    return {"frequencies": frequencies, "power": power, "best": best, "aliases": aliases,
            "per_night": per_night, "pdm_frequencies": frequencies[::max(1, frequencies.size // 20000)],
            "pdm_theta": theta, "maxima": maxima, "ephemeris": ephemeris_from_maxima(maxima),
            "fap": _fap(series, best.trend, best.frequency, f_min, f_max), "trend": trend}


def null_test(check: Series, frequency: float, *, f_min, f_max, detrend, decorrelate=()) -> dict:
    """Amplitude and periodogram of a check star at the target's frequency."""
    trend = np.column_stack([trend_design(check.t, detrend), regressor_columns(check, decorrelate)])
    design = np.column_stack([trend, _fourier(check.t, frequency, float(np.median(check.t)), 1)])
    w = 1.0 / check.err
    coefficients, *_ = np.linalg.lstsq(design * w[:, None], check.mag * w, rcond=None)
    residual = (check.mag - design @ coefficients) * w
    reduced = float(np.sum(residual ** 2) / max(check.mag.size - design.shape[1], 1))
    covariance = np.linalg.inv((design * w[:, None]).T @ (design * w[:, None])) * max(reduced, 1.0)
    k = trend.shape[1]
    a, b = coefficients[k:k + 2]
    semi = float(np.hypot(a, b))
    semi_err = float(np.sqrt((a ** 2 * covariance[k, k] + b ** 2 * covariance[k + 1, k + 1]) / max(semi ** 2, 1e-30)))
    frequencies = np.arange(f_min, f_max, 1.0 / (20.0 * max(np.ptp(check.t), 1e-3)))
    power = periodogram(check.t, check.mag, check.err, trend, frequencies)
    return {"label": check.label, "points": int(check.t.size), "rms_mag": float(np.std(check.mag - design @ coefficients)),
            "full_amplitude_at_f": 2 * semi, "full_amplitude_err": 2 * semi_err,
            "power_at_f": float(np.interp(frequency, frequencies, power)), "max_power": float(power.max()),
            "max_power_frequency": float(frequencies[np.argmax(power)]),
            "frequencies": frequencies, "power": power}


def _series_power_at(series: Series, values: np.ndarray, frequency: float, detrend: str) -> float | None:
    finite = np.isfinite(values)
    if finite.sum() < 10 or np.ptp(values[finite]) <= 0:
        return None
    t = series.t[finite]
    trend = trend_design(t, detrend)
    err = np.full(finite.sum(), np.std(values[finite]) or 1.0)
    return float(periodogram(t, values[finite], err, trend, np.array([frequency]))[0])


MIN_NIGHT_POINTS = 10
MIN_NIGHT_SNR = 3.0


def night_table(series: Series, amplitude: float | None) -> list[dict]:
    """Each night's size, noise and how well it could detect a signal of ``amplitude``."""
    rows = []
    for idx in nights(series.t):
        expected = amplitude_error(series.err[idx]) if idx.size else float("inf")
        rows.append({"start": float(series.t[idx][0]), "points": int(idx.size),
                     "hours": float(np.ptp(series.t[idx]) * 24), "median_mag": float(np.median(series.mag[idx])),
                     "median_err": float(np.median(series.err[idx])),
                     "expected_snr": float(amplitude / expected) if amplitude else None})
    return rows


def select_nights(series: Series, amplitude: float | None, mode: str) -> tuple[Series, list[dict]]:
    """Keep nights that can measure the signal.

    A night with under 10 points, or on which a signal of the preliminary
    amplitude would be below 3 sigma (the star faded, cloud), adds only
    noise and spurious aliases between nights. ``mode`` "all" keeps every
    night with enough points.
    """
    table = night_table(series, amplitude)
    keep = np.zeros(series.t.size, bool)
    for idx, row in zip(nights(series.t), table):
        if row["points"] < MIN_NIGHT_POINTS:
            row["used"], row["reason"] = False, f"fewer than {MIN_NIGHT_POINTS} points"
        elif mode != "all" and row["expected_snr"] is not None and row["expected_snr"] < MIN_NIGHT_SNR:
            row["used"], row["reason"] = False, (f"too noisy to detect the signal (median error {row['median_err']:.3f} mag; "
                                                 f"expected {row['expected_snr']:.1f} sigma)")
        else:
            row["used"], row["reason"] = True, ""
            keep[idx] = True
    if not keep.any():
        raise ValueError("No night has enough usable points for a period search")
    return _subset(series, keep), table


def analyse(csv_path: Path, *, check_csvs=(), flux_method: str = "auto", filter_name: str | None = None,
            f_min: float = DEFAULTS["f_min"], f_max: float = DEFAULTS["f_max"],
            harmonics: int = DEFAULTS["harmonics"], detrend: str = DEFAULTS["detrend"],
            clip_sigma: float = DEFAULTS["clip_sigma"], night_selection: str = "auto",
            decorrelate=(), exclude_flags=SKY_FLAGS, max_airmass: float | None = None) -> dict:
    harmonics = int(min(max(harmonics, 1), 4))
    decorrelate = tuple(decorrelate or ())
    options = {"f_min": f_min, "f_max": f_max, "harmonics": harmonics, "detrend": detrend, "decorrelate": decorrelate}
    quality = {"exclude_flags": tuple(exclude_flags or ()), "max_airmass": max_airmass}
    raw = read_series(Path(csv_path), flux_method, filter_name, **quality)
    raw.has_sky_flags = _has_column(Path(csv_path), "sky_flag")
    original = clip_outliers(raw, clip_sigma) if clip_sigma else raw
    series, _ = select_nights(original, None, night_selection)
    result = search(series, **options)
    if night_selection != "all":
        selected, _ = select_nights(series, result["best"].full_amplitude, night_selection)
        if selected.t.size < series.t.size:
            series = selected
            result = search(series, **options)
    best: PeriodFit = result["best"]
    # Report every night of the data, including the ones left out.
    used_starts = {round(row["start"], 5) for row in night_table(series, None)}
    full_table = night_table(original, best.full_amplitude)
    for row in full_table:
        row["used"] = round(row["start"], 5) in used_starts
        row["reason"] = "" if row["used"] else (
            f"fewer than {MIN_NIGHT_POINTS} points" if row["points"] < MIN_NIGHT_POINTS
            else f"too noisy to detect the signal (median error {row['median_err']:.3f} mag; "
                 f"expected {row['expected_snr']:.1f} sigma)")
    checks = []
    check_csvs, skipped_checks = independent_checks(csv_path, check_csvs)
    for path in check_csvs:
        try:
            check = read_series(Path(path), "psf" if "PSF" in series.flux_label else "aperture", filter_name,
                                **quality)
        except (ValueError, OSError, KeyError):
            continue
        check = clip_outliers(check, clip_sigma) if clip_sigma else check
        # The same nights as the target, so both see the same conditions.
        windows = [(series.t[idx][0] - 0.01, series.t[idx][-1] + 0.01) for idx in nights(series.t)]
        inside = np.any([(check.t >= lo) & (check.t <= hi) for lo, hi in windows], axis=0)
        if inside.sum() < MIN_NIGHT_POINTS:
            continue
        check = _subset(check, inside)
        checks.append(null_test(check, best.frequency, f_min=f_min, f_max=f_max, detrend=detrend,
                                decorrelate=decorrelate))
    residual = series.mag - best.trend
    systematics = {
        "fwhm_power_at_f": _series_power_at(series, series.fwhm, best.frequency, detrend),
        "sky_power_at_f": _series_power_at(series, series.sky, best.frequency, detrend),
        "position_power_at_f": max((p for p in (
            _series_power_at(series, series.shift_x, best.frequency, detrend) if series.shift_x is not None else None,
            _series_power_at(series, series.shift_y, best.frequency, detrend) if series.shift_y is not None else None)
            if p is not None), default=None),
        "corr_with_fwhm": float(np.corrcoef(residual, series.fwhm)[0, 1]) if np.isfinite(series.fwhm).all() else None,
        "corr_with_sky": float(np.corrcoef(residual, series.sky)[0, 1]) if np.isfinite(series.sky).all() else None,
    }
    result.update({"series": series, "checks": checks, "skipped_checks": skipped_checks,
                   "systematics": systematics, "nights": full_table,
                   "excluded_frames": dict(raw.excluded), "has_sky_flags": raw.has_sky_flags,
                   "robustness": _robustness(Path(csv_path), series, best, options, filter_name, clip_sigma, quality),
                   "settings": {**options, "decorrelate": list(decorrelate), "clip_sigma": clip_sigma,
                                "night_selection": night_selection, "exclude_flags": list(quality["exclude_flags"]),
                                "max_airmass": max_airmass, "flux": series.flux_label, "time": series.time_label}})
    result["verdict"] = _verdict(result)
    return result


def _has_column(csv_path: Path, name: str) -> bool:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return name in (next(csv.reader(handle), None) or [])


def _robustness(csv_path: Path, series: Series, best: PeriodFit, options: dict, filter_name, clip_sigma,
                quality: dict) -> list[dict]:
    """The same search with seeing/sky decorrelated, and with the other flux measurement.

    A real signal keeps its period and most of its amplitude when seeing and
    sky are fitted out. For a blended target the aperture flux includes the
    neighbours' light, so a real signal appears there diluted; a blending
    artefact does not follow that pattern.
    """
    variants = []
    if set(options["decorrelate"]) != set(REGRESSORS):
        variants.append(("seeing, sky and detector position decorrelated", series,
                         {**options, "decorrelate": REGRESSORS}))
    other = "aperture" if "PSF" in series.flux_label else "psf"
    try:
        alternative = read_series(csv_path, other, filter_name, **quality)
        alternative = clip_outliers(alternative, clip_sigma) if clip_sigma else alternative
        windows = [(series.t[idx][0] - 0.01, series.t[idx][-1] + 0.01) for idx in nights(series.t)]
        inside = np.any([(alternative.t >= lo) & (alternative.t <= hi) for lo, hi in windows], axis=0)
        if inside.sum() >= MIN_NIGHT_POINTS:
            variants.append((alternative.flux_label, _subset(alternative, inside), options))
    except (ValueError, OSError, KeyError):
        pass
    results = []
    for label, data, settings in variants:
        try:
            fit = search(data, **settings)["best"]
        except (ValueError, np.linalg.LinAlgError):
            continue
        combined = np.hypot(fit.frequency_err, best.frequency_err)
        results.append({"variant": label, **fit.as_dict(),
                        "period_shift_sigma": abs(fit.frequency - best.frequency) / max(combined, 1e-9),
                        "amplitude_ratio": fit.full_amplitude / max(best.full_amplitude, 1e-9)})
    return results


def _verdict(result: dict) -> list[str]:
    """Plain statements of how well the period is supported."""
    best: PeriodFit = result["best"]
    notes = []
    amplitude_snr = best.full_amplitude / max(best.amplitude_err, 1e-9)
    notes.append(f"Signal: {best.full_amplitude * 1000:.0f} ± {best.amplitude_err * 1000:.0f} mmag full amplitude "
                 f"({amplitude_snr:.0f} sigma)"
                 + (f"; false-alarm probability {result['fap']:.1e}" if result.get("fap") is not None else ""))
    if result.get("excluded_frames"):
        parts = ", ".join(f"{count} {reason}" for reason, count in result["excluded_frames"].items())
        notes.append(f"Frames left out by sky conditions: {parts} (pipeline sky_flag column)")
    elif result.get("has_sky_flags") is False:
        notes.append("This photometry has no sky-condition flags; re-run photometry so cloudy and "
                     "low-altitude frames can be left out")
    for night in result.get("nights", []):
        if not night["used"]:
            notes.append(f"Night starting {night['start']:.3f} ({night['points']} points) left out: {night['reason']}")
    used_nights = sum(night["used"] for night in result.get("nights", [])) or 1
    if used_nights == 1:
        notes.append("Single night: no aliases between nights; the period precision is set by the cycles covered")
    if len(result["aliases"]) > 1 and used_nights > 1:
        runner = result["aliases"][1]
        if runner["delta_chi2_scaled"] < 10:
            notes.append(f"Alias not resolved: {runner['frequency_c_per_d']:.4f} c/d (P = {runner['period_d']:.5f} d) "
                         f"fits almost as well (scaled delta chi-square {runner['delta_chi2_scaled']:.1f}). "
                         "More nights closer together would decide it.")
        else:
            notes.append(f"Best alias preferred over the next ({runner['frequency_c_per_d']:.4f} c/d) by scaled "
                         f"delta chi-square {runner['delta_chi2_scaled']:.0f}.")
    for night in result["per_night"]:
        separation = abs(night["frequency_c_per_d"] - best.frequency) / max(night["frequency_err"], 1e-9)
        notes.append(f"Night starting {night['start']:.3f} alone ({night['cycles']:.1f} cycles): "
                     f"P = {night['period_d']:.5f} ± {night['period_err_d']:.5f} d ({separation:.1f} sigma from the "
                     "combined value)")
    for check in result["checks"]:
        ratio = check["full_amplitude_at_f"] / max(best.full_amplitude, 1e-9)
        sigma = check["full_amplitude_at_f"] / max(check["full_amplitude_err"], 1e-9)
        status = ("passes the null test" if sigma < 2 or ratio < 0.1 else
                  f"is marginal in the null test ({sigma:.1f} sigma)" if sigma < 3 or ratio < 0.15
                  else "FAILS the null test")
        notes.append(f"Check star {check['label']} {status}: {check['full_amplitude_at_f'] * 1000:.1f} ± "
                     f"{check['full_amplitude_err'] * 1000:.1f} mmag at the same frequency ({ratio:.0%} of the target)")
    notes.extend(skipped_check_notes(result))
    fwhm_power = result["systematics"].get("fwhm_power_at_f")
    if fwhm_power is not None and fwhm_power > 0.2:
        notes.append(f"WARNING: seeing (FWHM) also varies at this frequency (power {fwhm_power:.2f}); "
                     "see the decorrelated and alternative-flux results below")
    position_power = result["systematics"].get("position_power_at_f")
    if position_power is not None and position_power > 0.2:
        notes.append(f"WARNING: the star's position on the detector also varies at this frequency (power "
                     f"{position_power:.2f}; tracking drift and re-centring); see the decorrelated result below")
    for variant in result.get("robustness", []):
        notes.append(f"With {variant['variant']}: P = {variant['period_d']:.5f} ± {variant['period_err_d']:.5f} d "
                     f"({variant['period_shift_sigma']:.1f} sigma from the main result, errors combined), amplitude "
                     f"{variant['full_amplitude_mag'] * 1000:.0f} ± {variant['full_amplitude_err'] * 1000:.0f} mmag "
                     f"({variant['amplitude_ratio']:.0%} of the main result)")
    ephemeris = result.get("ephemeris")
    if ephemeris and "pdot" in ephemeris:
        notes.append(f"Maxima ephemeris: P = {ephemeris['period_d']:.5f} ± {ephemeris['period_err_d']:.5f} d from "
                     f"{ephemeris['maxima']} maxima over {ephemeris['cycle_span']} cycles; Pdot = "
                     f"{ephemeris['pdot'] * 1e5:.1f} ± {ephemeris['pdot_err'] * 1e5:.1f} x 10^-5")
    return notes


# ------------------------------------------------------------------ products

def sibling_check_csvs(csv_path: Path) -> list[Path]:
    """The other targets of the same photometry run (output/targets/NN_label/photometry.csv)."""
    csv_path = Path(csv_path)
    if csv_path.parent.parent.name != "targets":
        return []
    return sorted(path for path in csv_path.parent.parent.glob("*/photometry.csv")
                  if path.resolve() != csv_path.resolve())


SAME_STAR_ARCSEC = 3.0
SAME_STAR_PIXELS = 3.0


def _measured_position(csv_path: Path) -> dict | None:
    """Where the star of a photometry CSV was measured, from the finder record written beside it."""
    try:
        record = json.loads((Path(csv_path).parent / "finder_chart.json").read_text(encoding="utf-8"))
        return dict(record.get("measured") or {}) or None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def same_star(first: Path, second: Path) -> bool:
    """True when two photometry CSVs measure the same star (positions within a few arcsec or pixels).

    One output folder can hold light curves of the same star from different
    runs, for example a single-target run at the top level and a later
    target + check-star run under targets/."""
    a, b = _measured_position(first), _measured_position(second)
    if not a or not b:
        return False
    try:
        if all(a.get(key) is not None and b.get(key) is not None for key in ("ra", "dec")):
            ra1, dec1, ra2, dec2 = np.radians([float(a["ra"]), float(a["dec"]), float(b["ra"]), float(b["dec"])])
            cos_sep = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
            return float(np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))) * 3600.0 < SAME_STAR_ARCSEC
        return float(np.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))) < SAME_STAR_PIXELS
    except (KeyError, TypeError, ValueError):
        return False


def independent_checks(csv_path: Path, check_csvs) -> tuple[list[Path], list[dict]]:
    """Check-star CSVs to use, and the ones skipped because they are the target itself.

    A check star that is the target shows the target's own signal and would
    fail the null test for no reason."""
    kept, skipped = [], []
    for path in check_csvs:
        path = Path(path)
        if path.resolve() == Path(csv_path).resolve() or same_star(csv_path, path):
            skipped.append({"label": path.parent.name or path.name, "csv": str(path),
                            "reason": "same star as the target"})
        else:
            kept.append(path)
    return kept, skipped


def skipped_check_notes(result: dict) -> list[str]:
    return [f"Light curve {item['label']} not used as a check star: it measures the target star itself "
            f"({item['csv']})" for item in result.get("skipped_checks", [])]


def period_search_options(body: dict) -> dict:
    """Validated keyword options for :func:`write_period_search_product` from a request or CLI."""
    def number(key, cast=float):
        value = body.get(key)
        return DEFAULTS[key] if value in (None, "") else cast(value)

    detrend = str(body.get("detrend") or DEFAULTS["detrend"])
    if detrend not in DETREND_MODES:
        raise ValueError(f"Detrending must be one of {', '.join(DETREND_MODES)}")
    decorrelate = body.get("decorrelate") or []
    if isinstance(decorrelate, str):
        decorrelate = [item for item in decorrelate.split(",") if item]
    checks = body.get("check_csvs")
    flags = body.get("exclude_flags")
    if flags is None:
        flags = list(SKY_FLAGS)
    elif isinstance(flags, str):
        flags = [item for item in flags.split(",") if item]
    unknown = set(flags) - set(SKY_FLAGS)
    if unknown:
        raise ValueError(f"Unknown sky flag(s): {', '.join(sorted(unknown))}")
    max_airmass = body.get("max_airmass")
    return {
        "exclude_flags": flags,
        "max_airmass": float(max_airmass) if max_airmass not in (None, "", 0, "0") else None,
        "check_csvs": [Path(path) for path in checks] if checks is not None else sibling_check_csvs(Path(body["csv"])),
        "flux_method": str(body.get("flux_method") or "auto"),
        "filter_name": body.get("filter_name") or None,
        "f_min": number("f_min"), "f_max": number("f_max"), "harmonics": number("harmonics", int),
        "detrend": detrend, "clip_sigma": number("clip_sigma"),
        "night_selection": "all" if body.get("night_selection") == "all" else "auto",
        "decorrelate": [str(item) for item in decorrelate],
    }



def write_period_search_product(csv_path: Path, output_dir: Path | None = None, **options) -> dict:
    """Run :func:`analyse` and write the figure, JSON summary and CSV tables."""
    csv_path = Path(csv_path)
    result = analyse(csv_path, **options)
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    png_path = product_dir / "period_search.png"
    json_path = product_dir / "period_search.json"
    detrended_path = product_dir / "period_search_detrended.csv"
    maxima_path = product_dir / "period_search_maxima.csv"
    series: Series = result["series"]
    best: PeriodFit = result["best"]
    _plot(result, png_path, csv_path)
    with detrended_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        phase = ((series.t - best.epoch_max) * best.frequency) % 1.0
        writer.writerow([series.time_label.split()[0].lower(), "diff_mag", "mag_err", "trend_mag", "detrended_mag",
                         "phase_from_max", "frame_fwhm_px", "sky_adu", "frame"])
        for row in zip(series.t, series.mag, series.err, best.trend, series.mag - best.trend, phase,
                       series.fwhm, series.sky, series.frame):
            writer.writerow([f"{row[0]:.6f}", f"{row[1]:.5f}", f"{row[2]:.5f}", f"{row[3]:.5f}", f"{row[4]:.5f}",
                             f"{row[5]:.4f}", f"{row[6]:.3f}", f"{row[7]:.1f}", row[8]])
    with maxima_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cycle", "time_of_maximum", "error_d", "o_minus_c_d", "points"])
        for m in result["maxima"]:
            writer.writerow([m["cycle"], f"{m['bjd_max']:.5f}", f"{m['error_d']:.5f}",
                             f"{m.get('o_minus_c_d', float('nan')):.5f}", m["points"]])
    payload = {
        "csv": str(csv_path.resolve()), "method": "period_search", "plot": str(png_path.resolve()),
        "json": str(json_path.resolve()), "detrended_csv": str(detrended_path.resolve()),
        "maxima_csv": str(maxima_path.resolve()),
        "time_unit": "day", "time_label": series.time_label, "flux_column": series.flux_label,
        "settings": result["settings"],
        "frames": {"used": int(series.t.size), "clipped": series.clipped, "nights": len(nights(series.t))},
        "best": best.as_dict(),
        "periodogram": {"method": "period_search", "peak_frequency": best.frequency, "peak_period": best.period,
                        "peak_power": float(np.interp(best.frequency, result["frequencies"], result["power"]))},
        "false_alarm_probability": result["fap"], "nights": result["nights"],
        "excluded_frames": result["excluded_frames"],
        "aliases": result["aliases"], "per_night": result["per_night"],
        "maxima": result["maxima"], "ephemeris": result["ephemeris"],
        "checks": [{k: v for k, v in c.items() if k not in ("frequencies", "power")} for c in result["checks"]],
        "skipped_checks": result.get("skipped_checks", []),
        "systematics": result["systematics"], "robustness": result["robustness"], "verdict": result["verdict"],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _plot(result: dict, path: Path, csv_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    data_color, model_color, quiet, ink = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b"
    series: Series = result["series"]
    best: PeriodFit = result["best"]
    groups = nights(series.t)
    day0 = float(np.floor(series.t.min()))
    style = {"figure.dpi": 110, "savefig.dpi": 150, "font.family": "serif", "font.size": 10,
             "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        figure = plt.figure(figsize=(12, 12.5))
        grid = GridSpec(4, 2, figure=figure, height_ratios=[1.1, 1.0, 1.0, 1.1], hspace=0.42, wspace=0.22)
        widths = [max(float(np.ptp(series.t[g])), 0.02) for g in groups]
        top = GridSpecFromSubplotSpec(1, len(groups), grid[0, :], width_ratios=widths, wspace=0.05)
        model = best.trend + best.profile((series.t - best.t0) * best.frequency)
        first = None
        for column, g in enumerate(groups):
            ax = figure.add_subplot(top[0, column], sharey=first)
            first = first or ax
            x = series.t[g] - day0
            ax.errorbar(x, series.mag[g], series.err[g], fmt="o", ms=2.5, color=data_color, ecolor="#d5d4cf",
                        elinewidth=0.6, zorder=2)
            ax.plot(x, model[g], color=model_color, lw=1.4, zorder=3, label="trend + periodic model")
            ax.plot(x, best.trend[g], color=quiet, lw=1.0, ls="--", zorder=3, label="night trend")
            ax.set_xlabel(f"{series.time_label} − {day0:.0f}")
            if column:
                ax.tick_params(labelleft=False)
        first.invert_yaxis()
        first.set_ylabel("Δ mag (ensemble)")
        first.legend(loc="lower left", fontsize=8)
        first.set_title(f"{csv_path.parent.name} · {series.flux_label} · {series.t.size} points, "
                        f"{series.clipped} clipped", loc="left", fontsize=10, color=ink)

        ax = figure.add_subplot(grid[1, :])
        ax.plot(result["frequencies"], result["power"], color=data_color, lw=0.8, label="target")
        for check in result["checks"]:
            ax.plot(check["frequencies"], check["power"], color=quiet, lw=0.7, alpha=0.8,
                    label=f"check {check['label']}")
        ax.axvline(best.frequency, color=model_color, lw=1.0, ls="--")
        ax.set_xlabel("Frequency [cycles/day]")
        ax.set_ylabel("Power (χ² reduction)")
        ax.set_xlim(result["frequencies"][0], result["frequencies"][-1])
        peak = float(result["frequencies"][np.argmax(result["power"])])
        ax.set_title(f"Periodogram (sinusoid, trends fitted per night; peak {peak:.2f} c/d) · dashed: "
                     f"{best.frequency:.3f} ± {best.frequency_err:.3f} c/d from the {len(best.coefficients) // 2}-harmonic fit",
                     loc="left", fontsize=10, color=ink)
        ax.legend(loc="upper right", fontsize=8)

        ax = figure.add_subplot(grid[2, 0])
        window = np.abs(result["frequencies"] - best.frequency) < max(1.2, 6 * best.frequency_err)
        ax.plot(result["frequencies"][window], result["power"][window], color=data_color, lw=1.0)
        for rank, alias in enumerate(result["aliases"][:5]):
            f = alias["frequency_c_per_d"]
            if abs(f - best.frequency) < max(1.2, 6 * best.frequency_err):
                ax.axvline(f, color=model_color if rank == 0 else quiet, lw=0.8, ls="--" if rank else "-")
                ax.annotate(f"{f:.3f}\nΔχ² {alias['delta_chi2_scaled']:.0f}", (f, ax.get_ylim()[1] if rank else 0),
                            xycoords=("data", "axes fraction"), xytext=(2, -24 if rank else 4),
                            textcoords="offset points", fontsize=7, color=ink)
        for night in result["per_night"]:
            ax.axvspan(night["frequency_c_per_d"] - night["frequency_err"],
                       night["frequency_c_per_d"] + night["frequency_err"], color=model_color, alpha=0.12, lw=0)
        ax.set_xlabel("Frequency [cycles/day]")
        ax.set_ylabel("Power")
        ax.set_title("Aliases near the peak (shaded: single-night ±1σ)" if len(groups) > 1 else
                     "Near the best frequency (shaded: ±1σ)", loc="left", fontsize=10, color=ink)

        ax = figure.add_subplot(grid[2, 1])
        ax.plot(result["pdm_frequencies"], result["pdm_theta"], color=data_color, lw=0.8)
        ax.axvline(best.frequency, color=model_color, lw=1.0, ls="--")
        ax.set_xlabel("Frequency [cycles/day]")
        ax.set_ylabel("PDM θ (lower is better)")
        ax.set_title("Phase dispersion minimisation (independent check)", loc="left", fontsize=10, color=ink)

        ax = figure.add_subplot(grid[3, 0])
        phase = ((series.t - best.epoch_max) * best.frequency) % 1.0
        detrended = series.mag - best.trend
        bins = np.linspace(0, 1, 21)
        which = np.clip(np.digitize(phase, bins) - 1, 0, 19)
        centres = 0.5 * (bins[:-1] + bins[1:])
        medians = np.array([np.median(detrended[which == b]) if np.any(which == b) else np.nan for b in range(20)])
        grid_phase = np.linspace(0, 1, 400)
        profile = best.profile(grid_phase + (best.epoch_max - best.t0) * best.frequency)
        for shift in (0, 1):
            ax.plot(phase + shift, detrended, "o", ms=2, color="#c9c8c2", zorder=1)
            ax.plot(centres + shift, medians, "o", ms=5, color=data_color, zorder=3)
            ax.plot(grid_phase + shift, profile, color=model_color, lw=1.6, zorder=4)
        ax.invert_yaxis()
        ax.set_xlabel("Phase (0 = maximum light)")
        ax.set_ylabel("Detrended Δ mag")
        ax.set_title(f"P = {best.period:.5f} ± {best.period_err:.5f} d ({best.period * 1440:.2f} min) · "
                     f"{best.full_amplitude:.3f} mag", loc="left", fontsize=10, color=ink)

        ax = figure.add_subplot(grid[3, 1])
        maxima = [m for m in result["maxima"] if "o_minus_c_d" in m]
        if len(maxima) >= 3:
            ax.errorbar([m["cycle"] for m in maxima], [m["o_minus_c_d"] * 1440 for m in maxima],
                        [m["error_d"] * 1440 for m in maxima], fmt="o", ms=4, color=data_color, ecolor=quiet)
            ax.axhline(0, color=quiet, lw=0.8)
            ax.set_xlabel(f"Cycle (E = 0 at {best.epoch_max:.4f})")
            ax.set_ylabel("O − C [min]")
            ephemeris = result.get("ephemeris")
            title = f"Times of maxima ({len(maxima)})"
            if ephemeris and "pdot" in ephemeris:
                title += f" · Pdot = {ephemeris['pdot'] * 1e5:.1f} ± {ephemeris['pdot_err'] * 1e5:.1f} ×10⁻⁵"
            ax.set_title(title, loc="left", fontsize=10, color=ink)
        else:
            lines = ["Times of maxima"] + [f"E = {m['cycle']:+d}:  {m['bjd_max']:.4f} ± {m['error_d'] * 1440:.1f} min"
                                           for m in result["maxima"]]
            lines.append("At least three fully covered cycles are needed for an O − C diagram"
                         if result["maxima"] else "No fully covered cycle")
            ax.text(0.02, 0.9, "\n".join(lines), ha="left", va="top", transform=ax.transAxes, color=ink,
                    fontsize=10, linespacing=1.6)
            ax.set_axis_off()
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(figure)
