"""Exoplanet transit fitting: depth, mid-transit time and duration with honest uncertainties.

The transit (quadratic limb darkening, integrated numerically and averaged
over each exposure) is fitted together with the out-of-transit baseline:
a polynomial per night, optionally an airmass term, seeing / sky / position
regressors and separate offsets either side of a meridian flip. Baselines
are compared by BIC. Errors are the formal ones inflated by the red-noise
factor beta (time-averaging) and checked against a residual-permutation
("prayer bead") test; the larger is reported. Check stars are fitted with
the same transit shape and should show no depth, and the depth is
re-measured with the other flux measurement (a blended aperture dilutes
it) and with systematics decorrelated.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .periods import SKY_FLAGS, _column, _flux_choice, independent_checks, nights, skipped_check_notes
from .transit_submission import clean_obscode, write_submission_files

# Quadratic limb darkening (u1, u2) for a Sun-like star (Teff ~5800 K,
# log g 4.5), approximate; set u1/u2 for other stars.
LIMB_DARKENING = {
    "U": (0.80, 0.05), "B": (0.64, 0.16), "V": (0.48, 0.24), "R": (0.39, 0.26), "I": (0.30, 0.27),
    "u": (0.78, 0.07), "g": (0.56, 0.20), "r": (0.42, 0.26), "i": (0.33, 0.27), "z": (0.27, 0.28),
    "CLEAR": (0.42, 0.26), "L": (0.42, 0.26), "LUM": (0.42, 0.26), "CBB": (0.37, 0.27), "EXO": (0.37, 0.27),
}
DEFAULT_LIMB_DARKENING = (0.42, 0.26)
R_SUN_IN_R_JUP = 9.731
DEFAULT_PERIOD_DAYS = 3.0   # shape only depends weakly on P once the duration is fitted
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


# ------------------------------------------------------------------ model

def _intensity(r, u1, u2):
    mu = np.sqrt(np.clip(1.0 - r ** 2, 0.0, 1.0))
    return 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2


def occulted_fraction(z, k: float, u1: float, u2: float) -> np.ndarray:
    """Fraction of the stellar flux hidden by a planet of radius ``k`` (stellar radii) at separation ``z``.

    Integrates the limb-darkened intensity over the stellar radii the planet
    spans, weighting each annulus by the fraction of it inside the planet's
    disk. The partly covered radii are integrated in the angle variable
    r = c - h cos(theta), which removes the square-root behaviour at the
    planet's edges; radii the planet covers completely (when it is over the
    stellar centre) are a separate interval, so no kink is straddled.
    """
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    blocked = np.zeros(z.shape)
    hit = z < 1.0 + k
    if not hit.any() or k <= 0:
        return blocked
    zz = z[hit][:, None]
    total = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
    # Fully covered disk of radii r < k - z.
    full = np.clip(k - zz, 0.0, 1.0)
    r_full = 0.5 * full * (_NODES[None, :] + 1.0)
    inner = np.sum(_intensity(r_full, u1, u2) * 2.0 * np.pi * r_full * 0.5 * full * _WEIGHTS[None, :], axis=1)
    # Partly covered radii between |z - k| and min(z + k, 1).
    lo, hi = np.clip(np.abs(zz - k), 0.0, 1.0), np.clip(zz + k, 0.0, 1.0)
    theta = 0.5 * np.pi * (_NODES[None, :] + 1.0)
    centre, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    r = centre - half * np.cos(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = (r ** 2 + zz ** 2 - k ** 2) / (2.0 * r * zz)
    covered = np.where(zz < 1e-9, 0.0, np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi)
    jacobian = half * np.sin(theta) * 0.5 * np.pi * _WEIGHTS[None, :]
    partial = np.sum(_intensity(r, u1, u2) * covered * 2.0 * np.pi * r * jacobian, axis=1)
    blocked[hit] = (inner + partial) / total
    return blocked


@dataclass(frozen=True)
class Shape:
    """Transit geometry: radius ratio, scaled semi-major axis and impact parameter (circular orbit)."""
    k: float
    a: float
    b: float
    period: float

    @property
    def inclination_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.b / self.a, -1, 1))))

    def duration(self, inner: bool = False) -> float:
        """T14 (or T23 with ``inner``) in days."""
        reach = (1.0 - self.k) if inner else (1.0 + self.k)
        chord = reach ** 2 - self.b ** 2
        if chord <= 0:
            return 0.0
        sin_i = math.sqrt(max(1.0 - (self.b / self.a) ** 2, 1e-12))
        return float(self.period / np.pi * math.asin(min(1.0, math.sqrt(chord) / (self.a * sin_i))))

    @staticmethod
    def from_duration(k: float, t14: float, b: float, period: float) -> "Shape":
        s = math.sin(math.pi * min(t14 / period, 0.49))
        chord = max((1.0 + k) ** 2 - b ** 2, 1e-9)
        return Shape(k, math.sqrt(b ** 2 + chord / s ** 2), b, period)


def transit_flux(t, tc: float, shape: Shape, u1: float, u2: float, exposure_days: float = 0.0,
                 oversample: int = 5) -> np.ndarray:
    """Relative stellar flux (1 out of transit), averaged over the exposure."""
    t = np.asarray(t, dtype=np.float64)
    if exposure_days > 0 and oversample > 1:
        offsets = ((np.arange(oversample) + 0.5) / oversample - 0.5) * exposure_days
        samples = (t[:, None] + offsets[None, :]).ravel()
    else:
        samples, oversample = t, 1
    phase = 2.0 * np.pi * (samples - tc) / shape.period
    cos_i = shape.b / shape.a
    x = shape.a * np.sin(phase)
    y = shape.a * np.cos(phase) * cos_i
    z = np.where(np.cos(phase) > 0, np.hypot(x, y), 1e9)  # only the near side transits
    flux = 1.0 - occulted_fraction(z, shape.k, u1, u2)
    return flux.reshape(-1, oversample).mean(axis=1)


# ------------------------------------------------------------------ data

@dataclass
class TransitData:
    t: np.ndarray            # BJD_TDB (or JD) of exposure midpoints
    flux: np.ndarray         # differential flux, normalised to median 1
    err: np.ndarray
    airmass: np.ndarray
    fwhm: np.ndarray
    sky: np.ndarray
    shift_x: np.ndarray
    shift_y: np.ndarray
    segment: np.ndarray      # meridian-flip segment
    filters: np.ndarray
    frames: list[str]
    exposure_days: float
    label: str
    flux_label: str
    time_label: str
    excluded: dict = field(default_factory=dict)
    clipped: int = 0
    exposure_note: str = ""

    def subset(self, keep: np.ndarray, *, outliers: bool = False) -> "TransitData":
        return replace(self, t=self.t[keep], flux=self.flux[keep], err=self.err[keep], airmass=self.airmass[keep],
                       fwhm=self.fwhm[keep], sky=self.sky[keep], shift_x=self.shift_x[keep],
                       shift_y=self.shift_y[keep], segment=self.segment[keep], filters=self.filters[keep],
                       frames=[f for f, k in zip(self.frames, keep) if k],
                       clipped=self.clipped + (int((~keep).sum()) if outliers else 0))


def read_transit_data(csv_path: Path, flux_method: str = "auto", filter_name: str | None = None, *,
                      exclude_flags=SKY_FLAGS, max_airmass: float | None = None, label: str | None = None,
                      clip_sigma: float = 5.0) -> TransitData:
    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if filter_name:
        rows = [row for row in rows if row.get("filter_name", "") == filter_name]
    if len(rows) < 15:
        raise ValueError("A transit fit needs at least 15 measurements")
    column, error_column, flux_label = _flux_choice(rows, flux_method)
    bjd, jd = _column(rows, "bjd_tdb"), _column(rows, "jd")
    t, time_label = (bjd, "BJD_TDB") if np.isfinite(bjd).sum() >= 0.9 * len(rows) else (jd, "JD (UTC)")
    flux, flux_err = _column(rows, column), _column(rows, error_column)
    ok = np.isfinite(t) & np.isfinite(flux) & (flux > 0)
    ok &= ~np.asarray([row.get("target_saturated") == "True" for row in rows])
    excluded = {}
    flags = np.asarray([row.get("sky_flag") or "" for row in rows])
    for flag in sorted(set(exclude_flags or ())):
        hit = ok & (flags == flag)
        if hit.any():
            excluded[flag] = int(hit.sum())
        ok &= flags != flag
    airmass = _column(rows, "airmass")
    if max_airmass:
        high = ok & np.isfinite(airmass) & (airmass > max_airmass)
        if high.any():
            excluded[f"airmass above {max_airmass:g}"] = int(high.sum())
        ok &= ~high
    if ok.sum() < 15:
        raise ValueError("Fewer than 15 usable measurements remain for a transit fit")
    order = np.nonzero(ok)[0][np.argsort(t[ok])]
    median = float(np.median(flux[order]))
    errors = flux_err[order] / median
    if not (np.isfinite(errors).mean() > 0.9):
        scatter = 1.4826 * np.median(np.abs(np.diff(flux[order] / median))) / np.sqrt(2)
        errors = np.full(order.size, max(scatter, 1e-5))
    errors = np.where(np.isfinite(errors) & (errors > 0), errors, np.nanmedian(errors))
    exposure = _column(rows, "exposure_s")[order]
    cadence = float(np.median(np.diff(t[order]))) if order.size > 1 else 0.0
    if np.isfinite(exposure).any():
        exposure_days, note = float(np.nanmedian(exposure)) / 86400.0, ""
    else:
        exposure_days, note = cadence, "exposure time not in the photometry; the cadence was used for model averaging"
    flipped = _column(rows, "meridian_segment")[order]
    data = TransitData(
        t=t[order], flux=flux[order] / median, err=errors, airmass=airmass[order],
        fwhm=_column(rows, "frame_fwhm")[order], sky=_column(rows, "target_background")[order],
        shift_x=_column(rows, "shift_x")[order], shift_y=_column(rows, "shift_y")[order],
        segment=np.nan_to_num(flipped, nan=0.0).astype(int),
        filters=np.asarray([rows[i].get("filter_name") or "" for i in order]),
        frames=[rows[i].get("frame", "") for i in order], exposure_days=exposure_days,
        label=label or Path(csv_path).parent.name, flux_label=flux_label, time_label=time_label,
        excluded=excluded, exposure_note=note)
    return _clip(data, clip_sigma) if clip_sigma else data


def _clip(data: TransitData, sigma: float) -> TransitData:
    """Drop isolated outliers (cosmic rays, satellites) against a running median; a transit is not isolated."""
    keep = np.ones(data.t.size, bool)
    for idx in nights(data.t):
        values = data.flux[idx]
        running = np.array([np.median(values[max(0, i - 7):i + 8]) for i in range(values.size)])
        residual = values - running
        spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        if spread > 0:
            keep[idx] = np.abs(residual) < sigma * spread
    return data.subset(keep, outliers=True)


# ------------------------------------------------------------------ baseline

@dataclass(frozen=True)
class Baseline:
    degree: int
    airmass: bool
    regressors: tuple = ()

    @property
    def name(self) -> str:
        parts = [f"polynomial degree {self.degree} per night"]
        if self.airmass:
            parts.append("airmass")
        if self.regressors:
            parts.append(" + ".join(self.regressors))
        return ", ".join(parts)


def baseline_columns(data: TransitData, spec: Baseline) -> np.ndarray:
    """Multiplicative baseline terms: per-night polynomials, flip offsets, airmass and regressors."""
    columns = []
    for idx in nights(data.t):
        span = max(float(np.ptp(data.t[idx])), 1e-3)
        middle = float(np.mean(data.t[idx]))
        for power in range(spec.degree + 1):
            column = np.zeros(data.t.size)
            column[idx] = ((data.t[idx] - middle) / span) ** power
            columns.append(column)
    for segment in sorted(set(data.segment.tolist()))[1:]:
        columns.append((data.segment == segment).astype(float))  # meridian flip: a separate offset
    extra = (["airmass"] if spec.airmass else []) + list(spec.regressors)
    for name in extra:
        values = getattr(data, name)
        if np.isfinite(values).all() and np.std(values) > 0:
            columns.append((values - np.mean(values)) / np.std(values))
    return np.column_stack(columns)


# ------------------------------------------------------------------ fit

@dataclass
class TransitFit:
    tc: float
    shape: Shape
    u1: float
    u2: float
    free: tuple
    values: dict
    errors: dict
    coefficients: np.ndarray
    baseline: np.ndarray       # at the data times
    model: np.ndarray          # transit x baseline
    transit: np.ndarray        # transit only
    chi2: float
    points: int
    parameters: int
    spec: Baseline

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.points - self.parameters, 1)

    @property
    def bic(self) -> float:
        return self.chi2 + self.parameters * math.log(self.points)


def _shape_from(params: dict, fixed: dict, period: float) -> Shape:
    k = params["k"]
    if "a" in fixed:
        return Shape(k, fixed["a"], fixed["b"], period)
    b = params.get("b", fixed.get("b", 0.3))
    return Shape.from_duration(k, params["t14"], b, period)


def fit_transit(data: TransitData, spec: Baseline, *, period: float, u1: float, u2: float, start: dict,
                fixed: dict, free=("tc", "k", "t14", "b"), tc_window: float | None = None) -> TransitFit:
    """Least-squares transit x baseline; the baseline coefficients are solved exactly at each step."""
    # A catalogue a/R* and b fix the whole shape, so the duration follows from them.
    free = tuple(name for name in free if name not in fixed and not (name == "t14" and "a" in fixed))
    columns = baseline_columns(data, spec)
    w = 1.0 / data.err
    # Mid-time is fitted as an offset from the start: finite-difference steps
    # are relative to a parameter's size, and a BJD is ~2.5 million days.
    origin = float(start["tc"])
    window = tc_window or 0.1
    bounds = {"tc": (-window, window), "k": (0.005, 0.5), "t14": (0.01, 0.6), "b": (0.0, 0.98)}
    scales = {"tc": 1e-3, "k": 1e-2, "t14": 1e-2, "b": 0.1}
    initial = np.array([np.clip(0.0 if name == "tc" else start[name], bounds[name][0] + 1e-9, bounds[name][1] - 1e-9)
                        for name in free])

    def evaluate(vector):
        params = {**start, **dict(zip(free, vector))}
        if "tc" in free:
            params["tc"] = origin + params["tc"]
        shape = _shape_from(params, fixed, period)
        transit = transit_flux(data.t, params["tc"], shape, u1, u2, data.exposure_days)
        design = transit[:, None] * columns
        coefficients, *_ = np.linalg.lstsq(design * w[:, None], data.flux * w, rcond=None)
        return params, shape, transit, design @ coefficients, coefficients

    def residuals(vector):
        return (data.flux - evaluate(vector)[3]) * w

    steps = {"tc": 1e-5, "k": 1e-4, "t14": 1e-5, "b": 1e-3}
    result = least_squares(residuals, initial, bounds=([bounds[n][0] for n in free], [bounds[n][1] for n in free]),
                           x_scale=[scales[n] for n in free], max_nfev=400,
                           jac=lambda vector: _numeric_jacobian(residuals, vector, [steps[n] for n in free]))
    params, shape, transit, model, coefficients = evaluate(result.x)
    chi2 = float(np.sum(residuals(result.x) ** 2))
    dof = max(data.t.size - len(free) - columns.shape[1], 1)
    # A parameter at a bound (b = 0, where the model only depends on b^2) is
    # held fixed for the covariance; its own error is left undefined.
    lower = np.array([bounds[n][0] for n in free])
    upper = np.array([bounds[n][1] for n in free])
    width = upper - lower
    active = (result.x - lower > 1e-4 * width) & (upper - result.x > 1e-4 * width)
    errors = {name: float("nan") for name in free}
    if active.any():
        jac = result.jac[:, active]
        try:
            covariance = np.linalg.inv(jac.T @ jac) * max(chi2 / dof, 1.0)
            for position, name in enumerate(n for n, a in zip(free, active) if a):
                errors[name] = float(np.sqrt(max(covariance[position, position], 0.0)))
        except np.linalg.LinAlgError:
            pass
    return TransitFit(params["tc"], shape, u1, u2, free, {n: float(params[n]) for n in free}, errors, coefficients,
                      columns @ coefficients, model, transit, chi2, int(data.t.size),
                      len(free) + columns.shape[1], spec)


def _numeric_jacobian(function, vector, steps) -> np.ndarray:
    """Central differences with absolute steps suited to each parameter."""
    columns = []
    for i, step in enumerate(steps):
        up, down = vector.copy(), vector.copy()
        up[i] += step
        down[i] -= step
        columns.append((function(up) - function(down)) / (2 * step))
    return np.column_stack(columns)


def beta_factor(t: np.ndarray, residual: np.ndarray, timescale: float, longest: float | None = None) -> float:
    """Red-noise factor (Winn et al. 2008): binned scatter over the white-noise expectation.

    Bins run from half ``timescale`` (the ingress) up to ``longest`` (half the
    transit, the time over which the depth is averaged); the largest beta is
    kept, since a flexible fit absorbs part of the correlated noise at any
    single scale.
    """
    cadence = float(np.median(np.diff(t))) if t.size > 1 else timescale
    longest = max(longest or 2 * timescale, timescale)
    betas = []
    for span in np.geomspace(0.5 * timescale, longest, 6):
        size = int(round(span / max(cadence, 1e-6)))
        bins = residual.size // max(size, 1)
        if size < 2 or bins < 4:
            continue
        binned = residual[: bins * size].reshape(bins, size).mean(axis=1)
        expected = np.std(residual) / math.sqrt(size) * math.sqrt(bins / (bins - 1))
        betas.append(float(np.std(binned) / expected))
    return max(1.0, float(np.max(betas))) if betas else 1.0


def rms_by_bin(t: np.ndarray, residual: np.ndarray, max_minutes: float = 60.0) -> list[dict]:
    cadence_min = float(np.median(np.diff(t))) * 1440 if t.size > 1 else 1.0
    out = []
    for size in sorted({max(1, int(round(m / max(cadence_min, 1e-3)))) for m in np.geomspace(cadence_min, max_minutes, 12)}):
        bins = residual.size // size
        if bins < 3:
            break
        binned = residual[: bins * size].reshape(bins, size).mean(axis=1)
        out.append({"minutes": size * cadence_min, "rms": float(np.std(binned)),
                    "white": float(np.std(residual) / math.sqrt(size) * math.sqrt(bins / (bins - 1)))})
    return out


def prayer_bead(data: TransitData, fit: TransitFit, *, period, fixed, start, tc_window, shifts: int = 40) -> dict:
    """Refit after cyclically shifting the residuals: the spread of the results includes correlated noise."""
    residual = data.flux - fit.model
    results = {name: [] for name in fit.free}
    count = min(shifts, data.t.size - 1)
    for shift in np.linspace(1, data.t.size - 1, count).astype(int):
        shifted = replace(data, flux=fit.model + np.roll(residual, shift))
        try:
            refit = fit_transit(shifted, fit.spec, period=period, u1=fit.u1, u2=fit.u2,
                                start={**start, **fit.values}, fixed=fixed, free=fit.free, tc_window=tc_window)
        except (ValueError, np.linalg.LinAlgError):
            continue
        for name in fit.free:
            results[name].append(refit.values[name])
    return {name: float(np.std(values)) for name, values in results.items() if len(values) >= 5}


def _box_search(data: TransitData, durations) -> tuple[float, float, float]:
    """Single-event box search on a linearly detrended light curve: (tc, duration, depth)."""
    trend = np.polyval(np.polyfit(data.t - data.t.mean(), data.flux, 1), data.t - data.t.mean())
    flux = data.flux / trend
    best = (float(np.median(data.t)), durations[0], 0.0, -np.inf)
    step = max(float(np.median(np.diff(data.t))), 1.0 / 1440)
    for duration in durations:
        for tc in np.arange(data.t.min() + 0.2 * duration, data.t.max() - 0.2 * duration, step):
            inside = np.abs(data.t - tc) < duration / 2
            if inside.sum() < 5 or (~inside).sum() < 5:
                continue
            depth = float(np.median(flux[~inside]) - np.median(flux[inside]))
            snr = depth / (np.median(data.err) * math.sqrt(1.0 / inside.sum() + 1.0 / (~inside).sum()))
            if snr > best[3]:
                best = (float(tc), float(duration), depth, snr)
    return best[0], best[1], max(best[2], 1e-4)


# ------------------------------------------------------------------ analysis

def limb_darkening_for(filter_name: str | None) -> tuple[float, float]:
    key = (filter_name or "").strip()
    return LIMB_DARKENING.get(key, LIMB_DARKENING.get(key.upper(), DEFAULT_LIMB_DARKENING))


def _contacts(fit: TransitFit) -> dict:
    t14, t23 = fit.shape.duration(), fit.shape.duration(inner=True)
    return {"t1": fit.tc - t14 / 2, "t2": fit.tc - t23 / 2 if t23 else None,
            "t3": fit.tc + t23 / 2 if t23 else None, "t4": fit.tc + t14 / 2}


def _coverage(data: TransitData, fit: TransitFit) -> dict:
    contacts = _contacts(fit)
    before = float(contacts["t1"] - data.t.min()) * 24
    after = float(data.t.max() - contacts["t4"]) * 24
    inside = (data.t >= contacts["t1"]) & (data.t <= contacts["t4"])
    t14 = fit.shape.duration()
    cadence = float(np.median(np.diff(data.t))) if data.t.size > 1 else t14
    return {"baseline_before_h": before, "baseline_after_h": after, "in_transit_points": int(inside.sum()),
            "transit_fraction_covered": float(min(1.0, inside.sum() * cadence / max(t14, 1e-6))),
            "ingress_observed": bool(data.t.min() < contacts["t1"]), "egress_observed": bool(data.t.max() > contacts["t4"])}


def _depth_and_error(fit: TransitFit, k_error: float) -> tuple[float, float]:
    """Observed depth at mid-transit (limb darkening included) and its 1-sigma error."""
    def depth(k):
        return 1.0 - float(transit_flux(np.array([fit.tc]), fit.tc, replace(fit.shape, k=k), fit.u1, fit.u2)[0])
    value = depth(fit.shape.k)
    step = max(1e-4, 0.01 * fit.shape.k)
    slope = (depth(fit.shape.k + step) - depth(fit.shape.k - step)) / (2 * step)
    return value, abs(slope) * k_error


def _model_spread(candidates: list[TransitFit], best: TransitFit) -> dict:
    """Weighted spread of depth, k and mid-time over baselines within delta BIC 10 of the best."""
    usable = [fit for fit in candidates if fit.bic - best.bic < 10]
    weights = np.array([math.exp(-0.5 * (fit.bic - best.bic)) for fit in usable])
    weights /= weights.sum()

    def spread(values):
        values = np.asarray(values, dtype=float)
        mean = float(np.sum(weights * values))
        return float(np.sqrt(np.sum(weights * (values - mean) ** 2)))

    return {"depth": spread([_depth_and_error(fit, 0.0)[0] for fit in usable]),
            "k": spread([fit.shape.k for fit in usable]), "tc": spread([fit.tc for fit in usable]),
            "models": len(usable)}


def check_depth(data: TransitData, fit: TransitFit, spec: Baseline) -> dict:
    """Depth of a check star with the target's transit shape (fixed): should be zero."""
    columns = baseline_columns(data, spec)
    shape = transit_flux(data.t, fit.tc, fit.shape, fit.u1, fit.u2, data.exposure_days)
    profile = (1.0 - shape) / max(1.0 - float(np.min(shape)), 1e-9)  # unit depth
    design = np.column_stack([columns, -profile])
    w = 1.0 / data.err
    coefficients, *_ = np.linalg.lstsq(design * w[:, None], data.flux * w, rcond=None)
    residual = data.flux - design @ coefficients
    chi2 = float(np.sum((residual * w) ** 2))
    covariance = np.linalg.inv((design * w[:, None]).T @ (design * w[:, None])) * max(
        chi2 / max(data.t.size - design.shape[1], 1), 1.0)
    beta = beta_factor(data.t, residual, max(fit.shape.duration() * fit.shape.k / (1 + fit.shape.k), 10 / 1440),
                       fit.shape.duration() / 2)
    scale = float(coefficients[0]) if abs(coefficients[0]) > 1e-6 else 1.0
    depth = float(coefficients[-1]) / scale
    error = float(np.sqrt(covariance[-1, -1])) / abs(scale) * beta
    return {"label": data.label, "points": int(data.t.size), "depth": depth, "depth_err": error,
            "sigma": depth / error if error > 0 else float("nan"), "beta": beta,
            "rms_ppt": float(np.std(residual) * 1000), "detrended": data.flux / (columns @ coefficients[:-1]),
            "t": data.t, "model": 1.0 - depth * profile}


def _initial(data: TransitData, ephemeris: dict, t14_guess: float | None) -> tuple[float, float, float, float | None]:
    """Starting tc, duration, depth and the allowed tc window."""
    period, t0 = ephemeris.get("period"), ephemeris.get("t0")
    if period and t0:
        epoch = round((float(np.median(data.t)) - t0) / period)
        predicted = t0 + epoch * period
        duration = t14_guess or 0.1
        _, _, depth = _box_search(data, [duration])
        return predicted, duration, depth, max(duration, 0.06)
    durations = [t14_guess] if t14_guess else [1 / 24, 1.5 / 24, 2 / 24, 3 / 24, 4 / 24, 5 / 24]
    tc, duration, depth = _box_search(data, durations)
    return tc, duration, depth, max(duration, 0.06)


def analyse_transit(csv_path: Path, *, check_csvs=(), flux_method: str = "auto", filter_name: str | None = None,
                    period: float | None = None, t0: float | None = None, t14_hours: float | None = None,
                    a_rs: float | None = None, impact: float | None = None, expected_depth_ppt: float | None = None,
                    stellar_radius: float | None = None, u1: float | None = None, u2: float | None = None,
                    baseline: str = "auto", airmass: str = "auto", decorrelate=(), exclude_flags=SKY_FLAGS,
                    max_airmass: float | None = None, prayer_bead_shifts: int = 40, planet: str | None = None,
                    period_err: float | None = None, t0_err: float | None = None) -> dict:
    data = read_transit_data(Path(csv_path), flux_method, filter_name, exclude_flags=exclude_flags,
                             max_airmass=max_airmass)
    notes = []
    if len(set(data.filters.tolist())) > 1 and not filter_name:
        raise ValueError("Select one filter for the transit fit; depths can differ between bandpasses")
    default_u = limb_darkening_for(data.filters[0] if data.filters.size else None)
    u1 = float(u1) if u1 is not None else default_u[0]
    u2 = float(u2) if u2 is not None else default_u[1]
    if period is None:
        notes.append(f"No period given: the orbit is assumed {DEFAULT_PERIOD_DAYS:g} d for the transit shape "
                     "(depth and mid-time barely depend on it once the duration is fitted)")
    period = float(period or DEFAULT_PERIOD_DAYS)
    if len(nights(data.t)) > 1:
        notes.append("The data span several nights; the transit nearest the middle of the data is fitted, with a "
                     "baseline per night. Fit each transit night on its own for per-epoch depths and times")
    ephemeris = {"period": period if t0 else None, "t0": t0}
    tc, duration, depth, tc_window = _initial(data, ephemeris, (t14_hours / 24) if t14_hours else None)
    fixed: dict = {}
    if a_rs and impact is not None:
        fixed = {"a": float(a_rs), "b": float(impact)}
        notes.append(f"Transit shape fixed from the catalogue (a/R* {a_rs:g}, b {impact:g}); depth and mid-time fitted")
    elif impact is not None:
        fixed = {"b": float(impact)}
    start = {"tc": tc, "k": math.sqrt(depth), "t14": duration, "b": float(impact) if impact is not None else 0.3}

    # Baseline candidates compared by BIC.
    has_airmass = np.isfinite(data.airmass).all() and np.ptp(data.airmass) > 0.02
    degrees = [0, 1, 2] if baseline == "auto" else [int(baseline)]
    airmass_options = ([False, True] if has_airmass else [False]) if airmass == "auto" else (
        [airmass == "on" and has_airmass])
    candidates = []
    for degree in degrees:
        for use_airmass in airmass_options:
            spec = Baseline(degree, use_airmass, tuple(decorrelate or ()))
            try:
                candidates.append(fit_transit(data, spec, period=period, u1=u1, u2=u2, start=start, fixed=fixed,
                                              tc_window=tc_window))
            except (ValueError, np.linalg.LinAlgError):
                continue
    if not candidates:
        raise ValueError("The transit model could not be fitted to this light curve")
    candidates.sort(key=lambda fit: fit.bic)
    best = candidates[0]
    model_table = [{"baseline": fit.spec.name, "bic": fit.bic, "delta_bic": fit.bic - best.bic,
                    "reduced_chi2": fit.reduced_chi2, "k": fit.shape.k} for fit in candidates]

    residual = data.flux - best.model
    ingress = max(best.shape.duration() - best.shape.duration(inner=True), 2 * best.shape.duration() * best.shape.k)
    beta = beta_factor(data.t, residual, max(ingress / 2, 10 / 1440), best.shape.duration() / 2)
    bead = prayer_bead(data, best, period=period, fixed=fixed, start=start, tc_window=tc_window,
                       shifts=prayer_bead_shifts) if prayer_bead_shifts else {}
    errors = {name: float(np.nanmax([best.errors[name] * beta, bead.get(name, np.nan)]))
              if np.isfinite([best.errors[name], bead.get(name, np.nan)]).any() else float("nan")
              for name in best.free}
    depth, depth_err = _depth_and_error(best, errors.get("k", float("nan")))
    # Baseline-model uncertainty: the spread between nearly-as-good baselines
    # (weights exp(-delta BIC / 2)) is added to the statistical error.
    model_spread = _model_spread(candidates, best)
    depth_err = math.hypot(depth_err, model_spread["depth"])
    if "k" in errors:
        errors["k"] = math.hypot(errors["k"], model_spread["k"])
    if "tc" in errors:
        errors["tc"] = math.hypot(errors["tc"], model_spread["tc"])
    k = best.shape.k
    result = {
        "data": data, "fit": best, "candidates": candidates, "beta": beta, "prayer_bead": bead,
        "model_spread": model_spread,
        "errors": errors, "notes": notes, "ephemeris": {"period": period, "t0": t0, "period_err": period_err,
                                                      "t0_err": t0_err, "planet": planet},
        "summary": {
            "planet": planet, "target": data.label, "flux": data.flux_label, "filter": str(data.filters[0]),
            "points": int(data.t.size), "clipped": data.clipped, "excluded_frames": data.excluded,
            "tc": best.tc, "tc_err": errors.get("tc"), "depth_ppt": depth * 1000,
            "depth_err_ppt": depth_err * 1000, "depth_mmag": -2500 * math.log10(max(1 - depth, 1e-9)),
            "rp_rs": k, "rp_rs_err": errors.get("k"), "rp_rs_squared_ppt": k * k * 1000,
            "t14_hours": best.shape.duration() * 24,
            "t14_err_hours": errors["t14"] * 24 if "t14" in errors else None,
            "t23_hours": best.shape.duration(inner=True) * 24, "impact_parameter": best.shape.b,
            "impact_parameter_err": errors.get("b"), "a_rs": best.shape.a, "inclination_deg": best.shape.inclination_deg,
            "limb_darkening": [u1, u2], "baseline": best.spec.name, "beta": beta,
            "rms_ppt": float(np.std(residual) * 1000), "reduced_chi2": best.reduced_chi2,
            "exposure_s": data.exposure_days * 86400, "shape": "fixed from the catalogue" if "a" in fixed else "fitted",
        },
        "model_table": model_table, "coverage": _coverage(data, best), "contacts": _contacts(best),
        "rms_by_bin": rms_by_bin(data.t, residual),
    }
    summary = result["summary"]
    summary["depth_snr"] = depth / depth_err if depth_err > 0 else float("nan")
    if stellar_radius:
        summary["stellar_radius_rsun"] = float(stellar_radius)
        summary["rp_rjup"] = k * stellar_radius * R_SUN_IN_R_JUP
        summary["rp_rjup_err"] = (errors.get("k") or 0.0) * stellar_radius * R_SUN_IN_R_JUP
    if t0 and period:
        epoch = round((best.tc - t0) / period)
        predicted = t0 + epoch * period
        predicted_err = math.hypot(t0_err or 0.0, abs(epoch) * (period_err or 0.0))
        summary.update({"epoch": int(epoch), "predicted_tc": predicted, "predicted_tc_err": predicted_err,
                        "o_minus_c_min": (best.tc - predicted) * 1440,
                        "o_minus_c_err_min": math.hypot(errors.get("tc") or 0.0, predicted_err) * 1440})
    if expected_depth_ppt:
        summary["expected_depth_ppt"] = float(expected_depth_ppt)
        summary["depth_difference_sigma"] = (summary["depth_ppt"] - expected_depth_ppt) / max(summary["depth_err_ppt"], 1e-9)

    # Null tests and robustness.
    checks = []
    check_csvs, result["skipped_checks"] = independent_checks(csv_path, check_csvs)
    for path in check_csvs:
        try:
            check = read_transit_data(Path(path), "psf" if "PSF" in data.flux_label else "aperture", filter_name,
                                      exclude_flags=exclude_flags, max_airmass=max_airmass)
        except (ValueError, OSError, KeyError):
            continue
        inside = (check.t >= data.t.min() - 0.01) & (check.t <= data.t.max() + 0.01)
        if inside.sum() >= 15:
            checks.append({**check_depth(check.subset(inside), best, best.spec), "csv": str(Path(path).resolve())})
    result["checks"] = checks
    result["robustness"] = _robustness(Path(csv_path), data, best, period, u1, u2, start, fixed, tc_window,
                                       filter_name, exclude_flags, max_airmass)
    result["verdict"] = _verdict(result)
    return result


def _robustness(csv_path, data, best, period, u1, u2, start, fixed, tc_window, filter_name, exclude_flags,
                max_airmass) -> list[dict]:
    variants = []
    regressors = ("fwhm", "sky", "shift_x", "shift_y")
    if set(best.spec.regressors) != set(regressors):
        variants.append(("seeing, sky and position decorrelated", data, replace(best.spec, regressors=regressors)))
    other = "aperture" if "PSF" in data.flux_label else "psf"
    try:
        alternative = read_transit_data(csv_path, other, filter_name, exclude_flags=exclude_flags,
                                        max_airmass=max_airmass)
        variants.append((alternative.flux_label, alternative, best.spec))
    except (ValueError, OSError, KeyError):
        pass
    out = []
    reference = {**start, **best.values}
    for label, variant_data, spec in variants:
        try:
            fit = fit_transit(variant_data, spec, period=period, u1=u1, u2=u2, start=reference, fixed=fixed,
                              tc_window=tc_window)
        except (ValueError, np.linalg.LinAlgError):
            continue
        depth, _ = _depth_and_error(fit, 0.0)
        main_depth, _ = _depth_and_error(best, 0.0)
        out.append({"variant": label, "depth_ppt": depth * 1000, "depth_ratio": depth / max(main_depth, 1e-9),
                    "tc": fit.tc, "tc_shift_min": (fit.tc - best.tc) * 1440, "rp_rs": fit.shape.k})
    return out


def _verdict(result: dict) -> list[str]:
    s, coverage = result["summary"], result["coverage"]
    notes = list(result["notes"])
    notes.insert(0, f"Depth {s['depth_ppt']:.2f} ± {s['depth_err_ppt']:.2f} ppt ({s['depth_mmag']:.1f} mmag, "
                    f"{s['depth_snr']:.0f} sigma); Rp/R* = {s['rp_rs']:.4f} ± {s['rp_rs_err'] or float('nan'):.4f}")
    tc_err = s.get("tc_err")
    notes.insert(1, f"Mid-transit {s['tc']:.5f} {result['data'].time_label} ± "
                    f"{(tc_err or float('nan')) * 1440:.1f} min; duration T14 {s['t14_hours']:.2f} h")
    if "o_minus_c_min" in s:
        notes.append(f"O − C = {s['o_minus_c_min']:+.1f} ± {s['o_minus_c_err_min']:.1f} min against the ephemeris "
                     f"(epoch {s['epoch']})")
    if "depth_difference_sigma" in s:
        sigma = s["depth_difference_sigma"]
        text = (f"Depth vs the expected {s['expected_depth_ppt']:.2f} ppt: {sigma:+.1f} sigma")
        if sigma < -3:
            text += " — shallower than expected: light from a neighbour in the aperture (dilution), the wrong star, or a false positive"
        elif sigma > 3:
            text += " — deeper than expected: check comparison stars and the baseline model"
        notes.append(text)
    if not coverage["ingress_observed"] or not coverage["egress_observed"]:
        notes.append("WARNING: partial transit (" + ("no ingress" if not coverage["ingress_observed"] else "no egress")
                     + "): depth and duration depend on the assumed shape and baseline")
    elif min(coverage["baseline_before_h"], coverage["baseline_after_h"]) < 0.5:
        notes.append(f"WARNING: little out-of-transit baseline ({coverage['baseline_before_h']:.1f} h before, "
                     f"{coverage['baseline_after_h']:.1f} h after); 1 h or more on each side constrains the baseline")
    spread = result.get("model_spread", {})
    if s["beta"] > 1.2:
        notes.append(f"WARNING: correlated noise is significant (beta {s['beta']:.2f}). Even with this correction, "
                     "simulations show quoted errors can be optimistic by 30–60% at this level; treat differences "
                     "under 3 sigma with care, or confirm with another transit")
    notes.append(f"Errors include red noise (beta {s['beta']:.2f}"
                 + (", checked by residual permutation" if result["prayer_bead"] else "") + ")"
                 + (f" and the spread over {spread['models']} plausible baselines ({spread['depth'] * 1000:.2f} ppt)"
                    if spread.get("models", 0) > 1 else ""))
    if s["shape"] == "fitted" and "b" in result["fit"].free:
        b_err = s["impact_parameter_err"]
        b_text = (f"{s['impact_parameter']:.2f} ± {b_err:.2f}" if b_err is not None and np.isfinite(b_err)
                  else f"{s['impact_parameter']:.2f} (at its limit)")
        notes.append(f"Impact parameter b = {b_text} is weakly constrained from the ground; give a/R* and b from "
                     "the literature to fix the shape")
    if len(result["model_table"]) > 1:
        runner = result["model_table"][1]
        notes.append(f"Baseline: {s['baseline']} (next best, {runner['baseline']}, ΔBIC {runner['delta_bic']:.1f})")
    for check in result["checks"]:
        status = "passes" if abs(check["sigma"]) < 3 else "FAILS"
        notes.append(f"Check star {check['label']} {status} the null test: depth {check['depth'] * 1000:+.2f} ± "
                     f"{check['depth_err'] * 1000:.2f} ppt with the same transit shape")
    notes.extend(skipped_check_notes(result))
    for variant in result["robustness"]:
        notes.append(f"With {variant['variant']}: depth {variant['depth_ppt']:.2f} ppt ({variant['depth_ratio']:.0%} of "
                     f"the main result), mid-time shift {variant['tc_shift_min']:+.1f} min")
        if "aperture" in variant["variant"] and variant["depth_ratio"] < 0.9:
            notes.append("The aperture depth is shallower: neighbours' light in the aperture dilutes the transit; "
                         "the deblended PSF depth is the undiluted one")
    if s["excluded_frames"]:
        notes.append("Frames left out by sky conditions: " + ", ".join(f"{n} {k}" for k, n in s["excluded_frames"].items()))
    if result["data"].exposure_note:
        notes.append(result["data"].exposure_note)
    return notes


# ------------------------------------------------------------------ catalogue

def lookup_planet(name: str) -> dict:
    """Ephemeris and geometry from the NASA Exoplanet Archive (only the planet name is sent)."""
    from .survey_catalogs import ENDPOINTS, _fetch
    clean = name.strip().replace("'", "")
    if not clean:
        raise ValueError("Give a planet name, e.g. HAT-P-32 b")
    columns = ("pl_name,pl_orbper,pl_orbpererr1,pl_tranmid,pl_tranmiderr1,pl_trandur,pl_trandep,pl_ratror,"
               "pl_ratdor,pl_imppar,pl_orbincl,st_rad,st_teff,st_logg,sy_vmag,ra,dec")
    # An exact name uses the archive's index; the case-insensitive match is the slow fallback.
    for condition in (f"pl_name = '{clean}'", f"lower(pl_name) = lower('{clean}')"):
        data = _fetch(ENDPOINTS["exoplanet_archive"],
                      {"query": f"select {columns} from pscomppars where {condition}", "format": "json"}, timeout=60)
        rows = json.loads(data)
        if rows:
            return planet_parameters(rows[0])
    raise ValueError(f"{name} is not in the NASA Exoplanet Archive composite table")


def planet_parameters(row: dict) -> dict:
    """Archive row -> fit inputs (missing values stay None)."""
    def value(key):
        item = row.get(key)
        return float(item) if item not in (None, "") else None

    impact = value("pl_imppar")
    a_rs, inclination = value("pl_ratdor"), value("pl_orbincl")
    if impact is None and a_rs and inclination:
        impact = a_rs * math.cos(math.radians(inclination))
    depth = value("pl_trandep")  # percent
    if depth is None and value("pl_ratror"):
        depth = 100 * value("pl_ratror") ** 2
    return {"planet": row.get("pl_name"), "period": value("pl_orbper"), "period_err": value("pl_orbpererr1"),
            "t0": value("pl_tranmid"), "t0_err": value("pl_tranmiderr1"), "t14_hours": value("pl_trandur"),
            "expected_depth_ppt": round(depth * 10, 4) if depth is not None else None, "a_rs": a_rs, "impact": impact,
            "stellar_radius": value("st_rad"), "teff": value("st_teff"), "vmag": value("sy_vmag"),
            "ra": value("ra"), "dec": value("dec"), "source": "NASA Exoplanet Archive (pscomppars)"}


# ------------------------------------------------------------------ products

def transit_options(body: dict) -> dict:
    """Validated keyword options for :func:`write_transit_product` from a request or the CLI."""
    from .periods import sibling_check_csvs

    def number(key):
        item = body.get(key)
        return None if item in (None, "") else float(item)

    baseline = str(body.get("baseline") or "auto")
    if baseline not in ("auto", "0", "1", "2"):
        raise ValueError("Baseline must be auto or a polynomial degree 0-2")
    airmass = str(body.get("airmass") or "auto")
    if airmass not in ("auto", "on", "off"):
        raise ValueError("Airmass term must be auto, on or off")
    flags = body.get("exclude_flags")
    flags = list(SKY_FLAGS) if flags is None else ([f for f in flags.split(",") if f] if isinstance(flags, str) else list(flags))
    decorrelate = body.get("decorrelate") or []
    if isinstance(decorrelate, str):
        decorrelate = [d for d in decorrelate.split(",") if d]
    unknown = set(decorrelate) - {"fwhm", "sky", "shift_x", "shift_y"}
    if unknown:
        raise ValueError(f"Cannot decorrelate against {', '.join(sorted(unknown))}")
    checks = body.get("check_csvs")
    options = {
        "check_csvs": [Path(p) for p in checks] if checks is not None else sibling_check_csvs(Path(body["csv"])),
        "flux_method": str(body.get("flux_method") or "auto"), "filter_name": body.get("filter_name") or None,
        "baseline": baseline, "airmass": airmass, "decorrelate": list(decorrelate), "exclude_flags": flags,
        "planet": body.get("planet") or None,
        "obscode": clean_obscode(body.get("obscode")),
        "aavso_filter": str(body.get("aavso_filter") or "").strip().upper() or None,
        "cmos": body.get("cmos") is not False and str(body.get("cmos")).lower() not in ("false", "0", "no"),
    }
    for key in ("period", "t0", "t14_hours", "a_rs", "impact", "expected_depth_ppt", "stellar_radius", "u1", "u2",
                "max_airmass", "period_err", "t0_err"):
        options[key] = number(key)
    if options["impact"] is not None and not 0 <= options["impact"] < 1.5:
        raise ValueError("The impact parameter must be between 0 and 1.5")
    return options


def write_transit_product(csv_path: Path, output_dir: Path | None = None, *, obscode: str | None = None,
                          aavso_filter: str | None = None, cmos: bool = True, **options) -> dict:
    """Fit, figure, detrended table and the database submission files with their readiness report."""
    csv_path = Path(csv_path)
    result = analyse_transit(csv_path, **options)
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    png, js, table = (product_dir / "transit_fit.png", product_dir / "transit_fit.json",
                      product_dir / "transit_fit_detrended.csv")
    _plot(result, png)
    data, fit = result["data"], result["fit"]
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([data.time_label.split()[0].lower(), "rel_flux", "rel_flux_err", "baseline", "detrended_flux",
                         "transit_model", "residual", "airmass", "frame"])
        for row in zip(data.t, data.flux, data.err, fit.baseline, data.flux / fit.baseline, fit.transit,
                       data.flux - fit.model, data.airmass, data.frames):
            writer.writerow([f"{row[0]:.6f}", f"{row[1]:.6f}", f"{row[2]:.6f}", f"{row[3]:.6f}", f"{row[4]:.6f}",
                             f"{row[5]:.6f}", f"{row[6]:.6f}", f"{row[7]:.4f}", row[8]])
    summary = result["summary"]
    payload = {
        "csv": str(csv_path.resolve()), "method": "transit_fit", "plot": str(png.resolve()), "json": str(js.resolve()),
        "detrended_csv": str(table.resolve()), "time_unit": "day", "time_label": data.time_label,
        "flux_column": data.flux_label, "summary": summary, "coverage": result["coverage"],
        "contacts": result["contacts"], "model_table": result["model_table"], "beta": result["beta"],
        "prayer_bead": result["prayer_bead"], "rms_by_bin": result["rms_by_bin"],
        "checks": [{k: v for k, v in c.items() if k not in ("detrended", "t", "model")} for c in result["checks"]],
        "skipped_checks": result.get("skipped_checks", []),
        "robustness": result["robustness"], "ephemeris": result["ephemeris"], "verdict": result["verdict"],
        "periodogram": {"method": "transit_fit", "peak_frequency": None, "peak_period": None},
        "submission": write_submission_files(result, csv_path, product_dir, obscode=obscode, aavso_filter=aavso_filter,
                                             cmos=cmos),
    }
    js.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return json.loads(json.dumps(payload, default=_json_default))


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def _plot(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    data, fit, s = result["data"], result["fit"], result["summary"]
    blue, orange, quiet, ink = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b"
    style = {"font.family": "serif", "font.size": 10, "axes.linewidth": 0.8, "xtick.direction": "in",
             "ytick.direction": "in", "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False}
    t_ref = math.floor(float(np.min(data.t)))
    hours = (data.t - fit.tc) * 24
    detrended = data.flux / fit.baseline
    residual = (data.flux - fit.model) / fit.baseline
    bin_minutes = max(5.0, min(15.0, s["t14_hours"] * 60 / 12))
    edges = np.arange(hours.min(), hours.max() + bin_minutes / 60, bin_minutes / 60)
    which = np.digitize(hours, edges) - 1

    def binned(values):
        centres, means, errors = [], [], []
        for b in range(len(edges) - 1):
            inside = which == b
            if inside.sum() >= 3:
                centres.append(hours[inside].mean())
                means.append(values[inside].mean())
                errors.append(values[inside].std() / math.sqrt(inside.sum()))
        return np.array(centres), np.array(means), np.array(errors)

    fine = np.linspace(data.t.min(), data.t.max(), 1500)
    fine_model = transit_flux(fine, fit.tc, fit.shape, fit.u1, fit.u2, data.exposure_days)
    contacts = result["contacts"]
    with plt.rc_context(style):
        figure = plt.figure(figsize=(12, 13.5))
        grid = GridSpec(4, 2, figure=figure, height_ratios=[1.0, 1.25, 0.8, 1.0], hspace=0.42, wspace=0.22,
                        top=0.95, bottom=0.04, left=0.08, right=0.98)
        title = s.get("planet") or data.label
        figure.text(0.08, 0.975, f"{title} · transit fit · {data.flux_label} · filter {s['filter'] or '—'}",
                    ha="left", fontsize=12, color=ink)

        ax = figure.add_subplot(grid[0, :])
        ax.errorbar(hours, data.flux, data.err, fmt="o", ms=2.5, color=blue, ecolor="#d5d4cf", elinewidth=0.6)
        ax.plot(hours, fit.model, color=orange, lw=1.4, label="transit × baseline")
        ax.plot(hours, fit.baseline, color=quiet, lw=1.0, ls="--", label=f"baseline ({s['baseline']})")
        ax.set_ylabel("Relative flux")
        ax.set_title(f"Raw differential flux · {s['points']} points ({s['clipped']} clipped)", loc="left", fontsize=10)
        ax.legend(loc="lower left", fontsize=8)

        ax = figure.add_subplot(grid[1, :])
        ax.plot(hours, detrended, "o", ms=2.5, color="#b8c9e6", zorder=1, label="detrended")
        centres, means, errors = binned(detrended)
        ax.errorbar(centres, means, errors, fmt="o", ms=5, color=blue, zorder=3, label=f"{bin_minutes:.0f}-min bins")
        ax.plot((fine - fit.tc) * 24, fine_model, color=orange, lw=1.8, zorder=4, label="transit model")
        for key in ("t1", "t2", "t3", "t4"):
            if contacts.get(key):
                ax.axvline((contacts[key] - fit.tc) * 24, color=quiet, lw=0.7, ls=":")
        if "predicted_tc" in s:
            centre = (s["predicted_tc"] - fit.tc) * 24
            width = max(s.get("predicted_tc_err") or 0.0, 1 / 1440) * 24
            ax.axvspan(centre - width, centre + width, color=orange, alpha=0.12, lw=0, label="predicted mid-transit ±1σ")
        ax.set_ylabel("Detrended flux")
        ax.set_title(f"Depth {s['depth_ppt']:.2f} ± {s['depth_err_ppt']:.2f} ppt · Rp/R* {s['rp_rs']:.4f} · "
                     f"T14 {s['t14_hours']:.2f} h · Tc {s['tc']:.5f} ± {(s['tc_err'] or 0) * 1440:.1f} min",
                     loc="left", fontsize=10)
        ax.legend(loc="lower left", fontsize=8, ncol=2)

        ax = figure.add_subplot(grid[2, 0])
        ax.plot(hours, residual * 1000, "o", ms=2.2, color="#b8c9e6")
        centres, means, errors = binned(residual * 1000)
        ax.errorbar(centres, means, errors, fmt="o", ms=4, color=blue)
        ax.axhline(0, color=quiet, lw=0.8)
        ax.set_xlabel("Hours from mid-transit")
        ax.set_ylabel("Residual [ppt]")
        ax.set_title(f"Residuals · RMS {s['rms_ppt']:.2f} ppt", loc="left", fontsize=10)

        ax = figure.add_subplot(grid[2, 1])
        bins = result["rms_by_bin"]
        if bins:
            from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
            ax.loglog([b["minutes"] for b in bins], [b["rms"] * 1000 for b in bins], "o-", color=blue, ms=4,
                      label="binned residuals")
            ax.loglog([b["minutes"] for b in bins], [b["white"] * 1000 for b in bins], "--", color=quiet,
                      label="white noise")
            ax.legend(fontsize=8)
            # Plain minutes and ppt rather than powers of ten.
            ax.xaxis.set_major_locator(FixedLocator([m for m in (1, 2, 5, 10, 20, 30, 60)
                                                     if bins[0]["minutes"] * 0.8 <= m <= bins[-1]["minutes"] * 1.2]))
            values = [b["rms"] * 1000 for b in bins] + [b["white"] * 1000 for b in bins]
            ax.yaxis.set_major_locator(FixedLocator([v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
                                                     if min(values) * 0.8 <= v <= max(values) * 1.2]))
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(ScalarFormatter())
                axis.set_minor_locator(NullLocator())
                axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Bin size [min]")
        ax.set_ylabel("RMS [ppt]")
        ax.set_title(f"Correlated noise · β = {result['beta']:.2f}", loc="left", fontsize=10)

        ax = figure.add_subplot(grid[3, 0])
        offset = 0.0
        for check in result["checks"]:
            ch = (check["t"] - fit.tc) * 24
            ax.plot(ch, check["detrended"] + offset, "o", ms=2, color="#b8c9e6")
            ax.plot(ch, check["model"] + offset, color=orange, lw=1.2)
            ax.text(ch.max(), 1 + offset + 0.002, f"{check['label']}: {check['depth'] * 1000:+.2f} ± "
                    f"{check['depth_err'] * 1000:.2f} ppt", ha="right", fontsize=8, color=ink)
            offset -= max(4 * check["rms_ppt"] / 1000, 0.01)
        if not result["checks"]:
            ax.text(0.5, 0.5, "No check stars in this run", ha="center", va="center", transform=ax.transAxes,
                    color=quiet)
        ax.set_xlabel("Hours from mid-transit")
        ax.set_ylabel("Detrended flux (offset)")
        ax.set_title("Check stars with the same transit shape (should be flat)", loc="left", fontsize=10)

        ax = figure.add_subplot(grid[3, 1])
        ax.set_axis_off()
        lines = [line for line in result["verdict"]][:12]
        wrapped = []
        for line in lines:
            words, current = line.split(), ""
            for word in words:
                if len(current) + len(word) > 70:
                    wrapped.append(current)
                    current = "   " + word
                else:
                    current = (current + " " + word).strip() if current else word
            wrapped.append(current)
        ax.text(0.0, 1.0, "\n".join(wrapped[:30]), va="top", ha="left", fontsize=8, color=ink, family="serif",
                transform=ax.transAxes, linespacing=1.35)
        for axis in figure.axes[:3]:
            axis.set_xlim(hours.min() - 0.1, hours.max() + 0.1)
        figure.axes[0].set_xlabel(f"Hours from mid-transit (Tc = {s['tc']:.5f}; data start {t_ref})")
        figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(figure)
