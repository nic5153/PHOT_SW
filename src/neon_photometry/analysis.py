from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle
from PIL import Image, ImageDraw
from .plot_axes import axis_offset, time_axis_coordinates, time_segments
from .plot_style import plot_draw, plot_font


BG = "#071019"
GRID = "#1b3941"
TEXT = "#d9e6e8"
MUTED = "#7f9ba1"
TEAL = "#64f5d2"
PINK = "#ff4fd8"
YELLOW = "#ffc857"


def _finite_column(rows: list[dict[str, str]], column: str) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        try:
            values.append(float(row.get(column, "") or "nan"))
        except ValueError:
            values.append(np.nan)
    return np.asarray(values, dtype=np.float64)


FLUX_ERROR_COLUMNS = {
    "relative_aperture_flux": "relative_aperture_flux_err",
    "relative_aperture_detrended_flux": "relative_aperture_detrended_flux_err",
    "relative_psf_flux": "relative_psf_flux_err",
}


def _blended_target(rows: list[dict[str, str]]) -> bool:
    """True when the PSF fit found neighbours sharing the target's light (see pipeline blend check)."""
    for row in rows[:5]:
        try:
            neighbours = float(row.get("target_neighbours") or 0)
        except ValueError:
            neighbours = 0
        if neighbours > 0 and "shared-PSF" in (row.get("psf_method") or ""):
            return True
    return False


def read_photometry_csv(path: Path, flux_method: str = "auto", filter_name: str | None = None) -> tuple[np.ndarray, np.ndarray, str, str]:
    time_values, flux, label, time_label, _ = read_photometry_csv_with_errors(path, flux_method, filter_name)
    return time_values, flux, label, time_label


def read_photometry_csv_with_errors(
    path: Path,
    flux_method: str = "auto",
    filter_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str, str, np.ndarray]:
    """As read_photometry_csv, plus 1-sigma flux errors (NaN where unavailable)."""
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    available_filters = {row.get("filter_name", "") for row in rows}
    if filter_name:
        rows = [row for row in rows if row.get("filter_name", "") == filter_name]
    elif len(available_filters) > 1:
        raise ValueError("Select a single filter for time-series analysis; mixed bandpasses can mimic variability")
    if not rows:
        raise ValueError("Selected photometry CSV/filter contains no measurements")
    jd = _finite_column(rows, "jd")
    time_values = jd if np.isfinite(jd).all() else _finite_column(rows, "index")
    if not np.isfinite(time_values).all():
        time_values = np.arange(1, len(rows) + 1, dtype=np.float64)
    time_label = "Time [JD]" if np.isfinite(jd).all() else "Frame index"
    preferred_columns = (
        ("relative_aperture_detrended_flux", "Detrended aperture flux"),
        ("relative_aperture_flux", "Relative aperture flux"),
        ("relative_psf_flux", "Relative PSF flux"),
    )
    if flux_method == "auto" and _blended_target(rows):
        # The aperture holds neighbour light that dilutes the signal and changes with seeing.
        preferred_columns = (("relative_psf_flux", "Deblended PSF flux (neighbours fitted)"),) + preferred_columns
    methods = {
        "aperture": ("relative_aperture_flux", "Differential aperture flux"),
        "psf": ("relative_psf_flux", "Differential PSF flux"),
        "aperture_detrended": ("relative_aperture_detrended_flux", "Detrended aperture flux"),
        "psf_detrended": ("relative_psf_detrended_flux", "Detrended PSF flux"),
    }
    if flux_method != "auto":
        if flux_method not in methods:
            raise ValueError("Unknown flux measurement method")
        preferred_columns = (methods[flux_method],)
    for column, label in preferred_columns:
        flux = _finite_column(rows, column)
        if np.count_nonzero(np.isfinite(flux)) >= 4:
            error_column = FLUX_ERROR_COLUMNS.get(column)
            errors = _finite_column(rows, error_column) if error_column else np.full(flux.shape, np.nan)
            return time_values, flux, label, time_label, errors
    raise ValueError("Selected photometry CSV has no usable flux column")


def damped_random_walk_fit(
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    fit = np.full(y.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 4:
        return fit, {"tau": float("nan"), "sigma": float("nan"), "mean": float("nan")}
    x_fit = x[finite] - float(np.nanmin(x[finite]))
    y_fit = y[finite]
    mean = float(np.nanmedian(y_fit))
    centered = y_fit - mean
    span = max(float(np.nanmax(x_fit) - np.nanmin(x_fit)), 1e-9)
    tau_grid = np.geomspace(max(span / 80.0, 1e-6), max(span * 2.0, 1e-5), 32)
    best_tau = tau_grid[0]
    best_model = np.full(y_fit.shape, mean)
    best_score = float("inf")
    for tau in tau_grid:
        model = np.zeros(y_fit.shape, dtype=np.float64)
        weight = np.zeros(y_fit.shape, dtype=np.float64)
        for index, x0 in enumerate(x_fit):
            kernel = np.exp(-np.abs(x_fit - x0) / tau)
            model[index] = float(np.sum(kernel * centered) / max(np.sum(kernel), 1e-12))
            weight[index] = float(np.sum(kernel))
        candidate = model + mean
        score = float(np.nanmean((y_fit - candidate) ** 2) + 1e-6 / max(np.nanmean(weight), 1e-12))
        if score < best_score:
            best_score = score
            best_tau = float(tau)
            best_model = candidate
    fit[finite] = best_model
    sigma = float(np.sqrt(max(best_score, 0.0)))
    return fit, {"tau": best_tau, "sigma": sigma, "mean": mean}


def compute_periodogram(
    time_values: np.ndarray,
    flux_values: np.ndarray,
    method: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str]]:
    method = method.lower().replace("-", "_")
    if method not in {"fft", "dft", "lomb_scargle"}:
        raise ValueError(f"Unsupported periodogram method: {method}")
    x = np.asarray(time_values, dtype=np.float64)
    y = np.asarray(flux_values, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 4:
        raise ValueError("At least four finite photometry points are required")
    order = np.argsort(x)
    x = x[order]
    y = y[order] - float(np.nanmean(y))
    x = x - x[0]
    unique, inverse = np.unique(x, return_inverse=True)
    if unique.size < 4:
        raise ValueError("At least four distinct observation times are required")
    if unique.size != x.size:
        y = np.asarray([np.mean(y[inverse == i]) for i in range(unique.size)])
        x = unique
    if np.ptp(y) <= np.finfo(float).eps:
        raise ValueError("Flux is constant; a period cannot be estimated")
    span = float(x[-1] - x[0])
    cadence = float(np.nanmedian(np.diff(x))) if x.size > 1 else 1.0
    cadence = max(abs(cadence), span / max(x.size - 1, 1), 1e-9)
    min_frequency = 1.0 / span
    max_frequency = 0.5 / cadence
    if max_frequency <= min_frequency:
        max_frequency = min_frequency * 2.0
    if method == "fft":
        grid = np.linspace(x[0], x[-1], x.size)
        uniform = np.interp(grid, x, y)
        frequencies = np.fft.rfftfreq(grid.size, d=max(float(grid[1] - grid[0]), 1e-9))
        power = np.abs(np.fft.rfft(uniform)) ** 2
        mask = frequencies > 0
        frequencies = frequencies[mask]
        power = power[mask]
    elif method == "dft":
        frequencies = np.linspace(min_frequency, max_frequency, max(256, x.size * 8))
        phases = np.exp(-2j * np.pi * frequencies[:, None] * (x[None, :] - x[0]))
        power = np.abs(phases @ y) ** 2 / max(float(x.size), 1.0)
    else:
        frequencies = np.linspace(min_frequency, max_frequency, max(256, x.size * 8))
        power = LombScargle(x, y).power(frequencies)
    if frequencies.size == 0 or power.size == 0:
        raise ValueError("Periodogram did not produce any frequency samples")
    peak_index = int(np.nanargmax(power))
    peak_frequency = float(frequencies[peak_index])
    summary = {
        "method": method,
        "peak_frequency": peak_frequency,
        "peak_period": float(1.0 / peak_frequency) if peak_frequency > 0 else float("nan"),
        "peak_power": float(power[peak_index]),
    }
    return frequencies, power, summary


def _plot_series(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple],
    x_label: str,
    y_label: str,
) -> None:
    """Series are (label, x, y, color) or (label, x, y, color, 1-sigma y errors).

    Time series share one x array and go through chart.draw_time_panel (one
    panel per night, round ticks, binned medians); spectra keep a single axis.
    """
    from .chart import LINE_LABELS, draw_time_panel
    shared_x = all(np.array_equal(np.asarray(item[1]), np.asarray(series[0][1]), equal_nan=True) for item in series)
    if shared_x:
        converted = [(item[0], item[2], item[3], item[4] if len(item) > 4 else None) for item in series]
        spectrum = series[0][0].upper() == "POWER"
        draw_time_panel(draw, box, title, converted, np.asarray(series[0][1], dtype=float), x_label, y_label,
                        broken=not spectrum, title_size=26, line_labels=LINE_LABELS | {"POWER"} if spectrum else None)
        return
    draw.rectangle(box, outline=GRID, width=2)
    draw.text((box[0] + 14, box[1] + 11), title, fill=TEAL, font=plot_font(26, True))
    plot = (box[0] + 100, box[1] + 87, box[2] - 24, box[3] - 95)
    draw.line((plot[0], plot[3], plot[2], plot[3]), fill=GRID, width=2)
    draw.line((plot[0], plot[1], plot[0], plot[3]), fill=GRID, width=2)
    all_x = np.concatenate([item[1][np.isfinite(item[1]) & np.isfinite(item[2])] for item in series])
    all_y = np.concatenate([item[2][np.isfinite(item[1]) & np.isfinite(item[2])] for item in series])
    if all_x.size == 0 or all_y.size == 0:
        return
    x_min, x_max = float(np.min(all_x)), float(np.max(all_x))
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    y_pad = max((y_max - y_min) * 0.12, 1e-9)
    y_min -= y_pad
    y_max += y_pad
    draw.text((box[0]+6, plot[1]), f'{y_max:.3g}', fill=MUTED, font=plot_font(19))
    draw.text((box[0]+6, plot[3]-22), f'{y_min:.3g}', fill=MUTED, font=plot_font(19))
    draw.text((plot[0], plot[3]+3), f'{x_min:.5f}', fill=MUTED, font=plot_font(20))
    tick = f'{x_max:.5f}'
    draw.text((plot[2]-draw.textlength(tick, font=plot_font(20)), plot[3]+3), tick, fill=MUTED, font=plot_font(20))
    for index, item in enumerate(series):
        label, x_values, y_values, color = item[:4]
        errors = np.asarray(item[4], dtype=float) if len(item) > 4 and item[4] is not None else np.full(len(y_values), np.nan)
        points = []
        for x, y, error in zip(x_values, y_values, errors):
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            px = plot[0] + (float(x) - x_min) * (plot[2] - plot[0]) / (x_max - x_min)
            py = plot[3] - (float(y) - y_min) * (plot[3] - plot[1]) / (y_max - y_min)
            points.append((px, py))
            if np.isfinite(error) and error > 0:
                half = float(error) * (plot[3] - plot[1]) / (y_max - y_min)
                draw.line((px, max(plot[1], py - half), px, min(plot[3], py + half)), fill=color, width=1)
        for run in _continuous_plot_runs(x_values, y_values):
            line = [(plot[0]+(x_values[i]-x_min)*(plot[2]-plot[0])/(x_max-x_min), plot[3]-(y_values[i]-y_min)*(plot[3]-plot[1])/(y_max-y_min)) for i in run]
            if len(line)>1:
                draw.line(line, fill=color, width=3)
        for px, py in points:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
        draw.text((box[0] + 100 + index * 250, box[3] - 33), label, fill=color, font=plot_font(22))
    draw.text((plot[0], plot[3] + 32), x_label, fill=MUTED, font=plot_font(22))
    draw.text((box[0] + 14, box[1]+49), y_label, fill=TEXT, font=plot_font(22))


def write_periodogram_product(csv_path: Path, method: str, output_dir: Path | None = None, flux_method: str = "auto", filter_name: str | None = None, time_axis: str = "elapsed") -> dict[str, object]:
    time_values, flux_values, flux_label, time_label, flux_errors = read_photometry_csv_with_errors(csv_path, flux_method, filter_name)
    display_time, display_label, origin = time_axis_coordinates(time_values, time_axis, has_jd='JD' in time_label)
    time_unit = 'day' if 'JD' in time_label else 'frame'
    drw_fit, drw_summary = damped_random_walk_fit(time_values, flux_values)
    frequencies, power, periodogram = compute_periodogram(time_values, flux_values, method)
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    method_slug = periodogram["method"]
    image_path = product_dir / f"periodogram_{method_slug}_{time_axis}.png"
    json_path = product_dir / f"periodogram_{method_slug}_{time_axis}.json"
    canvas = Image.new("RGB", (1600, 900), BG)
    draw = plot_draw(canvas, 24)
    draw.text((24, 22), "NEON ASTRO // LIGHT CURVE PERIOD ANALYSIS", fill=TEAL)
    draw.text((24, 50), f"{csv_path.name} // {flux_label}", fill=MUTED)
    _plot_series(
        draw,
        (24, 88, 1576, 430),
        "LIGHT CURVE + DESCRIPTIVE EXPONENTIAL SMOOTHER",
        [
            ("PHOTOMETRY", display_time, flux_values, TEAL, flux_errors),
            ("SMOOTHER", display_time, drw_fit, YELLOW),
        ],
        display_label,
        flux_label + ' [dimensionless]',
    )
    _plot_series(
        draw,
        (24, 462, 1576, 842),
        f"{str(method_slug).upper().replace('_', '-')} PERIODOGRAM",
        [("POWER", frequencies, power, PINK)],
        f"Frequency [cycles/{time_unit}]",
        "Power [dimensionless]",
    )
    draw.text(
        (34, 858),
        f"PEAK FREQUENCY {periodogram['peak_frequency']:.6g} cycles/{time_unit} // PEAK PERIOD {periodogram['peak_period']:.6g} {time_unit} // SMOOTHING TIMESCALE {drw_summary['tau']:.6g} {time_unit}",
        fill=TEXT,
        font=plot_font(19),
    )
    canvas.save(image_path)
    payload = {
        "csv": str(csv_path.resolve()),
        "method": periodogram["method"],
        "plot": str(image_path.resolve()),
        "json": str(json_path.resolve()),
        "flux_column": flux_label,
        "time_label": display_label,
        "time_axis": time_axis,
        "time_origin_jd": origin,
        "time_unit": time_unit,
        "drw": drw_summary,
        "periodogram": periodogram,
        "frequencies": frequencies.tolist(),
        "power": power.tolist(),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _continuous_plot_runs(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Indices for lines that never bridge missing samples or observing gaps."""
    order = np.argsort(x, kind="stable")
    valid = np.isfinite(x[order]) & np.isfinite(y[order])
    spacing = np.diff(x[order][valid])
    positive = spacing[spacing > 0]
    gap = 5 * float(np.median(positive)) if positive.size else float("inf")
    runs, current = [], []
    for index, usable in zip(order, valid):
        if not usable or (current and x[index] - x[current[-1]] > gap):
            if current:
                runs.append(np.asarray(current, dtype=int))
            current = []
        if usable:
            current.append(index)
    if current:
        runs.append(np.asarray(current, dtype=int))
    return runs


def _robust_limits(values: np.ndarray, symmetric: bool = False) -> tuple[float, float]:
    """Axis limits from the 0.5-99.5 percentiles so a few outliers cannot flatten the curve."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return -1.0, 1.0
    low, high = np.percentile(finite, [0.5, 99.5]) if finite.size > 40 else (finite.min(), finite.max())
    if symmetric:
        bound = max(abs(low), abs(high)) * 1.15 or 1e-6
        return -float(bound), float(bound)
    span = (high - low) or max(abs(float(high)) * 0.01, 1e-6)
    return float(low - 0.1 * span), float(high + 0.1 * span)


def _median_bins(x: np.ndarray, y: np.ndarray, target: int = 30):
    """Median bins (x, y, error of the median) for dense nights; None when sparse."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    if x.size < 60:
        return None
    size = max(5, x.size // target)
    centres, medians, errors = [], [], []
    for start in range(0, x.size - size // 2, size):
        bx, by = x[start:start + size], y[start:start + size]
        if by.size < 3:
            continue
        centres.append(np.median(bx))
        medians.append(np.median(by))
        errors.append(1.2533 * 1.4826 * np.median(np.abs(by - np.median(by))) / np.sqrt(by.size))
    return np.array(centres), np.array(medians), np.array(errors)


def _break_marks(axis, side: str) -> None:
    """Diagonal marks where a broken time axis jumps between nights."""
    x = 0.0 if side == "left" else 1.0
    kwargs = dict(transform=axis.transAxes, color="0.3", clip_on=False, linewidth=0.8)
    for y in (0.0, 1.0):
        axis.plot([x - 0.015, x + 0.015], [y - 0.03, y + 0.03], **kwargs)


def write_aas_light_curve_plot(csv_path: Path, output_dir: Path | None = None, flux_method: str = "auto", filter_name: str | None = None, time_axis: str = "elapsed") -> dict[str, object]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        dependency = 'python-dateutil' if exc.name == 'dateutil' else exc.name
        raise ValueError(f"Plotting dependency missing: {dependency}. Install it in the Python environment running NEON, then retry this plot; photometry does not need to be repeated.") from exc

    time_values, flux_values, flux_label, time_label, flux_errors = read_photometry_csv_with_errors(csv_path, flux_method, filter_name)
    display_time, x_axis_label, origin = time_axis_coordinates(time_values, time_axis, has_jd='JD' in time_label)
    time_unit = 'days' if 'JD' in time_label else 'frames'
    drw_fit, drw_summary = damped_random_walk_fit(time_values, flux_values)
    finite = np.isfinite(time_values) & np.isfinite(flux_values)
    if np.count_nonzero(finite) < 4:
        raise ValueError("At least four finite photometry points are required")
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    png_path = product_dir / f"aas_light_curve_{time_axis}.png"
    pdf_path = product_dir / f"aas_light_curve_{time_axis}.pdf"
    y = flux_values[finite]
    y_error = flux_errors[finite]
    y_error = np.where(np.isfinite(y_error) & (y_error > 0), y_error, np.nan)
    has_errors = bool(np.isfinite(y_error).any())
    model = drw_fit[finite]
    x_plot = display_time[finite]
    residual = y - model
    offset, x_axis_title = axis_offset(x_plot, x_axis_label)
    shifted = x_plot - offset
    days = time_unit == 'days'
    segments = time_segments(shifted, min_gap=0.2 if days else None)
    durations = np.array([max(hi - lo, 1e-9) for lo, hi in segments])
    ratios = np.maximum(durations, 0.15 * durations.sum())
    dense = y.size > 300
    with plt.rc_context(
        {
            "figure.figsize": (7.1 if len(segments) == 1 else min(11.0, 4.2 + 2.6 * len(segments)), 4.8),
            "figure.dpi": 220,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.size": 11,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
        }
    ):
        figure, axes = plt.subplots(
            2, len(segments), sharey="row", squeeze=False,
            gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.05, "wspace": 0.06, "width_ratios": ratios},
        )
        curve_limits = _robust_limits(y)
        residual_limits = _robust_limits(residual, symmetric=True)
        for column, (lo, hi) in enumerate(segments):
            ax_curve, ax_residual = axes[0, column], axes[1, column]
            pad = 0.04 * (hi - lo) if hi > lo else 0.02
            inside = (shifted >= lo - pad) & (shifted <= hi + pad)
            xs, ys, es, rs = shifted[inside], y[inside], y_error[inside], residual[inside]
            if has_errors:
                ax_curve.errorbar(xs, ys, yerr=es, fmt="none", ecolor="0.75", elinewidth=0.5, capsize=0, zorder=0)
            ax_curve.scatter(xs, ys, s=4 if dense else 12, color="0.35" if dense else "black", alpha=0.6 if dense else 1.0,
                             linewidths=0, label="Photometry" if column == 0 else None, zorder=1)
            bins = _median_bins(xs, ys)
            if bins is not None:
                ax_curve.errorbar(bins[0], bins[1], yerr=bins[2], fmt="o", color="black", markersize=3.5, elinewidth=1,
                                  capsize=0, zorder=3, label="Binned median" if column == 0 else None)
            model_x = display_time - offset
            for run_index, run in enumerate(_continuous_plot_runs(model_x, drw_fit)):
                part = run[(model_x[run] >= lo - pad) & (model_x[run] <= hi + pad)]
                if part.size > 1:
                    ax_curve.plot(model_x[part], drw_fit[part], color="#b2182b", linewidth=0.9, alpha=0.75, zorder=2,
                                  linestyle="--",
                                  label=(f"Descriptive smoother (τ={drw_summary['tau']:.3g} {time_unit})" if column == 0 and run_index == 0 else None))
            ax_residual.axhline(0.0, color="0.4", linewidth=0.8)
            ax_residual.scatter(xs, rs, s=3 if dense else 9, color="0.3", alpha=0.6 if dense else 1.0, linewidths=0)
            for axis in (ax_curve, ax_residual):
                axis.set_xlim(lo - pad, hi + pad)
                axis.xaxis.set_major_locator(plt.MaxNLocator(3 if len(segments) > 1 else 5, prune="both" if len(segments) > 1 else None))
                axis.minorticks_on()
                axis.tick_params(which="both", top=True, right=column == len(segments) - 1, left=column == 0)
                axis.ticklabel_format(axis='x', style='plain', useOffset=False)
            ax_curve.tick_params(labelbottom=False)
            ax_curve.set_ylim(*curve_limits)
            ax_residual.set_ylim(*residual_limits)
            if column:
                for axis in (ax_curve, ax_residual):
                    axis.spines["left"].set_visible(False)
                    axis.tick_params(labelleft=False)
                    _break_marks(axis, "left")
            if column < len(segments) - 1:
                for axis in (ax_curve, ax_residual):
                    axis.spines["right"].set_visible(False)
                    _break_marks(axis, "right")
        axes[0, 0].set_ylabel(flux_label.replace(" flux", "\nflux") if len(flux_label) > 22 else flux_label)
        axes[1, 0].set_ylabel("Residual")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        # Above the panels, so it never covers a night's data.
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=len(labels), fontsize=8.5,
                      markerscale=1.5, handlelength=1.6, columnspacing=1.6)
        figure.suptitle('Differential light curve' + (f' · {filter_name}' if filter_name else ''), fontsize=13, y=1.0)
        figure.supxlabel(x_axis_title + ("  (one panel per night)" if len(segments) > 1 else ""), fontsize=11, y=0.01)
        figure.align_ylabels(axes[:, 0])
        figure.savefig(png_path, bbox_inches="tight")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return {
        "csv": str(csv_path.resolve()),
        "png": str(png_path.resolve()),
        "pdf": str(pdf_path.resolve()),
        "flux_column": flux_label,
        "time_label": x_axis_label,
        "time_axis": time_axis,
        "time_origin_jd": origin,
        "time_unit": time_unit,
        "drw": drw_summary,
    }
