from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle
from PIL import Image, ImageDraw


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


def read_photometry_csv(path: Path) -> tuple[np.ndarray, np.ndarray, str, str]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Selected photometry CSV contains no measurements")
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
    for column, label in preferred_columns:
        flux = _finite_column(rows, column)
        if np.count_nonzero(np.isfinite(flux)) >= 4:
            return time_values, flux, label, time_label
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
    span = max(float(np.nanmax(x_fit) - np.nanmin(x_fit)), 1.0)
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
    span = max(float(x[-1] - x[0]), 1.0)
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
    series: list[tuple[str, np.ndarray, np.ndarray, str]],
    x_label: str,
    y_label: str,
) -> None:
    draw.rectangle(box, outline=GRID, width=2)
    draw.text((box[0] + 14, box[1] + 11), title, fill=TEAL)
    plot = (box[0] + 50, box[1] + 48, box[2] - 24, box[3] - 36)
    draw.line((plot[0], plot[3], plot[2], plot[3]), fill=GRID, width=2)
    draw.line((plot[0], plot[1], plot[0], plot[3]), fill=GRID, width=2)
    all_x = np.concatenate([x[np.isfinite(x) & np.isfinite(y)] for _, x, y, _ in series])
    all_y = np.concatenate([y[np.isfinite(x) & np.isfinite(y)] for _, x, y, _ in series])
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
    for index, (label, x_values, y_values, color) in enumerate(series):
        points = []
        for x, y in zip(x_values, y_values):
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            px = plot[0] + (float(x) - x_min) * (plot[2] - plot[0]) / (x_max - x_min)
            py = plot[3] - (float(y) - y_min) * (plot[3] - plot[1]) / (y_max - y_min)
            points.append((px, py))
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for px, py in points:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
        draw.text((box[0] + 52 + index * 155, box[3] - 24), label, fill=color)
    draw.text((plot[0], plot[3] + 16), x_label, fill=MUTED)
    draw.text((box[0] + 14, plot[1] - 17), y_label, fill=MUTED)


def write_periodogram_product(csv_path: Path, method: str, output_dir: Path | None = None) -> dict[str, object]:
    time_values, flux_values, flux_label, time_label = read_photometry_csv(csv_path)
    drw_fit, drw_summary = damped_random_walk_fit(time_values, flux_values)
    frequencies, power, periodogram = compute_periodogram(time_values, flux_values, method)
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    method_slug = periodogram["method"]
    image_path = product_dir / f"periodogram_{method_slug}.png"
    json_path = product_dir / f"periodogram_{method_slug}.json"
    canvas = Image.new("RGB", (1600, 900), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 22), "NEON ASTRO // LIGHT CURVE PERIOD ANALYSIS", fill=TEAL)
    draw.text((24, 50), f"{csv_path.name} // {flux_label}", fill=MUTED)
    _plot_series(
        draw,
        (24, 88, 1576, 430),
        "LIGHT CURVE + DAMPED RANDOM WALK MODEL",
        [
            ("PHOTOMETRY", time_values, flux_values, TEAL),
            ("DRW MODEL", time_values, drw_fit, YELLOW),
        ],
        time_label,
        flux_label,
    )
    _plot_series(
        draw,
        (24, 462, 1576, 842),
        f"{str(method_slug).upper().replace('_', '-')} PERIODOGRAM",
        [("POWER", frequencies, power, PINK)],
        "Frequency [1/time]",
        "Power",
    )
    draw.text(
        (34, 858),
        f"PEAK FREQUENCY {periodogram['peak_frequency']:.6g} // PEAK PERIOD {periodogram['peak_period']:.6g} // DRW TAU {drw_summary['tau']:.6g}",
        fill=TEXT,
    )
    canvas.save(image_path)
    payload = {
        "csv": str(csv_path.resolve()),
        "method": periodogram["method"],
        "plot": str(image_path.resolve()),
        "json": str(json_path.resolve()),
        "flux_column": flux_label,
        "time_label": time_label,
        "drw": drw_summary,
        "periodogram": periodogram,
        "frequencies": frequencies.tolist(),
        "power": power.tolist(),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def write_aas_light_curve_plot(csv_path: Path, output_dir: Path | None = None) -> dict[str, object]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_values, flux_values, flux_label, time_label = read_photometry_csv(csv_path)
    drw_fit, drw_summary = damped_random_walk_fit(time_values, flux_values)
    finite = np.isfinite(time_values) & np.isfinite(flux_values)
    if np.count_nonzero(finite) < 4:
        raise ValueError("At least four finite photometry points are required")
    product_dir = output_dir or csv_path.parent / "analysis"
    product_dir.mkdir(parents=True, exist_ok=True)
    png_path = product_dir / "aas_light_curve.png"
    pdf_path = product_dir / "aas_light_curve.pdf"
    x = time_values[finite]
    y = flux_values[finite]
    model = drw_fit[finite]
    x_plot = x - float(np.nanmin(x)) if "JD" in time_label else x
    x_axis_label = "Time since start [days]" if "JD" in time_label else time_label
    residual = y - model
    with plt.rc_context(
        {
            "figure.figsize": (7.1, 4.6),
            "figure.dpi": 220,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
        }
    ):
        figure, (ax_curve, ax_residual) = plt.subplots(
            2,
            1,
            sharex=True,
            gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.04},
        )
        ax_curve.scatter(x_plot, y, s=18, color="black", linewidths=0, label="Photometry")
        ax_curve.plot(x_plot, model, color="#b2182b", linewidth=1.5, label="DRW model")
        ax_curve.set_ylabel(flux_label)
        ax_curve.legend(loc="best")
        ax_curve.text(
            0.02,
            0.05,
            f"tau={drw_summary['tau']:.4g}, sigma={drw_summary['sigma']:.4g}",
            transform=ax_curve.transAxes,
            fontsize=8,
        )
        ax_residual.axhline(0.0, color="0.35", linewidth=0.8)
        ax_residual.scatter(x_plot, residual, s=13, color="0.2", linewidths=0)
        ax_residual.set_xlabel(x_axis_label)
        ax_residual.set_ylabel("Residual")
        for axis in (ax_curve, ax_residual):
            axis.minorticks_on()
        figure.align_ylabels()
        figure.savefig(png_path, bbox_inches="tight")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return {
        "csv": str(csv_path.resolve()),
        "png": str(png_path.resolve()),
        "pdf": str(pdf_path.resolve()),
        "flux_column": flux_label,
        "time_label": time_label,
        "drw": drw_summary,
    }
