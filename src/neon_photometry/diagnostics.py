from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .chart import draw_marker, draw_time_panel, x_axis
from .models import PhotometryMeasurement, StarPosition
from .native import native_core
from .psf import MOFFAT_BETA, fit_moffat_stamp, moffat_2d


# Colours of the legacy raster frame reports, still redrawn by plot_views.
TEAL = "#64f5d2"
PINK = "#ff4fd8"
YELLOW = "#ffc857"


PRESET_TITLES = {
    "exoplanet_transit": "EXOPLANET TRANSIT PHOTOMETRY",
    "variable_star": "VARIABLE STAR PHOTOMETRY",
    "dso": "DSO COLOR CALIBRATION",
    "science": "VARIABLE STAR PHOTOMETRY",
    "imaging": "DSO COLOR CALIBRATION",
}


def _preset_title(workflow_mode: str) -> str:
    return PRESET_TITLES.get(workflow_mode, PRESET_TITLES["variable_star"])


def _filter_summary(measurements: list[PhotometryMeasurement]) -> str:
    filters = sorted(
        {
            str(item.filter_name)
            for item in measurements
            if item.filter_name and str(item.filter_name) != "UNKNOWN"
        }
    )
    return ", ".join(filters) if filters else "single / unspecified filter"


def _target_diagnostic(
    data: np.ndarray,
    star: StarPosition,
    fit_radius: int = 9,
    background_hint: float | None = None,
) -> dict[str, np.ndarray]:
    center_x, center_y = int(round(star.x)), int(round(star.y))
    if (
        center_x - fit_radius < 0
        or center_x + fit_radius >= data.shape[1]
        or center_y - fit_radius < 0
        or center_y + fit_radius >= data.shape[0]
    ):
        raise ValueError(f"{star.label} diagnostic cutout crosses frame edge")
    y0, y1 = center_y - fit_radius, center_y + fit_radius + 1
    x0, x1 = center_x - fit_radius, center_x + fit_radius + 1
    cutout = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    finite = cutout[np.isfinite(cutout)]
    if finite.size == 0:
        raise ValueError(f"{star.label} diagnostic cutout contains no finite pixels")
    background = float(np.median(finite))
    cutout = np.where(np.isfinite(cutout), cutout, background)
    yy, xx = np.indices(cutout.shape)
    fitted = fit_moffat_stamp(
        cutout,
        star.x - x0,
        star.y - y0,
        background_hint=background_hint,
    )
    fit_ok = fitted is not None
    if fitted is None:
        parameters = np.asarray(
            [0.0, star.x - x0, star.y - y0, 0.0, 0.0, 0.0, background, MOFFAT_BETA]
        )
        model = np.full(cutout.shape, background, dtype=np.float64)
    else:
        parameters = np.asarray(
            [
                fitted.amplitude,
                fitted.x0,
                fitted.y0,
                fitted.alpha_x,
                fitted.alpha_y,
                fitted.theta,
                fitted.background,
                fitted.beta,
            ]
        )
        model = fitted.model(cutout.shape)
    background_model = np.full(cutout.shape, parameters[6], dtype=np.float64)
    residual = cutout - model
    residual_rms = float(np.sqrt(np.mean(residual**2)))
    residual_scale = max(float(np.percentile(np.abs(residual), 98)), 1.0)
    residual_rms_fraction = residual_rms / max(float(parameters[0]), 1.0)
    radius = np.hypot(xx - parameters[1], yy - parameters[2])
    outer_residual = residual[radius >= fit_radius * 0.72]
    outer_median = float(np.median(outer_residual)) if outer_residual.size else 0.0
    background_noise = (
        float(1.4826 * np.median(np.abs(outer_residual - outer_median)))
        if outer_residual.size
        else 0.0
    )
    return {
        "cutout": cutout,
        "background": background_model,
        "subtracted": cutout - background_model,
        "model": model - background_model,
        "residual": residual,
        "residual_rms": residual_rms,
        "residual_scale": residual_scale,
        "residual_rms_fraction": residual_rms_fraction,
        "background_noise": background_noise,
        "background_sample_count": int(outer_residual.size),
        "radius": radius.ravel(),
        "observed_profile": (cutout - background_model).ravel(),
        "model_profile": (model - background_model).ravel(),
        "parameters": parameters,
        "fit_ok": fit_ok,
        "aperture_background_hint": background_hint,
    }


def _normalize(data: np.ndarray) -> np.ndarray:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape)
    low, high = np.percentile(finite, [2, 98])
    if high <= low:
        high = low + 1.0
    return np.clip((np.nan_to_num(data, nan=low) - low) / (high - low), 0.0, 1.0)


def _heatmap(
    data: np.ndarray,
    palette: str = "magma",
    *,
    symmetric_scale: float | None = None,
) -> Image.Image:
    ramps = {
        "magma": [(5, 8, 22), (58, 21, 83), (164, 47, 96), (250, 193, 80)],
        "viridis": [(6, 28, 57), (28, 111, 126), (90, 188, 112), (246, 231, 91)],
        "coolwarm": [(59, 76, 192), (202, 213, 239), (244, 198, 173), (180, 4, 38)],
        "gray": [(2, 5, 8), (225, 238, 235)],
    }
    if symmetric_scale is None:
        values = _normalize(data)
    else:
        scale = max(float(symmetric_scale), 1e-12)
        values = np.clip((np.nan_to_num(data, nan=0.0) + scale) / (2.0 * scale), 0.0, 1.0)
    ramp = np.asarray(ramps[palette], dtype=np.float64)
    scaled = values * (len(ramp) - 1)
    lower = np.floor(scaled).astype(int)
    upper = np.minimum(lower + 1, len(ramp) - 1)
    blend = (scaled - lower)[..., None]
    rgb = ramp[lower] * (1.0 - blend) + ramp[upper] * blend
    return Image.fromarray(np.asarray(rgb, dtype=np.uint8), "RGB")


def _measurement_values(measurements: list[PhotometryMeasurement], name: str) -> np.ndarray:
    return np.asarray([getattr(item, name) for item in measurements], dtype=float)


def _magnitude_errors(flux: np.ndarray, flux_errors: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.5 / np.log(10) * flux_errors / np.abs(flux)


def _line_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple],
    x_values: np.ndarray | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    invert_y: bool = False,
):
    """Series are (label, values, color) or (label, values, color, 1-sigma errors).

    Drawn by chart.draw_time_panel: one panel per night, round ticks,
    binned medians over dense data; returns the x-axis mapping.
    """
    if x_values is None:
        x_values = np.arange(max(len(item[1]) for item in series), dtype=float)
    return draw_time_panel(draw, box, title, series, x_values, x_label or 'Frame index [frame]',
                           y_label or 'Value [dimensionless]', invert_y=invert_y)


def _chart_marker(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    x_values: np.ndarray,
    active_index: int | None,
    x_label: str = 'Time since start [days]',
) -> None:
    """Vertical marker at the active exposure, on the same broken axis as the chart."""
    if active_index is None or not 0 <= active_index < len(x_values):
        return
    plot = (box[0] + 100, box[1] + 82, box[2] - 22, box[3] - 64)
    draw_marker(draw, x_axis(plot, x_values, x_label), float(x_values[active_index]), YELLOW)


def _running_rms(values: np.ndarray, window: int = 3) -> np.ndarray:
    if values.size == 0:
        return values
    rms = np.zeros(values.shape, dtype=np.float64)
    for index in range(values.size):
        start = max(0, index - window + 1)
        segment = values[start : index + 1]
        finite = segment[np.isfinite(segment)]
        rms[index] = np.sqrt(np.mean((finite - np.mean(finite)) ** 2)) if finite.size else np.nan
    return rms


INK, INK_2, RULE = "#1d1d1b", "#5f5e5a", "#d9d8d3"
TARGET_COLOR, COMPARISON_COLOR, NEIGHBOUR_COLOR, FLAG_COLOR = "#eb6834", "#2a78d6", "#7a5cd6", "#9a9893"
SATURATION_ADU = 65000.0
NIGHT_GAP_DAYS = 0.25


def _display_stretch(image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.7, softening: float = 8.0):
    """Asinh stretch between robust limits: faint stars and bright cores both stay visible."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape)
    low, high = np.percentile(finite, [low_pct, high_pct])
    scaled = np.clip((np.nan_to_num(image, nan=low) - low) / max(high - low, 1e-9), 0.0, 1.0)
    return np.arcsinh(softening * scaled) / np.arcsinh(softening)


def _round_levels(maximum: float) -> list[float]:
    """Two or three round colour-bar levels below ``maximum`` (e.g. 500, 2000, 8000)."""
    if not np.isfinite(maximum) or maximum <= 0:
        return []
    decade = int(np.floor(np.log10(maximum)))
    candidates = sorted(f * 10.0 ** e for e in range(decade - 3, decade + 1) for f in (1, 2, 5))
    usable = [c for c in candidates if 0.02 * maximum <= c <= maximum]
    return sorted(usable[::-1][::2][:3])  # every second 1-2-5 step down from the top


def _block_mean(data: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(data, dtype=np.float32)
    height, width = (data.shape[0] // factor) * factor, (data.shape[1] // factor) * factor
    blocks = np.asarray(data[:height, :width], dtype=np.float32).reshape(height // factor, factor, width // factor, factor)
    return np.nanmean(blocks, axis=(1, 3))


def _short_label(label: str) -> str:
    """'C3-G14.98' -> 'C3' for crowded field labels; target labels stay whole."""
    return label.split("-")[0] if "-" in label and len(label.split("-")[0]) <= 4 else label


def _place_labels(ax, points: list[tuple[float, float, str, str]], fontsize: float = 8.5) -> None:
    """Annotate points with labels that avoid each other (greedy over candidate offsets)."""
    figure = ax.figure
    ax.apply_aspect()  # imshow's equal aspect resizes the axes; transforms need the final box
    offsets = [(7, 6), (7, -13), (-7, 6), (-7, -13), (10, 16), (-10, -22), (14, -2), (-14, -2)]
    placed: list[tuple[float, float, float, float]] = []
    scale = figure.dpi / 72.0
    for x, y, text, color in points:
        px, py = ax.transData.transform((x, y))
        # Generous box: semibold glyphs plus the white halo.
        width, height = 0.72 * fontsize * len(text) * scale + 6, 1.35 * fontsize * scale + 4
        chosen = offsets[0]
        for dx, dy in offsets:
            left = px + dx * scale - (width if dx < 0 else 0)
            bottom = py + dy * scale
            box = (left, bottom, left + width, bottom + height)
            if not any(box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1] for b in placed):
                chosen = (dx, dy)
                placed.append(box)
                break
        else:
            placed.append((px, py, px + width, py + height))
        ax.annotate(text, (x, y), xytext=chosen, textcoords="offset points", fontsize=fontsize, color=color,
                    ha="right" if chosen[0] < 0 else "left", va="bottom", fontweight="bold",
                    path_effects=[_halo()])


def _halo():
    from matplotlib import patheffects
    return patheffects.withStroke(linewidth=2.2, foreground="white")


def _frame_psf_for(data, frame_key, comparisons, psf_stars, sky_hints, psf_cache):
    from .photometry import frame_psf
    if psf_cache is not None and frame_key in psf_cache:
        return psf_cache[frame_key]
    candidates = [(star, hint) for star, hint in zip(comparisons, sky_hints)] + [(star, None) for star in psf_stars]
    shape = frame_psf(data, candidates, SATURATION_ADU) if candidates else None
    if psf_cache is not None:
        psf_cache[frame_key] = shape
    return shape


def _nights(times: np.ndarray) -> list[np.ndarray]:
    finite = np.nonzero(np.isfinite(times))[0]
    if finite.size == 0:
        return []
    order = finite[np.argsort(times[finite])]
    breaks = np.nonzero(np.diff(times[order]) > NIGHT_GAP_DAYS)[0]
    return [order[a:b] for a, b in zip(np.concatenate([[0], breaks + 1]), np.concatenate([breaks + 1, [order.size]]))]


def _limits(values: np.ndarray):
    finite = values[np.isfinite(values)]
    if finite.size < 5:
        return None
    low, high = np.percentile(finite, [1, 99])
    pad = 0.15 * max(high - low, 1e-6)
    return low - pad, high + pad


def _time_panel(figure, spec, times, series, ylabel, *, invert=False, threshold=None, active_index=None,
                flags=None, title=None, xlabel=True, legend=True):
    """One quantity against time, one sub-panel per night.

    ``series`` = [(values, errors or None, label, color)]. Frames flagged by
    the sky-condition check are drawn hollow. Nights at very different
    levels (an outburst, then quiescence) get their own vertical scale, or
    the faint night would flatten the bright one.
    """
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    from matplotlib.ticker import MaxNLocator
    groups = [g for g in _nights(times) if g.size]
    if not groups:
        return
    spans = [max(float(np.ptp(times[g])), 0.02) for g in groups]
    widths = [max(span, 0.12 * sum(spans)) for span in spans]  # room for ticks on a short night
    day0 = float(np.floor(np.nanmin(times)))
    flags = list(flags) if flags is not None else [""] * len(times)
    flagged = np.array([bool(f) and f != "clear" for f in flags])
    has_flags = any(bool(f) for f in flags)
    primary = series[0][0]
    stats = [(np.nanmedian(primary[g]), np.nanpercentile(primary[g], 90) - np.nanpercentile(primary[g], 10))
             for g in groups if np.isfinite(primary[g]).sum() >= 3]
    # Judged against the steadiest night: a noisy faint night must not hide the bright night's variation.
    separate = len(stats) > 1 and np.ptp([s[0] for s in stats]) > 3 * max(min(s[1] for s in stats), 1e-6)
    # A fixed gap keeps the night panels of stacked rows aligned.
    grid = GridSpecFromSubplotSpec(1, len(groups), spec, width_ratios=widths, wspace=0.14)
    all_values = np.concatenate([s[0] for s in series])
    first = None
    for column, group in enumerate(groups):
        ax = figure.add_subplot(grid[0, column], sharey=None if separate else first)
        first = first or ax
        x = times[group] - day0
        for values, errors, label, color in series:
            good, bad = group[~flagged[group]], group[flagged[group]]
            if errors is not None:
                ax.errorbar(times[good] - day0, values[good], np.where(errors[good] > 0, errors[good], np.nan),
                            fmt="none", ecolor=RULE, elinewidth=0.6, zorder=1)
            ax.plot(times[good] - day0, values[good], "o", ms=2.4, color=color, zorder=2,
                    label=label if label else ("clear sky" if has_flags else "measurements"))
            if bad.size:
                ax.plot(times[bad] - day0, values[bad], "o", ms=3.0, mfc="none", mec=FLAG_COLOR, mew=0.8, zorder=2,
                        label="flagged (cloud / low altitude)")
        if threshold is not None:
            ax.axhline(threshold, color=FLAG_COLOR, lw=0.8, ls="--", zorder=0)
        if active_index is not None and active_index in set(group.tolist()):
            ax.axvline(times[active_index] - day0, color=TARGET_COLOR, lw=1.3, zorder=3, label="this frame")
        ax.set_xlim(x.min() - 0.01, x.max() + 0.01)
        ax.tick_params(labelsize=7.5, direction="in")
        ax.xaxis.set_major_locator(MaxNLocator(max(2, int(6 * widths[column] / sum(widths)) + 1), min_n_ticks=2))
        own = _limits(np.concatenate([s[0][group] for s in series])) if separate else None
        if own is not None:
            ax.set_ylim(*(own[::-1] if invert else own))
        elif separate and invert:
            ax.invert_yaxis()
        if column and not separate:
            ax.tick_params(labelleft=False)
            ax.spines["left"].set_visible(False)
        if not xlabel:
            ax.tick_params(labelbottom=False)
        elif column == 0:
            ax.set_xlabel(f"BJD − {day0:.0f}" if day0 > 2400000 else f"Time − {day0:.0f} [d]", fontsize=8, loc="left")
    if not separate:
        limits = _limits(all_values)
        if limits is not None:
            first.set_ylim(*(limits[::-1] if invert else limits))
        elif invert:
            first.invert_yaxis()
    first.set_ylabel(ylabel, fontsize=8)
    if title:
        first.set_title(title, loc="left", fontsize=9.5, color=INK)
    if legend:
        handles, labels = [], []
        for ax in figure.axes[-len(groups):]:
            for handle, text in zip(*ax.get_legend_handles_labels()):
                if text not in labels:
                    handles.append(handle)
                    labels.append(text)
        first.legend(handles, labels, fontsize=7, loc="upper left", ncol=4, frameon=False)


def create_frame_diagnostic(
    data: np.ndarray,
    frame_name: str,
    target: StarPosition,
    comparisons: list[StarPosition],
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    output_path: Path,
    measurements: list[PhotometryMeasurement] | None = None,
    active_frame_index: int | None = None,
    workflow_mode: str = "variable_star",
    time_axis: str = "elapsed",
    neighbours: list[StarPosition] | None = None,
    psf_stars: list[StarPosition] | None = None,
    psf_cache: dict | None = None,
) -> Path:
    """One exposure's photometry report.

    Field with the measured stars; the target region with aperture, annulus
    and the neighbours fitted alongside it; data, PSF model and residual
    stamps on square pixels; the target's radial profile; the frame's
    conditions and fluxes; and the light curve and sky-condition history
    with this frame marked. The model is the one the pipeline measured with
    (a shared frame PSF fitted to the target and its neighbours together),
    falling back to a single Moffat fit when no frame PSF can be built.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Circle

    from .psf import fit_group

    neighbours = list(neighbours or [])
    current = (measurements[active_frame_index] if measurements and active_frame_index is not None
               and 0 <= active_frame_index < len(measurements) else None)
    radii = (
        float(current.aperture_radius_px) if current and current.aperture_radius_px else float(aperture_radius),
        float(current.annulus_inner_px) if current and current.annulus_inner_px else float(annulus_inner),
        float(current.annulus_outer_px) if current and current.annulus_outer_px else float(annulus_outer),
    )
    _, sky_level = native_core.aperture_photometry(data, target.x, target.y, *radii)
    comparison_sky = [native_core.aperture_photometry(data, star.x, star.y, *radii)[1] for star in comparisons]
    comparison_sky = [float(value) if np.isfinite(value) else None for value in comparison_sky]
    shape = _frame_psf_for(data, frame_name, comparisons, list(psf_stars or []), comparison_sky, psf_cache)

    # Model of the target region: the shared PSF fitted to target + neighbours, or a lone Moffat.
    half = int(np.clip(np.ceil(max(radii[2] + 4.0, 3.0 * (shape.fwhm if shape else 4.0))), 12, 45))
    cx, cy = int(round(target.x)), int(round(target.y))
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(data.shape[1], cx + half + 1), min(data.shape[0], cy + half + 1)
    stamp = np.asarray(data[y0:y1, x0:x1], dtype=np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    group = [(target.x, target.y)] + [(n.x, n.y) for n in neighbours]
    fit = fit_group(data, group, shape, radius=max(2.0 * shape.fwhm, 6.0)) if shape is not None else None
    if fit is not None:
        sky = fit.sky
        unit = [shape.unit(xx.ravel(), yy.ravel(), px, py).reshape(stamp.shape) for px, py in group]
        amplitudes = fit.fluxes / shape.flux_per_amplitude
        target_model = amplitudes[0] * unit[0]
        neighbour_model = sum((a * u for a, u in zip(amplitudes[1:], unit[1:])), np.zeros_like(stamp))
        model_name = (f"PSF model: target + {len(neighbours)} neighbour{'s' if len(neighbours) != 1 else ''}"
                      if neighbours else "PSF model (frame PSF)")
        fwhm = shape.fwhm
        centre = (target.x, target.y)
    else:
        single = _target_diagnostic(data, target, background_hint=sky_level)
        amplitude, mx, my, alpha_x, alpha_y, theta, sky, beta = single["parameters"]
        sx0, sy0 = int(round(target.x)) - 9, int(round(target.y)) - 9
        target_model = moffat_2d((xx, yy), amplitude, mx + sx0, my + sy0, max(alpha_x, 0.5), max(alpha_y, 0.5),
                                 theta, 0.0, beta)
        neighbour_model = np.zeros_like(stamp)
        model_name = "Single Moffat fit (no frame PSF)"
        fwhm = 2.0 * np.sqrt(2 ** (1 / beta) - 1) * np.sqrt(max(alpha_x * alpha_y, 0.25))
        centre = (mx + sx0, my + sy0)
    residual = stamp - sky - target_model - neighbour_model
    outer = np.hypot(xx - centre[0], yy - centre[1]) > radii[2]
    noise = float(1.4826 * np.median(np.abs(residual[outer] - np.median(residual[outer])))) if outer.any() else 1.0
    noise = max(noise, 1e-6)

    figure = plt.figure(figsize=(16, 11.2), dpi=125, facecolor="white")
    grid = GridSpec(4, 4, figure=figure, height_ratios=[3.1, 2.25, 1.55, 0.95], hspace=0.42, wspace=0.42,
                    left=0.045, right=0.985, top=0.905, bottom=0.05)
    filter_name = current.filter_name if current and current.filter_name else "unspecified"
    figure.text(0.045, 0.972, f"{target.label}  ·  {frame_name}", fontsize=14, fontweight="bold", color=INK)
    figure.text(0.045, 0.952, f"{_preset_title(workflow_mode).title()}  ·  filter {filter_name}  ·  calibrated "
                f"detector pixels  ·  {'deblended shared-PSF' if fit is not None else 'single-star Moffat'} photometry",
                fontsize=9.5, color=INK_2)

    # Field.
    ax = figure.add_subplot(grid[0, 0:2])
    factor = max(1, int(np.ceil(data.shape[1] / 1100)))
    field = _block_mean(data, factor)
    ax.imshow(_display_stretch(field), cmap="gray", extent=(0, field.shape[1] * factor, field.shape[0] * factor, 0),
              interpolation="lanczos", vmin=0, vmax=1)
    ax.set_xlim(0, data.shape[1])
    ax.set_ylim(data.shape[0], 0)
    ax.scatter([s.x for s in comparisons], [s.y for s in comparisons], s=70, facecolors="none",
               edgecolors=COMPARISON_COLOR, linewidths=1.2)
    ax.scatter([target.x], [target.y], s=110, facecolors="none", edgecolors=TARGET_COLOR, linewidths=1.6)
    _place_labels(ax, [(target.x, target.y, target.label, TARGET_COLOR)]
                  + [(s.x, s.y, _short_label(s.label), COMPARISON_COLOR) for s in comparisons])
    ax.set_title(f"Field ({data.shape[1]} × {data.shape[0]} px)  ·  target and {len(comparisons)} comparison stars",
                 loc="left", fontsize=10, color=INK)
    ax.tick_params(labelsize=7.5, direction="in", color=INK_2)

    # Target region.
    ax = figure.add_subplot(grid[0, 2])
    zoom = int(np.ceil(radii[2] + 8))
    zx0, zy0 = max(0, cx - zoom), max(0, cy - zoom)
    region = np.asarray(data[zy0:cy + zoom + 1, zx0:cx + zoom + 1], dtype=np.float64)
    peak = float(np.nanmax(region)) if region.size else 1.0
    level = (np.clip(region - sky, 0, None) / max(peak - sky, 1e-6))
    ax.imshow(np.arcsinh(12 * level) / np.arcsinh(12), cmap="gray", interpolation="nearest",
              extent=(zx0 - 0.5, zx0 + region.shape[1] - 0.5, zy0 + region.shape[0] - 0.5, zy0 - 0.5))
    for radius, style, width in ((radii[0], "-", 1.6), (radii[1], "--", 1.0), (radii[2], "--", 1.0)):
        ax.add_patch(Circle(centre, radius, fill=False, ec=TARGET_COLOR, ls=style, lw=width))
    for n in neighbours:
        ax.plot(n.x, n.y, "+", ms=10, mew=1.6, color=NEIGHBOUR_COLOR)
    ax.set_xlim(zx0 - 0.5, zx0 + region.shape[1] - 0.5)
    ax.set_ylim(zy0 + region.shape[0] - 0.5, zy0 - 0.5)
    ax.set_title(f"Target region  ·  aperture {radii[0]:.1f} px, annulus {radii[1]:.1f}–{radii[2]:.1f} px",
                 loc="left", fontsize=10, color=INK)
    ax.tick_params(labelsize=7.5, direction="in")
    if neighbours:
        from matplotlib import patheffects
        ax.text(0.03, 0.03, f"+  fitted neighbour{'s' if len(neighbours) != 1 else ''} ({len(neighbours)})",
                transform=ax.transAxes, fontsize=8.5, color="#d8ccff",
                path_effects=[patheffects.withStroke(linewidth=2.5, foreground="black")])

    # Conditions and measurement.
    ax = figure.add_subplot(grid[0, 3])
    ax.set_axis_off()
    ax.set_title("This exposure", loc="left", fontsize=10, color=INK)

    def value(name, fmt, scale=1.0, default="—"):
        item = getattr(current, name, None) if current else None
        return fmt.format(item * scale) if isinstance(item, (int, float)) and np.isfinite(item) else default

    flag = (current.sky_flag or "—") if current else "—"
    rows = [
        ("Time (BJD_TDB)", value("bjd_tdb", "{:.5f}") if current and current.bjd_tdb else value("jd", "{:.5f}")),
        ("Airmass", value("airmass", "{:.2f}")),
        ("Sky level", f"{sky_level:,.0f} ADU" if np.isfinite(sky_level) else "—"),
        ("Frame FWHM", f"{fwhm:.2f} px"),
        ("Cloud loss beyond extinction", value("transparency_loss_mag", "{:+.3f} mag")),
        ("Comparison scatter", value("comparison_dispersion_mag", "{:.3f} mag")),
        ("Sky flag", flag),
        ("", ""),
        ("Relative flux, PSF", value("relative_psf_flux", "{:.4f}") + (
            f" ± {current.relative_psf_flux_err:.4f}" if current and current.relative_psf_flux_err else "")),
        ("Relative flux, aperture", value("relative_aperture_flux", "{:.4f}") + (
            f" ± {current.relative_aperture_flux_err:.4f}" if current and current.relative_aperture_flux_err else "")),
        ("Comparisons used", f"{current.comparisons_used} of {len(comparisons)}" if current and current.comparisons_used
         is not None else f"{len(comparisons)}"),
        ("Peak pixel incl. sky", value("target_peak_adu", "{:,.0f} ADU") + (
            " (saturated)" if current and current.target_saturated else "")),
        ("Fit residual RMS", f"{np.sqrt(np.mean(residual[~outer] ** 2)):,.0f} ADU ({noise:,.0f} sky noise)"),
    ]
    for position, (name, text) in enumerate(rows):
        y = 0.95 - position * 0.074
        ax.text(0.0, y, name, fontsize=8.8, color=INK_2, transform=ax.transAxes, va="top")
        color = (TARGET_COLOR if name == "Sky flag" and flag not in ("clear", "—") else INK)
        ax.text(1.0, y, text, fontsize=8.8, color=color, transform=ax.transAxes, va="top", ha="right",
                fontweight="bold" if name in ("Sky flag", "Relative flux, PSF") else "normal")

    # Stamps on square pixels, data and model on one scale.
    extent = (x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5)
    shown = stamp - sky
    vmin, vmax = -3 * noise, max(float(np.nanpercentile(shown, 99.8)), float(np.max(target_model + neighbour_model)), 5 * noise)
    asinh = getattr(matplotlib.colors, "AsinhNorm", None)
    stamp_norm = (asinh(linear_width=max(3 * noise, 1e-6), vmin=vmin, vmax=vmax) if asinh
                  else matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=vmax))
    panels = [("Data − sky [ADU]", shown, "magma", stamp_norm),
              (f"{model_name} [ADU]", target_model + neighbour_model, "magma", stamp_norm)]
    limit = max(float(np.nanpercentile(np.abs(residual), 99.5)), 3 * noise)
    panels.append((f"Residual [ADU]  ·  RMS {np.sqrt(np.mean(residual[~outer] ** 2)) / noise:.1f}× sky noise", residual,
                   "RdBu_r", matplotlib.colors.Normalize(-limit, limit)))
    for column, (title, image, cmap, norm) in enumerate(panels):
        ax = figure.add_subplot(grid[1, column])
        artist = ax.imshow(image, cmap=cmap, norm=norm, interpolation="nearest", extent=extent)
        ax.plot(*centre, "+", ms=8, mew=1.2, color="white" if column < 2 else INK)
        for n in neighbours:
            ax.plot(n.x, n.y, "x", ms=6, mew=1.2, color="#7fd3ff" if column < 2 else NEIGHBOUR_COLOR)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.tick_params(labelsize=7, direction="in")
        bar = figure.colorbar(artist, ax=ax, fraction=0.046, pad=0.02)
        if column < 2:
            # Plain round values (the asinh scale would label in powers of ten), at least 10% of the bar apart.
            ticks = []
            for tick in (0.0, *_round_levels(vmax)):
                position = float(norm(tick))
                if vmin <= tick <= vmax and all(abs(position - float(norm(kept))) >= 0.1 for kept in ticks):
                    ticks.append(tick)
            bar.set_ticks(ticks)
            bar.set_ticklabels([f"{tick:,.0f}" for tick in ticks])
        bar.ax.tick_params(labelsize=7)

    # Radial profile of the target, neighbours removed.
    ax = figure.add_subplot(grid[1, 3])
    distance = np.hypot(xx - centre[0], yy - centre[1]).ravel()
    cleaned = (stamp - sky - neighbour_model).ravel()
    modelled = target_model.ravel()
    inside = distance <= radii[2] + 2
    ax.plot(distance[inside], cleaned[inside], ".", ms=2.5, color="#b8c9e6", zorder=1, label="pixels (neighbours removed)")
    bins = np.arange(0, radii[2] + 2.5, 0.75)
    which = np.digitize(distance, bins) - 1
    centres = 0.5 * (bins[:-1] + bins[1:])
    observed = np.array([np.median(cleaned[which == b]) if np.any(which == b) else np.nan for b in range(len(centres))])
    model_profile = np.array([np.median(modelled[which == b]) if np.any(which == b) else np.nan for b in range(len(centres))])
    ax.plot(centres, observed, "o", ms=4, color=COMPARISON_COLOR, zorder=3, label="binned median")
    ax.plot(centres, model_profile, "-", lw=1.8, color=TARGET_COLOR, zorder=4, label="PSF model")
    for radius in radii:
        ax.axvline(radius, color=RULE, lw=0.9, ls=":", zorder=0)
    ax.axhline(0, color=RULE, lw=0.8, zorder=0)
    ax.set_xlim(0, radii[2] + 2)
    top = max(float(np.nanmax(observed)) if np.isfinite(observed).any() else 1.0, float(np.max(modelled)), 5 * noise)
    ax.set_ylim(-4 * noise, 1.12 * top)
    ax.set_xlabel("Radius from target [px]", fontsize=8.5)
    ax.set_title(f"Radial profile [ADU]  ·  FWHM {fwhm:.2f} px", loc="left", fontsize=9.5, color=INK)
    ax.tick_params(labelsize=7.5, direction="in")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    # History: light curve and sky conditions, this frame marked.
    if measurements:
        times = np.array([m.bjd_tdb if m.bjd_tdb is not None else (m.jd if m.jd is not None else np.nan)
                          for m in measurements], dtype=float)
        if not np.isfinite(times).any():
            times = np.arange(len(measurements), dtype=float)
        use_psf = any(m.target_neighbours for m in measurements) and any(m.relative_psf_flux for m in measurements)
        if workflow_mode == "exoplanet_transit":
            flux = _measurement_values(measurements, "relative_aperture_detrended_flux")
            flux_err = _measurement_values(measurements, "relative_aperture_detrended_flux_err")
            label = "Detrended flux"
            values, errors, invert = flux, flux_err, False
        else:
            name = "relative_psf_flux" if use_psf else "relative_aperture_flux"
            flux = np.array([getattr(m, name) if getattr(m, name) is not None else np.nan for m in measurements], float)
            flux_err = np.array([getattr(m, name + "_err") if getattr(m, name + "_err", None) is not None else np.nan
                                 for m in measurements], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)
                errors = np.where(flux > 0, 1.0857 * np.abs(flux_err) / flux, np.nan)
            label = f"Δ mag ({'PSF' if use_psf else 'aperture'})"
            invert = True
        loss = np.array([m.transparency_loss_mag if m.transparency_loss_mag is not None else np.nan for m in measurements])
        flags = [m.sky_flag for m in measurements]
        has_loss = bool(np.isfinite(loss).any())
        _time_panel(figure, grid[2, :] if has_loss else grid[2:4, :], times, [(values, errors, "", COMPARISON_COLOR)],
                    label, invert=invert, active_index=active_frame_index, flags=flags, xlabel=not has_loss)
        if has_loss:
            _time_panel(figure, grid[3, :], times, [(loss, None, "", COMPARISON_COLOR)], "Cloud loss [mag]",
                        threshold=0.10, active_index=active_frame_index, flags=flags, legend=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=125, facecolor="white")
    plt.close(figure)
    return output_path


def create_light_curve_summary(
    measurements: list[PhotometryMeasurement],
    output_path: Path,
    workflow_mode: str = "variable_star",
    time_axis: str = "elapsed",
) -> Path:
    """The run at a glance: light curve, magnitudes, sky, cloud, seeing and tracking against time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    values = {name: _measurement_values(measurements, name) for name in (
        "relative_aperture_flux", "relative_aperture_flux_err", "relative_psf_flux", "relative_psf_flux_err",
        "relative_aperture_detrended_flux", "relative_aperture_detrended_flux_err", "target_background",
        "target_fwhm", "frame_fwhm", "shift_x", "shift_y", "airmass")}
    times = np.array([m.bjd_tdb if m.bjd_tdb is not None else (m.jd if m.jd is not None else np.nan)
                      for m in measurements], dtype=float)
    if not np.isfinite(times).any():
        times = np.arange(len(measurements), dtype=float)
    flags = [m.sky_flag for m in measurements]
    loss = np.array([m.transparency_loss_mag if m.transparency_loss_mag is not None else np.nan for m in measurements])
    blended = any(m.target_neighbours for m in measurements) and np.isfinite(values["relative_psf_flux"]).any()
    target_label = getattr(measurements[0], "target_label", None) if measurements else None

    figure = plt.figure(figsize=(1800 / 120, 1420 / 120), dpi=120, facecolor="white")  # the established 1800x1420 product
    grid = GridSpec(3, 2, figure=figure, hspace=0.42, wspace=0.16, left=0.06, right=0.985, top=0.9, bottom=0.055)
    figure.text(0.06, 0.955, f"{_preset_title(workflow_mode).title()}  ·  run summary", fontsize=14,
                fontweight="bold", color=INK)
    counts = {flag: flags.count(flag) for flag in ("cloud", "patchy cloud", "low altitude") if flags.count(flag)}
    sky_text = (", ".join(f"{n} {flag}" for flag, n in counts.items()) + " frames flagged"
                if counts else ("no frames flagged" if any(flags) else "no sky-condition flags"))
    figure.text(0.06, 0.932, f"{len(measurements)} exposures  ·  filters: {_filter_summary(measurements)}  ·  {sky_text}"
                + ("  ·  PSF fluxes fit the target's neighbours" if blended else ""), fontsize=9.5, color=INK_2)

    if workflow_mode == "exoplanet_transit":
        flux_series = [(values["relative_aperture_detrended_flux"], values["relative_aperture_detrended_flux_err"],
                        "detrended", TARGET_COLOR),
                       (values["relative_aperture_flux"], values["relative_aperture_flux_err"], "raw aperture",
                        COMPARISON_COLOR)]
    else:
        flux_series = [(values["relative_aperture_flux"], values["relative_aperture_flux_err"], "aperture",
                        COMPARISON_COLOR)]
        if np.isfinite(values["relative_psf_flux"]).any():
            flux_series.append((values["relative_psf_flux"], values["relative_psf_flux_err"],
                                "PSF (neighbours fitted)" if blended else "PSF", TARGET_COLOR))
    _time_panel(figure, grid[0, 0], times, flux_series, "Relative flux", flags=flags,
                title="Differential flux (target / comparison ensemble)")

    name = "relative_psf_flux" if blended else "relative_aperture_flux"
    flux, flux_err = values[name], values[name + "_err"]
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)
        magnitude_err = np.where(flux > 0, 1.0857 * np.abs(flux_err) / flux, np.nan)
    _time_panel(figure, grid[0, 1], times, [(magnitude, magnitude_err, "", COMPARISON_COLOR)],
                f"Δ mag ({'PSF' if blended else 'aperture'})", invert=True, flags=flags,
                title="Differential magnitude (brighter up)")
    _time_panel(figure, grid[1, 0], times, [(values["target_background"], None, "", COMPARISON_COLOR)],
                "Sky [ADU]", flags=flags, title="Sky level at the target", legend=False)
    if np.isfinite(loss).any():
        _time_panel(figure, grid[1, 1], times, [(loss, None, "", COMPARISON_COLOR)], "Cloud loss [mag]",
                    threshold=0.10, flags=flags, legend=False,
                    title="Light lost beyond clear-sky extinction (dashed: cloud flag)")
    else:
        _time_panel(figure, grid[1, 1], times, [(values["airmass"], None, "", COMPARISON_COLOR)], "Airmass",
                    flags=flags, legend=False, title="Airmass")
    seeing = values["frame_fwhm"] if np.isfinite(values["frame_fwhm"]).any() else values["target_fwhm"]
    _time_panel(figure, grid[2, 0], times, [(seeing, None, "", COMPARISON_COLOR)], "FWHM [px]", flags=flags,
                legend=False, title="Seeing (frame FWHM)")
    _time_panel(figure, grid[2, 1], times, [(values["shift_x"], None, "x", COMPARISON_COLOR),
                                            (values["shift_y"], None, "y", TARGET_COLOR)],
                "Shift [px]", flags=None, title="Alignment shift (tracking)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120, facecolor="white")
    plt.close(figure)
    return output_path
