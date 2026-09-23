from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .analysis import damped_random_walk_fit
from .models import PhotometryMeasurement, StarPosition
from .native import native_core
from .psf import MOFFAT_BETA, fit_moffat_stamp


BG = "#071019"
PANEL = "#0b1721"
GRID = "#1b3941"
TEXT = "#d9e6e8"
MUTED = "#7f9ba1"
TEAL = "#64f5d2"
PINK = "#ff4fd8"
YELLOW = "#ffc857"
VIOLET = "#c792ea"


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


def _rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rectangle(box, fill=PANEL, outline=GRID, width=2)


def _title(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, color: str = TEAL) -> None:
    draw.text((x, y), text, fill=color)


def _image_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    data: np.ndarray,
    palette: str = "magma",
    *,
    symmetric_scale: float | None = None,
    subtitle: str | None = None,
) -> None:
    _rect(draw, box)
    _title(draw, title, box[0] + 14, box[1] + 11)
    if subtitle:
        draw.text((box[0] + 14, box[1] + 29), subtitle, fill=MUTED)
    image_top = box[1] + (48 if subtitle else 38)
    image_box = (box[0] + 13, image_top, box[2] - 13, box[3] - 13)
    image = _heatmap(data, palette, symmetric_scale=symmetric_scale).resize(
        (image_box[2] - image_box[0], image_box[3] - image_box[1]),
        Image.Resampling.NEAREST,
    )
    canvas.paste(image, image_box[:2])


def _background_summary_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    background: float,
    aperture_background: float | None,
    background_noise: float,
    sample_count: int,
) -> None:
    _rect(draw, box)
    _title(draw, "BACKGROUND MODEL / CONSTANT OFFSET", box[0] + 14, box[1] + 11)
    draw.text((box[0] + 18, box[1] + 75), "PSF FIT BACKGROUND LEVEL", fill=MUTED)
    draw.text((box[0] + 18, box[1] + 104), f"{background:,.1f} ADU", fill=TEAL)
    draw.text((box[0] + 18, box[1] + 159), "APERTURE SKY ANNULUS", fill=MUTED)
    annulus_text = f"{aperture_background:,.1f} ADU" if aperture_background is not None else "--"
    draw.text((box[0] + 18, box[1] + 188), annulus_text, fill=YELLOW)
    draw.text((box[0] + 18, box[1] + 235), "OUTER-STAMP ROBUST NOISE", fill=MUTED)
    draw.text((box[0] + 18, box[1] + 264), f"{background_noise:,.1f} ADU", fill=TEXT)
    draw.text((box[0] + 18, box[1] + 311), "UNIFORM SCALAR OFFSET", fill=MUTED)
    draw.text((box[0] + 18, box[1] + 332), f"{sample_count} OUTER-STAMP PIXELS", fill=MUTED)


def _line_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, np.ndarray, str]],
    x_values: np.ndarray | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
) -> None:
    _rect(draw, box)
    _title(draw, title, box[0] + 14, box[1] + 11)
    plot = (box[0] + 46, box[1] + 44, box[2] - 17, box[3] - 33)
    draw.line((plot[0], plot[3], plot[2], plot[3]), fill=GRID, width=2)
    draw.line((plot[0], plot[1], plot[0], plot[3]), fill=GRID, width=2)
    if x_values is None:
        x_values = np.arange(max(len(data) for _, data, _ in series), dtype=float)
    else:
        x_values = np.asarray(x_values, dtype=float)
    x_finite = x_values[np.isfinite(x_values)]
    x_min = float(np.min(x_finite)) if x_finite.size else 0.0
    x_max = float(np.max(x_finite)) if x_finite.size else 1.0
    if x_max == x_min:
        x_max = x_min + 1.0
    values = np.concatenate([value[np.isfinite(value)] for _, value, _ in series])
    if values.size == 0:
        return
    low, high = float(np.min(values)), float(np.max(values))
    padding = max((high - low) * 0.12, 1e-6)
    low, high = low - padding, high + padding
    for series_index, (label, data, color) in enumerate(series):
        points = []
        for index, value in enumerate(data):
            if not np.isfinite(value) or index >= len(x_values):
                continue
            x = plot[0] + (x_values[index] - x_min) * (plot[2] - plot[0]) / (x_max - x_min)
            y = plot[3] - (float(value) - low) * (plot[3] - plot[1]) / (high - low)
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        draw.text((box[0] + 48 + series_index * 145, box[3] - 22), label, fill=color)
    if x_label:
        draw.text((plot[0], plot[3] + 16), x_label, fill=MUTED)
        draw.text((plot[2] - 180, plot[3] + 16), f"{x_min:.3f}", fill=MUTED)
        draw.text((plot[2] - 72, plot[3] + 16), f"{x_max:.3f}", fill=MUTED)
    if y_label:
        draw.text((box[0] + 14, plot[1] - 16), y_label, fill=MUTED)


def _chart_marker(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    count: int,
    active_index: int | None,
) -> None:
    if active_index is None or count <= 0:
        return
    plot = (box[0] + 46, box[1] + 44, box[2] - 17, box[3] - 33)
    x = plot[0] + active_index * (plot[2] - plot[0]) / max(count - 1, 1)
    draw.line((x, plot[1], x, plot[3]), fill=YELLOW, width=2)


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
) -> Path:
    _, aperture_background = native_core.aperture_photometry(
        data,
        target.x,
        target.y,
        aperture_radius,
        annulus_inner,
        annulus_outer,
    )
    diagnostic = _target_diagnostic(data, target, background_hint=aperture_background)
    canvas = Image.new("RGB", (2100, 1420), BG)
    draw = ImageDraw.Draw(canvas)
    preset_title = _preset_title(workflow_mode)
    draw.text((22, 20), f"NEON ASTRO // {preset_title} // {frame_name}", fill=TEAL)
    filter_name = (
        measurements[active_frame_index].filter_name
        if measurements and active_frame_index is not None and active_frame_index < len(measurements)
        else None
    )
    filter_text = f"FILTER {filter_name}" if filter_name else "FILTER UNSPECIFIED"
    draw.text(
        (22, 45),
        f"CALIBRATED / ALIGNED / {filter_text} / BACKGROUND SUBTRACTED / ROBUST MOFFAT FIT",
        fill=MUTED,
    )

    field_box = (20, 82, 660, 1085)
    _rect(draw, field_box)
    _title(draw, "ALIGNED SCIENCE FRAME", field_box[0] + 14, field_box[1] + 11)
    image_box = (field_box[0] + 14, field_box[1] + 40, field_box[2] - 14, field_box[3] - 14)
    field = _heatmap(data, "gray").resize(
        (image_box[2] - image_box[0], image_box[3] - image_box[1]), Image.Resampling.BILINEAR
    )
    canvas.paste(field, image_box[:2])
    scale_x = (image_box[2] - image_box[0]) / data.shape[1]
    scale_y = (image_box[3] - image_box[1]) / data.shape[0]
    for star, color in [(target, PINK)] + [(star, TEAL) for star in comparisons]:
        x = image_box[0] + star.x * scale_x
        y = image_box[1] + star.y * scale_y
        for radius, width in [(aperture_radius, 3), (annulus_inner, 1), (annulus_outer, 1)]:
            draw.ellipse(
                (x - radius * scale_x, y - radius * scale_y, x + radius * scale_x, y + radius * scale_y),
                outline=color,
                width=width,
            )
        draw.text((x + 9, y + 7), star.label, fill=color)

    _image_panel(canvas, draw, (690, 82, 1120, 445), "TARGET CUTOUT", diagnostic["cutout"])
    _background_summary_panel(
        draw,
        (1160, 82, 1590, 445),
        float(diagnostic["parameters"][6]),
        diagnostic["aperture_background_hint"],
        float(diagnostic["background_noise"]),
        int(diagnostic["background_sample_count"]),
    )
    _image_panel(
        canvas,
        draw,
        (1630, 82, 2060, 445),
        "BACKGROUND SUBTRACTED",
        diagnostic["subtracted"],
        subtitle=f"TARGET CUTOUT - {float(diagnostic['parameters'][6]):,.1f} ADU CONSTANT OFFSET",
    )
    _image_panel(canvas, draw, (690, 485, 1120, 848), "MOFFAT PSF MODEL", diagnostic["model"])
    residual_rms = float(diagnostic["residual_rms"])
    residual_scale = float(diagnostic["residual_scale"])
    residual_rms_fraction = float(diagnostic["residual_rms_fraction"])
    _image_panel(
        canvas,
        draw,
        (1160, 485, 1590, 848),
        "FIT RESIDUAL / SIGNED",
        diagnostic["residual"],
        "coolwarm",
        symmetric_scale=residual_scale,
        subtitle=(
            f"BLUE - | WHITE 0 | RED + // RMS {residual_rms:.0f} ADU "
            f"({100.0 * residual_rms_fraction:.1f}% PEAK)"
        ),
    )

    profile_box = (1630, 485, 2060, 848)
    _rect(draw, profile_box)
    _title(draw, "RADIAL PROFILE", profile_box[0] + 14, profile_box[1] + 11)
    plot = (profile_box[0] + 43, profile_box[1] + 45, profile_box[2] - 17, profile_box[3] - 32)
    draw.line((plot[0], plot[3], plot[2], plot[3]), fill=GRID, width=2)
    draw.line((plot[0], plot[1], plot[0], plot[3]), fill=GRID, width=2)
    radius = diagnostic["radius"]
    observed = diagnostic["observed_profile"]
    model = diagnostic["model_profile"]
    maximum_radius = max(float(np.max(radius)), 1.0)
    maximum_signal = max(float(np.max(observed)), 1.0)
    order = np.argsort(radius)
    model_points = []
    for index in order:
        x = plot[0] + float(radius[index]) / maximum_radius * (plot[2] - plot[0])
        y_observed = plot[3] - max(float(observed[index]), 0.0) / maximum_signal * (plot[3] - plot[1])
        y_model = plot[3] - max(float(model[index]), 0.0) / maximum_signal * (plot[3] - plot[1])
        draw.ellipse((x - 2, y_observed - 2, x + 2, y_observed + 2), fill=PINK)
        model_points.append((x, y_model))
    draw.line(model_points, fill=TEAL, width=3)
    draw.text((plot[0], profile_box[3] - 21), "OBSERVED", fill=PINK)
    draw.text((plot[0] + 104, profile_box[3] - 21), "MOFFAT MODEL", fill=TEAL)
    amplitude, x0, y0, alpha_x, alpha_y, theta, background, beta = diagnostic["parameters"]
    draw.text((690, 889), "MOFFAT FIT VALUES", fill=MUTED)
    draw.text((690, 920), f"AMPLITUDE  {amplitude:12.4e}", fill=TEXT)
    draw.text((690, 949), f"CENTROID   x={x0:7.3f}  y={y0:7.3f}", fill=TEXT)
    draw.text((690, 978), f"ALPHA      x={alpha_x:7.3f}  y={alpha_y:7.3f}", fill=TEXT)
    draw.text((690, 1007), f"THETA      {theta:7.3f} rad  BETA={beta:.1f}", fill=TEXT)
    draw.text(
        (690, 1036),
        f"BACKGROUND {background:12.4e}  FIT={'OK' if diagnostic['fit_ok'] else 'REJECTED'}",
        fill=TEXT,
    )
    draw.text((1290, 889), "MEASUREMENT APERTURE", fill=MUTED)
    draw.text((1290, 920), f"TARGET     {target.label}", fill=PINK)
    draw.text((1290, 949), f"ENSEMBLE   {len(comparisons):02d} COMPARISON SOURCE(S)", fill=TEAL)
    draw.text((1290, 978), f"APERTURE   {aperture_radius:.1f}px", fill=YELLOW)
    draw.text((1290, 1007), f"ANNULUS    {annulus_inner:.1f}-{annulus_outer:.1f}px", fill=YELLOW)
    if measurements:
        relative_aperture = np.asarray(
            [item.relative_aperture_flux for item in measurements], dtype=float
        )
        relative_psf = np.asarray(
            [item.relative_psf_flux for item in measurements], dtype=float
        )
        curve_box = (20, 1110, 2060, 1390)
        _line_chart(
            draw,
            curve_box,
            "FRAME TRANSIT CURVE / DETRENDED + RAW FLUX"
            if workflow_mode == "exoplanet_transit"
            else "FRAME LIGHT CURVE / DIFFERENTIAL FLUX",
            (
                [
                    (
                        "DETRENDED",
                        np.asarray(
                            [item.relative_aperture_detrended_flux for item in measurements],
                            dtype=float,
                        ),
                        YELLOW,
                    ),
                    ("RAW APERTURE", relative_aperture, TEAL),
                ]
                if workflow_mode == "exoplanet_transit"
                else [("APERTURE", relative_aperture, TEAL), ("PSF", relative_psf, PINK)]
            ),
        )
        _chart_marker(draw, curve_box, len(measurements), active_frame_index)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


def create_light_curve_summary(
    measurements: list[PhotometryMeasurement],
    output_path: Path,
    workflow_mode: str = "variable_star",
) -> Path:
    canvas = Image.new("RGB", (1800, 1420), BG)
    draw = ImageDraw.Draw(canvas)
    preset_title = _preset_title(workflow_mode)
    draw.text((22, 20), f"NEON ASTRO // {preset_title}", fill=TEAL)
    draw.text(
        (22, 45),
        f"QUICKLOOK SCIENCE PRODUCT / FILTERS: {_filter_summary(measurements)}",
        fill=MUTED,
    )
    relative_aperture = np.asarray(
        [item.relative_aperture_flux for item in measurements], dtype=float
    )
    relative_psf = np.asarray([item.relative_psf_flux for item in measurements], dtype=float)
    background = np.asarray([item.target_background for item in measurements], dtype=float)
    fwhm = np.asarray([item.target_fwhm for item in measurements], dtype=float)
    shift_x = np.asarray([item.shift_x for item in measurements], dtype=float)
    shift_y = np.asarray([item.shift_y for item in measurements], dtype=float)
    time_values = np.asarray([item.jd for item in measurements], dtype=float)
    has_time = np.isfinite(time_values).all()
    x_values = time_values if has_time else np.arange(1, len(measurements) + 1, dtype=float)
    x_label = "Time [JD]" if has_time else "Frame index"
    running_rms = _running_rms(relative_aperture)
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = -2.5 * np.log10(relative_aperture)
    detrended = np.asarray(
        [item.relative_aperture_detrended_flux for item in measurements], dtype=float
    )
    detrend_baseline = np.asarray([item.detrend_baseline for item in measurements], dtype=float)
    primary_title = (
        "DETRENDED TRANSIT FLUX [normalized]"
        if workflow_mode == "exoplanet_transit"
        else "RELATIVE FLUX [normalized]"
    )
    primary_series = (
        [("DETRENDED", detrended, YELLOW), ("RAW APERTURE", relative_aperture, TEAL)]
        if workflow_mode == "exoplanet_transit"
        else [("APERTURE", relative_aperture, TEAL), ("PSF", relative_psf, PINK)]
    )
    drw_source = detrended if workflow_mode == "exoplanet_transit" else relative_aperture
    drw_fit, drw_summary = damped_random_walk_fit(x_values, drw_source)
    if np.isfinite(drw_fit).any():
        primary_series.append(("DRW MODEL", drw_fit, VIOLET))
    _line_chart(
        draw,
        (20, 82, 880, 485),
        primary_title,
        primary_series,
        x_values=x_values,
        x_label=x_label,
        y_label="Relative flux (dimensionless)",
    )
    if np.isfinite(drw_summary.get("tau", np.nan)):
        draw.text((54, 466), f"DRW tau={drw_summary['tau']:.4g} sigma={drw_summary['sigma']:.4g}", fill=MUTED)
    secondary_title = (
        "DETREND BASELINE [relative flux]"
        if workflow_mode == "exoplanet_transit"
        else "LOCAL BACKGROUND [ADU]"
    )
    secondary_series = (
        [("BASELINE", detrend_baseline, VIOLET)]
        if workflow_mode == "exoplanet_transit"
        else [("BACKGROUND", background, YELLOW)]
    )
    _line_chart(
        draw,
        (920, 82, 1780, 485),
        secondary_title,
        secondary_series,
        x_values=x_values,
        x_label=x_label,
        y_label="Baseline" if workflow_mode == "exoplanet_transit" else "Background [ADU]",
    )
    _line_chart(
        draw,
        (20, 525, 880, 928),
        "RUNNING RMS / QC TRACE",
        [("RMS", running_rms, PINK)],
        x_values=x_values,
        x_label=x_label,
        y_label="RMS (normalized)",
    )
    _line_chart(
        draw,
        (920, 525, 1780, 928),
        "RELATIVE MAGNITUDE [mag]",
        [("MAG", magnitude, TEAL)],
        x_values=x_values,
        x_label=x_label,
        y_label="Relative magnitude [mag]",
    )
    _line_chart(
        draw,
        (20, 968, 880, 1371),
        "TARGET FWHM [PIXEL]",
        [("FWHM", fwhm, VIOLET)],
        x_values=x_values,
        x_label=x_label,
        y_label="FWHM [pix]",
    )
    _line_chart(
        draw,
        (920, 968, 1780, 1371),
        "ALIGNMENT TRANSLATION [PIXEL]",
        [("DX", shift_x, TEAL), ("DY", shift_y, PINK)],
        x_values=x_values,
        x_label=x_label,
        y_label="Translation [pix]",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path
