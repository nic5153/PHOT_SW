"""Readable time-series panels for the raster (PIL) reports.

One panel per observing night when the series has gaps (a broken axis),
round tick values with gridlines, small markers with error whiskers, binned
medians over dense data, robust y-limits (outliers are drawn as edge arrows,
not allowed to flatten the curve) and a legend in the panel header.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import ImageDraw

from .plot_axes import axis_offset, nice_ticks, tick_label, time_segments
from .plot_style import plot_font

GRID = "#1b3941"
FAINT = "#12272e"
TEXT = "#d9e6e8"
MUTED = "#7f9ba1"
PANEL = "#0b1721"
LINE_LABELS = {"SMOOTHER", "BASELINE", "MODEL", "FIT", "DETREND BASELINE"}
SEGMENT_GAP = 18


def _mix(color: str, other: str = PANEL, weight: float = 0.45) -> str:
    a = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(weight * p + (1 - weight) * q):02x}" for p, q in zip(a, b))


@dataclass
class XAxis:
    plot: tuple[int, int, int, int]
    segments: list[tuple[float, float, float, float]]   # value_lo, value_hi, px_lo, px_hi
    offset: float
    label: str

    def __call__(self, value: float) -> float | None:
        if not np.isfinite(value):
            return None
        value = float(value) - self.offset
        for lo, hi, p0, p1 in self.segments:
            if lo - 1e-12 <= value <= hi + 1e-12:
                return p0 if hi == lo else p0 + (value - lo) * (p1 - p0) / (hi - lo)
        return None


def x_axis(plot: tuple[int, int, int, int], x_values, x_label: str, *, broken: bool = True) -> XAxis:
    """Pixel mapping for the time axis, split at observing gaps."""
    x_values = np.asarray(x_values, dtype=float)
    offset, label = axis_offset(x_values, x_label)
    shifted = x_values - offset
    days = "day" in x_label.lower() or "julian" in x_label.lower()
    ranges = time_segments(shifted, min_gap=0.2 if days else None) if broken else None
    if not ranges:
        finite = shifted[np.isfinite(shifted)]
        ranges = [(float(finite.min()), float(finite.max()))] if finite.size else [(0.0, 1.0)]
    total = sum(hi - lo for lo, hi in ranges)
    # Every night gets readable width even when it is short.
    widths = np.array([max(hi - lo, 0.15 * total if total > 0 else 1.0, 1e-9) for lo, hi in ranges])
    usable = plot[2] - plot[0] - SEGMENT_GAP * (len(ranges) - 1)
    widths = widths / widths.sum() * usable
    segments, cursor = [], float(plot[0])
    for (lo, hi), width in zip(ranges, widths):
        pad = (hi - lo) * 0.03 if hi > lo else 0.5
        segments.append((lo - pad, hi + pad, cursor, cursor + width))
        cursor += width + SEGMENT_GAP
    return XAxis(plot, segments, offset, label)


def robust_range(arrays: list[np.ndarray], *, pad: float = 0.1) -> tuple[float, float]:
    values = np.concatenate([np.asarray(a, dtype=float)[np.isfinite(a)] for a in arrays if len(a)] or [np.zeros(0)])
    if not values.size:
        return 0.0, 1.0
    low, high = (np.percentile(values, [0.5, 99.5]) if values.size > 40 else (values.min(), values.max()))
    if high <= low:
        spread = max(abs(float(low)) * 0.01, 1e-6)
        low, high = low - spread, high + spread
    span = high - low
    return float(low - pad * span), float(high + pad * span)


def _binned(x: np.ndarray, y: np.ndarray, axis: XAxis) -> list[tuple[float, float, float]]:
    """Median-binned points per night segment: (x, y, error of the median)."""
    result = []
    for lo, hi, _, _ in axis.segments:
        inside = np.isfinite(x) & np.isfinite(y) & (x - axis.offset >= lo) & (x - axis.offset <= hi)
        count = int(inside.sum())
        if count < 60:
            continue
        order = np.argsort(x[inside])
        xs, ys = x[inside][order], y[inside][order]
        size = max(5, count // 30)
        for start in range(0, count - size // 2, size):
            bx, by = xs[start:start + size], ys[start:start + size]
            if by.size >= 3:
                spread = 1.4826 * np.median(np.abs(by - np.median(by)))
                result.append((float(np.median(bx)), float(np.median(by)), float(1.2533 * spread / np.sqrt(by.size))))
    return result


def draw_time_panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, series: list[tuple],
                    x_values, x_label: str, y_label: str, *, invert_y: bool = False, broken: bool = True,
                    title_size: int = 24, line_labels: set[str] | None = None) -> XAxis:
    """Series are (label, values, color[, 1-sigma errors]); labels in ``line_labels`` draw as lines."""
    line_labels = LINE_LABELS if line_labels is None else line_labels
    draw.rectangle(box, fill=PANEL, outline=GRID, width=2)
    draw.text((box[0] + 14, box[1] + 11), title, fill="#64f5d2", font=plot_font(title_size, True))
    draw.text((box[0] + 14, box[1] + 45), y_label, fill=TEXT, font=plot_font(20))
    plot = (box[0] + 100, box[1] + 82, box[2] - 22, box[3] - 64)
    x_values = np.asarray(x_values if x_values is not None else np.arange(max(len(s[1]) for s in series)), dtype=float)
    axis = x_axis(plot, x_values, x_label, broken=broken)
    data_series = [s for s in series if s[0].upper() not in line_labels]
    low, high = robust_range([np.asarray(s[1], dtype=float) for s in (data_series or series)])

    def py(value: float) -> float:
        fraction = (value - low) / (high - low)
        return plot[1] + fraction * (plot[3] - plot[1]) if invert_y else plot[3] - fraction * (plot[3] - plot[1])

    # Grid and y ticks (magnitudes: brighter is up).
    ticks, step = nice_ticks(low, high, 5)
    font_small = plot_font(18)
    for tick in ticks:
        y = py(tick)
        for _, _, p0, p1 in axis.segments:
            draw.line((p0, y, p1, y), fill=FAINT, width=1)
        text = tick_label(tick, step)
        draw.text((plot[0] - 10 - draw.textlength(text, font=font_small), y - 11), text, fill=MUTED, font=font_small)
    # Night panels: axis line, x ticks, break marks.
    for index, (lo, hi, p0, p1) in enumerate(axis.segments):
        draw.line((p0, plot[3], p1, plot[3]), fill=GRID, width=2)
        draw.line((p0, plot[1], p0, plot[3]), fill=GRID, width=1 if index else 2)
        count = max(2, int((p1 - p0) // 150))
        xticks, xstep = nice_ticks(lo, hi, count + 1)
        for tick in xticks:
            x = p0 + (tick - lo) * (p1 - p0) / (hi - lo) if hi > lo else p0
            draw.line((x, plot[3], x, plot[3] + 6), fill=GRID, width=1)
            draw.line((x, plot[1], x, plot[3]), fill=FAINT, width=1)
            text = tick_label(tick, xstep)
            width = draw.textlength(text, font=font_small)
            draw.text((min(max(x - width / 2, p0), p1 - width), plot[3] + 8), text, fill=MUTED, font=font_small)
        if index:
            gap_x = p0 - SEGMENT_GAP / 2
            for dx in (-4, 4):
                draw.line((gap_x + dx - 4, plot[3] + 6, gap_x + dx + 4, plot[3] - 6), fill=MUTED, width=2)
    draw.text((plot[0], plot[3] + 32), axis.label + ("  (one panel per night)" if len(axis.segments) > 1 else ""),
              fill=MUTED, font=plot_font(20))
    # Data.
    legend = []
    for series_index, item in enumerate(series):
        label, values, color = item[:3]
        values = np.asarray(values, dtype=float)
        errors = np.asarray(item[3], dtype=float) if len(item) > 3 and item[3] is not None else None
        is_line = label.upper() in line_labels
        if is_line:
            points = []
            for x_value, value in sorted(zip(x_values, values), key=lambda pair: pair[0]):
                px = axis(x_value)
                if px is None or not np.isfinite(value):
                    if len(points) > 1:
                        draw.line(points, fill=color, width=3)
                    points = []
                    continue
                points.append((px, min(max(py(value), plot[1]), plot[3])))
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            legend.append((label, color, "line"))
            continue
        finite = int(np.isfinite(values).sum())
        radius = 3 if finite < 250 else 2
        whisker = _mix(color)
        for index, (x_value, value) in enumerate(zip(x_values, values)):
            px = axis(x_value)
            if px is None or not np.isfinite(value):
                continue
            y = py(value)
            if y < plot[1] or y > plot[3]:
                edge = plot[1] if y < plot[1] else plot[3]
                direction = 1 if edge == plot[1] else -1
                draw.polygon([(px - 4, edge + direction * 7), (px + 4, edge + direction * 7), (px, edge)], fill=color)
                continue
            if errors is not None and index < len(errors) and np.isfinite(errors[index]) and errors[index] > 0:
                half = abs(errors[index] * (plot[3] - plot[1]) / (high - low))
                draw.line((px, max(plot[1], y - half), px, min(plot[3], y + half)), fill=whisker, width=1)
            draw.ellipse((px - radius, y - radius, px + radius, y + radius), fill=color)
        legend.append((label, color, "dot"))
        if series_index == 0:
            bins = _binned(x_values, values, axis)
            for bx, by, berr in bins:
                px, y = axis(bx), py(by)
                if px is None or not plot[1] <= y <= plot[3]:
                    continue
                half = abs(berr * (plot[3] - plot[1]) / (high - low))
                draw.line((px, max(plot[1], y - half), px, min(plot[3], y + half)), fill=TEXT, width=2)
                draw.ellipse((px - 6, y - 6, px + 6, y + 6), fill=TEXT, outline=PANEL, width=2)
            if bins:
                legend.append(("BINNED MEDIAN", TEXT, "big"))
    _legend(draw, box, legend, draw.textlength(title, font=plot_font(title_size, True)),
            draw.textlength(y_label, font=plot_font(20)))
    return axis


def _legend(draw: ImageDraw.ImageDraw, box, items, title_width: float, label_width: float) -> None:
    """Right-aligned legend in the header row, else the y-label row, else split over both."""
    font = plot_font(18)
    widths = [26 + draw.textlength(label, font=font) + 16 for label, _, _ in items]
    rows = [(box[1] + 13, box[2] - box[0] - title_width - 50), (box[1] + 46, box[2] - box[0] - label_width - 50)]
    if sum(widths) <= rows[0][1]:
        layout = [(rows[0][0], items)]
    elif sum(widths) <= rows[1][1]:
        layout = [(rows[1][0], items)]
    else:
        split, used = 0, 0.0
        for width in widths:
            if used + width > rows[0][1]:
                break
            used += width
            split += 1
        layout = [(rows[0][0], items[:split]), (rows[1][0], items[split:])]
    for top, row in layout:
        x = box[2] - 16
        for label, color, kind in reversed(row):
            x -= draw.textlength(label, font=font)
            draw.text((x, top), label, fill=TEXT if kind == "big" else color, font=font)
            x -= 24
            cy = top + 12
            if kind == "line":
                draw.line((x, cy, x + 18, cy), fill=color, width=3)
            else:
                r = 6 if kind == "big" else 4
                draw.ellipse((x + 9 - r, cy - r, x + 9 + r, cy + r), fill=color)
            x -= 16


def draw_marker(draw: ImageDraw.ImageDraw, axis: XAxis, x_value: float, color: str = "#ffc857") -> None:
    px = axis(x_value)
    if px is not None:
        draw.line((px, axis.plot[1], px, axis.plot[3]), fill=color, width=2)
