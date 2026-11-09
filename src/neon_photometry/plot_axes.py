"""Display coordinates only; never change stored exposure timestamps."""
import numpy as np


def time_axis_coordinates(values, mode='elapsed', *, has_jd=True):
    if mode not in {'elapsed', 'jd'}:
        raise ValueError('Time axis must be elapsed or jd')
    values = np.asarray(values, dtype=float)
    if not has_jd:
        return values.copy(), 'Frame index [frame; timestamps unavailable]', None
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError('No finite exposure timestamps available')
    origin = float(np.min(finite))
    if mode == 'jd':
        return values.copy(), 'Julian Date [UTC days]', origin
    return values - origin, 'Time since start [days]', origin


def measurement_time_axis(measurements, mode='elapsed'):
    jd = np.asarray([item.jd for item in measurements], dtype=float)
    has_jd = bool(jd.size and np.isfinite(jd).all())
    return time_axis_coordinates(jd if has_jd else np.arange(1, len(jd)+1), mode, has_jd=has_jd)


def time_segments(values, *, min_gap=None, max_segments=8):
    """(start, end) ranges separated by observing gaps, for broken time axes.

    Two nights a few days apart would otherwise squeeze each night's data
    into a thin sliver. A gap must exceed ``min_gap`` (e.g. 0.2 day between
    nights), 20 median samplings and 12% of the span to split the axis.
    """
    values = np.asarray(values, dtype=float)
    finite = np.sort(values[np.isfinite(values)])
    if finite.size < 2:
        value = float(finite[0]) if finite.size else 0.0
        return [(value, value)]
    differences = np.diff(finite)
    positive = differences[differences > 0]
    span = float(finite[-1] - finite[0])
    threshold = max(20 * float(np.median(positive)) if positive.size else 0.0, 0.12 * span, min_gap or 0.0)
    breaks = np.nonzero(differences > threshold)[0] if span > 0 else np.zeros(0, int)
    if breaks.size >= max_segments:
        breaks = np.sort(breaks[np.argsort(differences[breaks])[::-1][:max_segments - 1]])
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [finite.size - 1]])
    return [(float(finite[s]), float(finite[e])) for s, e in zip(starts, ends)]


def nice_ticks(low, high, count=5):
    """Round tick values inside [low, high] and the step between them."""
    if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
        return [float(low)] if np.isfinite(low) else [], 1.0
    raw = (high - low) / max(count - 1, 1)
    magnitude = 10 ** np.floor(np.log10(raw))
    best = None
    # The round step whose tick count is closest to the request (ties: coarser).
    for step in sorted({f * m for f in (1, 2, 2.5, 5) for m in (magnitude / 10, magnitude, magnitude * 10)}):
        start = np.ceil(low / step - 1e-9) * step
        ticks = [float(t) for t in np.arange(start, high + step * 1e-6, step) if low - step * 1e-6 <= t <= high + step * 1e-6]
        if not ticks:
            continue
        score = abs(len(ticks) - count)
        if best is None or score <= best[0]:
            best = (score, ticks, float(step))
    return (best[1], best[2]) if best else ([float(low)], 1.0)


def tick_label(value, step):
    """Fixed-point label with just enough decimals for the tick step."""
    if step <= 0 or not np.isfinite(step):
        return f'{value:.4g}'
    exponent = int(np.floor(np.log10(step) + 1e-9))
    # A 2.5 step needs one more digit than its exponent suggests (0.025, but 250 not 250.0).
    decimals = max(0, -exponent + (1 if abs(step / 10 ** exponent - 2.5) < 1e-6 else 0))
    text = f'{value:.{min(decimals, 8)}f}'
    return '0' if text.strip('-0.') == '' else text


def axis_offset(values, label):
    """Large axis values (Julian Dates) are shown as offsets: (offset, new label)."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size or float(np.min(np.abs(finite))) < 1e4:
        return 0.0, label
    offset = float(np.floor(np.min(finite)))
    unit = ''
    if '[' in label:
        name, unit = label.split('[', 1)
        return offset, f'{name.strip()} − {offset:.0f} [{unit}'
    return offset, f'{label} − {offset:.0f}'
