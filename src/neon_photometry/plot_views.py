"""Regenerate display plots from saved measurements without remeasurement."""
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from PIL import Image
from .diagnostics import create_light_curve_summary, _line_chart, _chart_marker, _measurement_values, TEAL, PINK, YELLOW
from .models import PhotometryMeasurement
from .plot_axes import measurement_time_axis
from .plot_style import plot_draw, plot_font


def render_saved_plot(csv_path: Path, kind='summary', source=None, time_axis='elapsed', workflow_mode='variable_star'):
    root = csv_path.resolve().parent
    data_path = csv_path.with_suffix('.json')
    rows = json.loads(data_path.read_text(encoding='utf-8'))
    allowed = {f.name for f in fields(PhotometryMeasurement)}
    measurements = [PhotometryMeasurement(**{k:v for k,v in row.items() if k in allowed}) for row in rows]
    x, label, origin = measurement_time_axis(measurements, time_axis)
    if not measurements:
        raise ValueError('No saved photometry measurements available')
    if kind not in {'summary', 'diagnostic'}:
        raise ValueError('Unknown plot view')
    source_path = Path(source).resolve() if source else None
    if kind == 'diagnostic' and (source_path is None or source_path.parent != root/'diagnostics' or source_path.suffix.lower() != '.png'):
        raise ValueError('Choose a diagnostic report belonging to this light curve')
    if kind == 'diagnostic':
        with Image.open(source_path) as saved:
            legacy = saved.size == (2100, 1420)
        if not legacy:
            # Current reports plot each night against BJD already; nothing to redraw.
            return dict(plot=str(source_path), time_axis=time_axis, time_label=label, time_origin_jd=origin)
    signature = f'6:{data_path.stat().st_mtime_ns}:{kind}:{time_axis}:{workflow_mode}:{source_path}'
    if source_path:
        signature += f':{source_path.stat().st_mtime_ns}'
    key = hashlib.sha256(signature.encode()).hexdigest()[:20]
    output = root/'analysis'/'plot_views'/f'{kind}_{time_axis}_{key}.png'
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        if kind == 'summary':
            create_light_curve_summary(measurements, output, workflow_mode, time_axis)
        else:
            with Image.open(source_path) as saved:
                canvas = saved.convert('RGB')
            draw = plot_draw(canvas)
            aperture = np.asarray([m.relative_aperture_flux for m in measurements], dtype=float)
            psf = np.asarray([m.relative_psf_flux for m in measurements], dtype=float)
            errors = _measurement_values(measurements, 'relative_aperture_flux_err')
            series = [('APERTURE', aperture, TEAL, errors), ('PSF', psf, PINK)]
            if workflow_mode == 'exoplanet_transit':
                series = [('RAW APERTURE', aperture, TEAL, errors), ('DETRENDED', np.asarray([m.relative_aperture_detrended_flux for m in measurements], dtype=float), YELLOW,
                                                                  _measurement_values(measurements, 'relative_aperture_detrended_flux_err'))]
            box = (20,1110,2060,1390)
            _line_chart(draw, box, 'FRAME LIGHT CURVE / DIFFERENTIAL FLUX', series, x, label, 'Flux ratio [dimensionless]')
            active = next((i for i,m in enumerate(measurements) if source_path.name == Path(m.frame).stem+'_diagnostic.png'), None)
            _chart_marker(draw, box, x, active, label)
            # Label the radial-profile axes on legacy saved frame reports too.
            draw.rectangle((1644,518,2044,544), fill='#0b1721')
            draw.text((1644,519), 'Signal [ADU]; radius [pixels]', fill='#d9e6e8', font=plot_font(20))
            canvas.save(output)
    return dict(plot=str(output), time_axis=time_axis, time_label=label, time_origin_jd=origin)
