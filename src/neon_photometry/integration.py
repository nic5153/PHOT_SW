"""Exposure accounting; integration excludes readout, gaps and rejected frames."""
import math


def integration_summary(frames, *, reviewed=False):
    groups = {}
    for item in frames:
        if item.get('frame_type', 'light' if reviewed else '') != 'light':
            continue
        name = str(item.get('filter_name') or 'Unspecified').strip() or 'Unspecified'
        key = name.upper()
        group = groups.setdefault(key, dict(filter_name=name, lights=0, seconds=0., missing_exposures=0,
                                            accepted_lights=0, accepted_seconds=0., accepted_missing_exposures=0))
        group['lights'] += 1
        accepted = item.get('included', True) is not False
        group['accepted_lights'] += int(accepted)
        try:
            exposure = float(item.get('exposure'))
        except (TypeError, ValueError):
            exposure = float('nan')
        if math.isfinite(exposure) and exposure > 0:
            group['seconds'] += exposure
            if accepted:
                group['accepted_seconds'] += exposure
        else:
            group['missing_exposures'] += 1
            group['accepted_missing_exposures'] += int(accepted)
    rows = [groups[k] for k in sorted(groups)]
    totals = {key: sum(row[key] for row in rows) for key in ('lights','seconds','missing_exposures','accepted_lights','accepted_seconds','accepted_missing_exposures')}
    return dict(filters=rows, total=totals, reviewed=reviewed)
