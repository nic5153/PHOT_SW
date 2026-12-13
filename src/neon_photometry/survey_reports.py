"""Candidate review material: stamps, light curves, a report draft and an HTML index.

Everything is written locally under ``candidates/``. The report text follows the
fields a TNS AT report or CBAT TOCP submission asks for, so a confirmed
candidate can be reported quickly, but nothing is ever submitted from here.
"""
from __future__ import annotations

import html
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

from .epoch_survey import Survey, _clean, _iso, _mjd, _write_text, galaxy_radius, sexagesimal

REPORT_STATUSES = ("new", "confirmed")


def _cutout(survey: Survey, record: dict, name: str, x: float, y: float, half: int) -> np.ndarray | None:
    from .epoch_search import read_product
    try:
        data, header = read_product(survey, record, name, full=False)
    except (OSError, KeyError, FileNotFoundError):
        return None
    ix, iy = int(round(x)) - header["GRIDX0"], int(round(y)) - header["GRIDY0"]
    out = np.full((2 * half + 1, 2 * half + 1), np.nan, np.float32)
    y0, y1, x0, x1 = iy - half, iy + half + 1, ix - half, ix + half + 1
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(data.shape[0], y1), min(data.shape[1], x1)
    if sy1 <= sy0 or sx1 <= sx0:
        return None
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = data[sy0:sy1, sx0:sx1]
    return out


def _limits(image: np.ndarray, symmetric: bool = False) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if not finite.size:
        return 0.0, 1.0
    if symmetric:
        spread = float(np.percentile(np.abs(finite), 99)) or 1.0
        return -spread, spread
    low, high = np.percentile(finite, [5, 99.5])
    return float(low), float(high if high > low else low + 1)


def _stamps(survey: Survey, item: dict, records: dict, path: Path) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reference = survey.reference(item["field"])
    if reference is None:
        return None
    x, y = (float(v) for v in reference.wcs.world_to_pixel_values(item["ra"], item["dec"]))
    half = 30
    summary = item["summary"]
    panels = []
    iy, ix = int(round(y)), int(round(x))
    ref_cut = reference.data[max(0, iy - half):iy + half + 1, max(0, ix - half):ix + half + 1]
    panels.append(("reference", ref_cut, False))
    chosen = [summary.get("first_detection_visit")]
    detected = [r for r in sorted(item["lc"].values(), key=lambda r: r["jd"]) if r.get("detected")]
    if detected and detected[-1]["visit"] not in chosen:
        chosen.append(detected[-1]["visit"])
    for visit_id in [v for v in chosen if v in records][:2]:
        record = records[visit_id]
        grid = survey.reference(record["field"]) if record.get("field") else None
        if grid is None:
            continue
        vx, vy = (float(v) for v in grid.wcs.world_to_pixel_values(item["ra"], item["dec"]))
        science = _cutout(survey, record, "sci", vx, vy, half)
        difference = _cutout(survey, record, "diff", vx, vy, half)
        if science is not None:
            panels.append((f"{visit_id} science", science, False))
        if difference is not None:
            panels.append((f"{visit_id} difference", difference, True))
    figure, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.3), facecolor="#0b0f14")
    axes = np.atleast_1d(axes)
    stretch = _limits(np.concatenate([p[1].ravel() for p in panels if not p[2]]))
    for axis, (title, image, signed) in zip(axes, panels):
        low, high = _limits(image, True) if signed else stretch
        axis.imshow(image, origin="lower", cmap="RdBu_r" if signed else "gray", vmin=low, vmax=high, interpolation="nearest")
        axis.plot([half - 6, half - 2], [half, half], color="#ffcc00", lw=1)
        axis.plot([half + 2, half + 6], [half, half], color="#ffcc00", lw=1)
        axis.plot([half, half], [half - 6, half - 2], color="#ffcc00", lw=1)
        axis.plot([half, half], [half + 2, half + 6], color="#ffcc00", lw=1)
        axis.set_title(title, color="#d8e1ea", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f"{item['object']}  {item['name']}  (1 px = {reference.meta.get('pixel_scale_arcsec', 1):.2f}\", N up, E left)",
                    color="#d8e1ea", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=110, facecolor=figure.get_facecolor())
    plt.close(figure)
    return path.name


def _light_curve(item: dict, path: Path) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted((r for r in item["lc"].values() if r.get("snr") is not None), key=lambda r: r["jd"])
    if not rows:
        return None
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, facecolor="#0b0f14",
                                         gridspec_kw={"height_ratios": [2, 1]})
    for axis in (top, bottom):
        axis.set_facecolor("#0b0f14")
        axis.tick_params(colors="#d8e1ea", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#5b6b7c")
    mjd = np.array([r["jd"] - 2400000.5 for r in rows])
    detected = np.array([bool(r.get("detected")) for r in rows])
    mags = np.array([r.get("mag") if r.get("mag") is not None else np.nan for r in rows], float)
    errors = np.array([r.get("mag_err") if r.get("mag_err") is not None else np.nan for r in rows], float)
    limits = np.array([r.get("lim_mag_5sigma") if r.get("lim_mag_5sigma") is not None else np.nan for r in rows], float)
    if np.isfinite(mags[detected]).any():
        top.errorbar(mjd[detected], mags[detected], yerr=errors[detected], fmt="o", color="#4fd1c5", ms=4, label="detection (S/N>=5)")
    weak = ~detected & np.isfinite(mags)
    if weak.any():
        top.errorbar(mjd[weak], mags[weak], yerr=errors[weak], fmt="o", mfc="none", color="#90a4b8", ms=4, label="3<=S/N<5")
    upper = ~detected & ~np.isfinite(mags) & np.isfinite(limits)
    if upper.any():
        top.plot(mjd[upper], limits[upper], "v", color="#f6ad55", ms=5, label="5-sigma limit")
    if np.isfinite(np.concatenate([mags, limits])).any():
        top.invert_yaxis()
    top.set_ylabel("G (Gaia-calibrated Lum)", color="#d8e1ea", fontsize=9)
    top.legend(fontsize=7, facecolor="#0b0f14", labelcolor="#d8e1ea", edgecolor="#5b6b7c")
    flux = np.array([r.get("flux", np.nan) for r in rows], float)
    flux_err = np.array([r.get("flux_err", np.nan) for r in rows], float)
    bottom.errorbar(mjd, flux, yerr=flux_err, fmt=".", color="#a3bffa", ms=3)
    bottom.axhline(0, color="#5b6b7c", lw=0.8)
    bottom.set_ylabel("difference flux", color="#d8e1ea", fontsize=9)
    bottom.set_xlabel("MJD (UTC)", color="#d8e1ea", fontsize=9)
    top.set_title(f"{item['object']}  {item['name']}", color="#d8e1ea", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=110, facecolor=figure.get_facecolor())
    plt.close(figure)
    return path.name


def report_text(survey: Survey, item: dict, records: dict) -> str:
    s = item["summary"]
    ra_hms, dec_dms = sexagesimal(item["ra"], item["dec"])
    reference = survey.reference(item["field"])
    meta = reference.meta if reference is not None else {}
    first = records.get(s.get("first_detection_visit")) or {}
    frames = first.get("frames", [])
    exposure = f"{len(frames)} x {frames[0]['exposure']:g} s" if frames else "n/a"
    galaxy = survey.config.get("galaxy")
    offset = ""
    if galaxy:
        east = (item["ra"] - galaxy["ra"]) * math.cos(math.radians(galaxy["dec"])) * 3600
        north = (item["dec"] - galaxy["dec"]) * 3600
        offset = (f"{abs(east):.1f}\" {'E' if east > 0 else 'W'}, {abs(north):.1f}\" {'N' if north > 0 else 'S'} of the "
                  f"{galaxy['name']} nucleus (elliptical radius {galaxy_radius(galaxy, item['ra'], item['dec']):.2f} R25)")
    astrometry = meta.get("astrometry") or {}
    systematic = astrometry.get("rms_arcsec")
    total = math.hypot(s["pos_err_arcsec"] or 0, systematic or 0) if systematic is not None else s["pos_err_arcsec"]

    def magnitude(value, error=None):
        if value is None:
            return "n/a"
        return f"{value:.2f}" + (f" +/- {error:.2f}" if error is not None else "")

    lines = [
        f"{item['object']}  ({item['name']})  -- DRAFT, review before reporting; nothing has been submitted",
        "",
        f"Status: {s['status']}  Type (pipeline guess): {s['type']}",
        f"RA, Dec (J2000/ICRS): {ra_hms}  {dec_dms}   ({item['ra']:.6f}, {item['dec']:+.6f} deg)",
        f"Position uncertainty: {total:.2f}\" (centroid {s['pos_err_arcsec'] or 0:.2f}\"; astrometric rms vs Gaia DR3 "
        f"{'n/a' if systematic is None else f'{systematic:.2f}'}\")" if total is not None else "Position uncertainty: n/a",
        f"Host/offset: {offset}" if offset else "",
        "",
        f"Discovery (first detection): {_iso(s['first_detection_jd']) or 'n/a'}  MJD {_mjd(s['first_detection_jd']) or 'n/a'}",
        f"Discovery magnitude: {magnitude(s['discovery_mag'], s['discovery_mag_err'])}  (S/N {s['discovery_snr'] or 0:.1f}; "
        "filter: Clear/luminance, calibrated to Gaia G)",
        f"Last non-detection: {_iso(s['last_nondetection_jd']) or 'none in this survey'}"
        + (f"  limit > {s['last_nondetection_limit']:.2f} (5 sigma)" if s.get("last_nondetection_limit") else ""),
        f"Latest detection: {_iso(s['latest_jd']) or 'n/a'}  mag {magnitude(s['latest_mag'])}; peak {magnitude(s['peak_mag'])}",
        f"Detections: {s['n_detections']} of {s['n_visits_covered']} visits covered; nights detected {s['n_epochs_detected']}; "
        f"same-night confirmation {'yes' if s['same_night_confirmed'] else 'no'}",
        f"Pre-discovery signal in forced photometry: {'yes' if s['pre_discovery_signal'] else 'no'}",
        "",
        f"Instrument: {survey.config.get('instrument') or 'ATR585M'} on {survey.config.get('telescope') or '150 mm f/3.8 reflector'}; "
        f"exposure {exposure} per visit stack",
        f"Reference: {meta.get('id', 'n/a')} built from {len(meta.get('visits', []))} visit(s) on {', '.join(meta.get('nights', []))}",
        f"Flags: {', '.join(sorted(set(s.get('flag_counts', {})) | set(s.get('reasons', {})))) or 'none'}",
        "",
        "Checks before reporting (see candidate.json for catalogue results when enabled):",
        "  [ ] Inspect stamps.png: point-like in the difference, no dipole, no bright-star residual",
        "  [ ] Minor planets: SkyBoT / MPC MPChecker at the discovery time",
        "  [ ] Known objects: TNS, CBAT TOCP (M31 novae), VSX, SIMBAD; Gaia/PS1 for a quiescent counterpart",
        "  [ ] Confirm in a second visit or a second telescope if not yet same-night confirmed",
        "  Report: https://www.wis-tns.org (AT report) and/or CBAT TOCP for M31 novae",
    ]
    return "\n".join(line for line in lines if line is not None) + "\n"


def write_reports(survey: Survey, objects: list[dict], detections: dict) -> None:
    directory = survey.root / "candidates"
    records = survey.visits_state
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for item in objects:
            s = item["summary"]
            folder = directory / item["object"]
            files = {}
            if s["status"] in REPORT_STATUSES:
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    files["stamps"] = _stamps(survey, item, records, folder / "stamps.png")
                except Exception as exc:  # review material must never stop the search
                    survey.detail(f"{item['object']}: stamps failed ({exc})")
                try:
                    files["lc"] = _light_curve(item, folder / "lc.png")
                except Exception as exc:
                    survey.detail(f"{item['object']}: light curve failed ({exc})")
                _write_text(folder / "report.txt", report_text(survey, item, records))
                if survey.config.get("catalog_checks") and not item.get("external_checks"):
                    from .survey_catalogs import check_candidate_catalogs
                    item["external_checks"] = check_candidate_catalogs(
                        {"ra_deg": item["ra"], "dec_deg": item["dec"], "discovery": {"jd": s["first_detection_jd"]}}, survey.config)
                _write_text(folder / "candidate.json", json.dumps(_clean({
                    "object": item["object"], "name": item["name"], "ra": item["ra"], "dec": item["dec"], "field": item["field"],
                    "summary": s, "detections": [detections[i] for i in item["detections"] if i in detections],
                    "external_checks": item.get("external_checks")}), indent=2))
            rows.append((item, files))
    _write_index(survey, rows)


def _write_index(survey: Survey, rows: list) -> None:
    order = {"confirmed": 0, "new": 1, "unconfirmed": 2, "rejected": 3}
    rows = sorted(rows, key=lambda pair: (order.get(pair[0]["summary"]["status"], 9), -(pair[0]["summary"].get("max_snr") or 0)))
    body = []
    for item, files in rows[:500]:
        s = item["summary"]
        ra_hms, dec_dms = sexagesimal(item["ra"], item["dec"])
        images = "".join(f'<a href="{item["object"]}/{name}"><img src="{item["object"]}/{name}" alt="{key}"></a>'
                         for key, name in files.items() if name)
        mag = s["latest_mag"] if s["latest_mag"] is not None else s["discovery_mag"]
        body.append(
            f'<tr class="{html.escape(s["status"])}"><td><b>{html.escape(item["object"])}</b><br><small>{html.escape(item["name"])}</small></td>'
            f'<td>{html.escape(s["status"])}<br><small>{html.escape(s["type"])}</small></td>'
            f'<td>{ra_hms}<br>{dec_dms}</td><td>{_iso(s["first_detection_jd"]) or ""}</td>'
            f'<td>{"" if mag is None else f"{mag:.2f}"}</td><td>{s["n_detections"]}/{s["n_visits_covered"]}</td>'
            f'<td>{"" if s["max_snr"] is None else format(s["max_snr"], ".1f")}</td>'
            f'<td><small>{html.escape(", ".join(sorted(set(s.get("flag_counts", {})) | set(s.get("reasons", {})))))}</small></td>'
            f'<td class="images">{images}</td>'
            f'<td>{"<a href=" + chr(34) + item["object"] + "/report.txt" + chr(34) + ">report</a>" if files else ""} '
            f'<a href="lc/lc_{item["object"]}.csv">lc.csv</a></td></tr>')
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(survey.config['name'])} candidates</title><style>
:root{{--bg:#0b0f14;--fg:#d8e1ea;--muted:#8796a8;--line:#223040;--ok:#4fd1c5;--new:#f6ad55;--bad:#6b7785}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}}
h1{{font-size:18px;margin:0 0 4px}} p{{color:var(--muted);margin:0 0 12px}}
table{{border-collapse:collapse;width:100%}} td,th{{border-bottom:1px solid var(--line);padding:6px;vertical-align:top;text-align:left}}
th{{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--bg)}}
tr.confirmed td:first-child{{border-left:3px solid var(--ok)}} tr.new td:first-child{{border-left:3px solid var(--new)}}
tr.rejected{{color:var(--bad)}} .images img{{height:120px;margin-right:4px}} a{{color:#90cdf4}}
.wrap{{overflow-x:auto}}</style></head><body>
<h1>{html.escape(survey.config['name'])} transient candidates</h1>
<p>Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.
Drafts for review; nothing is submitted. Full tables: <a href="candidates_all.csv">candidates_all.csv</a>,
<a href="detections.csv">detections.csv</a>, <a href="alerts.csv">alerts.csv</a>.</p>
<div class="wrap"><table><thead><tr><th>Candidate</th><th>Status</th><th>RA / Dec</th><th>First detection (UTC)</th><th>Mag</th>
<th>Det/visits</th><th>Max S/N</th><th>Flags</th><th>Stamps / light curve</th><th>Files</th></tr></thead><tbody>
{''.join(body)}
</tbody></table></div></body></html>"""
    _write_text(survey.root / "candidates" / "index.html", page)
