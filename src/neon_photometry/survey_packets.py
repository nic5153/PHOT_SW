"""Local, reviewable survey evidence packets; never a reporting-service upload.

No networking is performed here. Coordinates come from the candidate centroid,
not CRVAL (the pointing centre). A missing measurement remains missing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel

from .fitsio import read_fits


REPORT_GUIDANCE = {
    "TNS": "https://www.wis-tns.org/node/20752",
    "TNS reporting guidance": "https://www.wis-tns.org/content/faq",
    "CBAT TOCP": "https://www.cbat.eps.harvard.edu/unconf/tocp_ra.html",
}
CHECK_NAMES = ("moving_objects", "tns", "cbat", "simbad", "vsx", "gaia", "panstarrs", "recent_reports")


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return _finite(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _public_context(value: Any) -> Any:
    """Exclude credentials from portable evidence and refresh context."""
    if isinstance(value, dict):
        return {str(key): _public_context(item) for key, item in value.items()
                if not any(word in str(key).casefold() for word in ("api_key", "password", "secret", "token", "credential"))}
    if isinstance(value, (list, tuple)):
        return [_public_context(item) for item in value]
    return _clean(value)


def _time_record(record: dict) -> dict:
    """Convert recorded UTC midpoint JD without inventing a timestamp."""
    result = dict(record)
    midpoint = _finite(record.get("jd_mid", record.get("jd")))
    if midpoint is None:
        result.update(jd=None, mjd=None, utc=None)
        return result
    stamp = Time(midpoint, format="jd", scale="utc", precision=6)
    result.update(jd=midpoint, mjd=float(stamp.mjd), utc=stamp.isot + "Z", time_scale="UTC")
    exposure = _finite(record.get("exposure_seconds"))
    for name, sign in (("start", -1), ("end", 1)):
        endpoint = _finite(record.get(f"jd_{name}"))
        if endpoint is not None:
            result[f"utc_{name}"] = Time(endpoint, format="jd", scale="utc", precision=6).isot + "Z"
        elif exposure is not None and exposure > 0:
            endpoint = midpoint + sign * exposure / 172800.0
            result[f"jd_{name}"] = endpoint
            result[f"utc_{name}"] = Time(endpoint, format="jd", scale="utc", precision=6).isot + "Z"
            result["interval_provenance"] = "Derived from recorded midpoint and exposure; not a measured shutter-open/close time."
    return result


def _position(candidate: dict, products: dict) -> tuple[dict, WCS | None, tuple[float, float] | None]:
    wcs = None
    xy = None
    sky = None
    x, y = _finite(candidate.get("x")), _finite(candidate.get("y"))
    if x is not None and y is not None:
        xy = (x, y)
    for key in ("discovery", "reference"):
        source = products.get(key)
        if not source:
            continue
        try:
            with fits.open(Path(source), memmap=True) as hdus:
                header = next(hdu.header.copy() for hdu in hdus
                              if hdu.header.get("NAXIS", 0) == 2)
            trial = WCS(header).celestial
            if trial.has_celestial:
                wcs = trial
                if xy is not None:
                    sky = pixel_to_skycoord(*xy, wcs, origin=0).icrs
                break
        except (OSError, ValueError, TypeError, StopIteration):
            continue
    source_label = "Candidate centroid through image WCS (zero-based pixel coordinates)"
    if sky is None:
        ra, dec = _finite(candidate.get("ra_deg")), _finite(candidate.get("dec_deg"))
        frame = str(candidate.get("coordinate_frame", "")).casefold()
        if ra is not None and dec is not None and "icrs" in frame and -90 <= dec <= 90:
            sky = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
            source_label = "Supplied candidate centroid coordinates in explicitly declared ICRS"
            if wcs is not None:
                xy = tuple(float(v) for v in skycoord_to_pixel(sky, wcs, origin=0))
    position = {"source": source_label, "pixel_origin": 0, "x": xy[0] if xy else None,
                "y": xy[1] if xy else None, "icrs": None, "fk5_j2000": None}
    if sky is not None:
        j2000 = sky.transform_to(FK5(equinox=Time("J2000")))
        position["icrs"] = {"ra_deg": float(sky.ra.deg), "dec_deg": float(sky.dec.deg)}
        position["fk5_j2000"] = {
            "ra_deg": float(j2000.ra.deg), "dec_deg": float(j2000.dec.deg),
            "ra_hms": j2000.ra.to_string(unit=u.hourangle, sep=":", precision=3, pad=True),
            "dec_dms": j2000.dec.to_string(unit=u.deg, sep=":", precision=2, pad=True, alwayssign=True),
            "frame": "FK5, equinox J2000.0; converted from ICRS with Astropy",
        }
    astrometry = candidate.get("astrometry") or {}
    formal = _finite(astrometry.get("centroid_sigma_arcsec"))
    systematic = _finite(astrometry.get("wcs_systematic_arcsec"))
    formal = formal if formal is not None and formal >= 0 else None
    systematic = systematic if systematic is not None and systematic > 0 else None
    position["uncertainty"] = {
        "formal_centroid_sigma_arcsec": formal, "wcs_systematic_arcsec": systematic,
        "total_sigma_arcsec": math.hypot(formal, systematic) if formal is not None and systematic is not None else None,
        "systematic_provenance": astrometry.get("systematic_provenance") or astrometry.get("wcs_systematic_source"),
        "note": "Formal centroid error excludes WCS systematics. Quadrature total assumes independent terms; not a validated confidence ellipse.",
    }
    return position, wcs, xy


def _external_checks(candidate: dict) -> dict:
    supplied = candidate.get("external_checks") or {}
    aliases = {"moving_objects": ("moving_objects", "moving_object", "mpc", "skybot"),
               "recent_reports": ("recent_reports", "recent_transients")}
    checks = {}
    for name in CHECK_NAMES:
        value = next((supplied[key] for key in aliases.get(name, (name,)) if key in supplied), None)
        checks[name] = dict(value) if isinstance(value, dict) else {"status": "not_checked"}
        checks[name].setdefault("status", "not_checked")
        checks[name].setdefault("note", "No verified check recorded. Absence from a catalog does not establish a new transient.")
    return checks


def _non_detection(candidate: dict, discovery: dict) -> dict:
    record = _time_record(candidate.get("last_non_detection") or {})
    errors = []
    jd = _finite(record.get("jd"))
    discovery_jd = _finite(discovery.get("jd"))
    if jd is None or discovery_jd is None or jd >= discovery_jd:
        errors.append("A measured prior UTC midpoint is required.")
    flux = _finite(record.get("forced_flux_adu", record.get("flux_adu")))
    error = _finite(record.get("forced_flux_error_adu", record.get("flux_error_adu")))
    if flux is None or error is None or error <= 0:
        errors.append("Forced flux and positive uncertainty at the candidate position are required.")
    elif flux / error >= 5:
        errors.append("Prior forced measurement is at least 5 sigma; it is not a non-detection.")
    if not record.get("position_verified"):
        errors.append("The same celestial position has not been verified in the prior image.")
    if record.get("absence_verified") is not True:
        errors.append("Inspect the prior image for a blended source and subtraction/crowding effects before calling it a non-detection.")
    if _finite(record.get("limiting_magnitude")) is None:
        errors.append("No calibrated limiting magnitude is available.")
    if _finite(record.get("limit_sigma")) != 5:
        errors.append("The reported magnitude limit must explicitly identify its 5-sigma convention.")
    calibration = record.get("calibration") or candidate.get("calibration") or {}
    if not record.get("limiting_magnitude_provenance") and not (
            calibration.get("catalog_source") and _finite(calibration.get("zeropoint")) is not None):
        errors.append("The magnitude limit has no photometric calibration provenance.")
    if not record.get("filter") or not record.get("exposure_seconds"):
        errors.append("Prior filter and exposure metadata are incomplete.")
    if error is not None and error > 0:
        record["five_sigma_flux_limit_adu"] = 5 * error
    record["valid_measured_non_detection"] = not errors
    record["review_notes"] = errors
    record["archival_information"] = candidate.get("archival_information") or None
    return record


def _limits(images: list[np.ndarray]) -> tuple[float, float]:
    samples = [a[::max(1, a.shape[0] // 300), ::max(1, a.shape[1] // 300)].ravel() for a in images]
    values = np.concatenate(samples)
    values = values[np.isfinite(values)]
    if not values.size:
        return (0., 1.)
    lo, hi = np.percentile(values, [5, 99.7])
    return float(lo), float(max(hi, lo + 1e-6))


def _orientation(ax, wcs: WCS, xy: tuple[float, float], width: float) -> None:
    """Local tangent directions from WCS; handles rotations, parity and flips."""
    center = pixel_to_skycoord(*xy, wcs, origin=0)
    vectors = []
    for label, angle in (("N", 0), ("E", 90)):
        other = center.directional_offset_by(angle * u.deg, 10 * u.arcsec)
        other_x, other_y = skycoord_to_pixel(other, wcs, origin=0)
        delta = np.array([other_x - xy[0], other_y - xy[1]], dtype=float)
        norm = np.linalg.norm(delta)
        if not np.isfinite(norm) or norm <= 0:
            return
        vectors.append((label, delta / norm))
    for label, delta in vectors:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        span = np.array([xlim[1]-xlim[0], ylim[1]-ylim[0]])
        origin = np.array([xlim[0], ylim[0]]) + np.array([.16, .17]) * span
        tip = origin + delta * .09 * min(span)
        ax.annotate(label, xy=origin, xytext=tip, xycoords="data", textcoords="data",
                    ha="center", va="center", fontsize=13, color="cyan",
                    arrowprops={"arrowstyle": "<-", "color": "cyan", "lw": 1.7})
    left = pixel_to_skycoord(xy[0] - width * .1, xy[1], wcs, origin=0)
    right = pixel_to_skycoord(xy[0] + width * .1, xy[1], wcs, origin=0)
    scale = float(left.separation(right).arcsec)
    ax.plot([.69, .89], [.11, .11], transform=ax.transAxes, color="cyan", lw=2)
    ax.text(.79, .15, f'{scale:.1f}"', transform=ax.transAxes, color="cyan", ha="center", fontsize=12)


def _finding_chart(products: dict, destination: Path, position: dict, wcs: WCS | None,
                   xy: tuple[float, float] | None, identifier: str) -> tuple[str | None, list[str]]:
    if xy is None or wcs is None:
        return None, ["Finding chart requires candidate pixel coordinates and a celestial image WCS."]
    images = {}
    notes = []
    for kind in ("reference", "discovery", "difference"):
        try:
            images[kind], _ = read_fits(Path(products[kind]))
        except (KeyError, TypeError, OSError, ValueError):
            notes.append(f"Missing or unreadable {kind} image for visual review.")
    if "discovery" not in images:
        return None, notes
    shape = images["discovery"].shape
    if any(a.shape != shape for a in images.values()):
        return None, notes + ["Reference/discovery/difference image grids differ; chart was not drawn."]
    if not (0 <= xy[0] < shape[1] and 0 <= xy[1] < shape[0]):
        return None, notes + ["Candidate centroid is outside the discovery image."]
    # The products contract requires a common, registered reference grid.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm
    fig = Figure(figsize=(15, 10), dpi=140, facecolor="#090e20")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.06, right=.98, top=.88, bottom=.075, hspace=.32, wspace=.17)
    color = "#dce9ff"
    fk5 = position.get("fk5_j2000") or {}
    title = f"{identifier} — candidate evidence / review required"
    subtitle = f"FK5 J2000: {fk5.get('ra_hms', '?')} {fk5.get('dec_dms', '?')} | centroid, not frame centre"
    fig.suptitle(title + "\n" + subtitle, color=color, fontsize=17, y=.97)
    lo, hi = _limits([images[k] for k in ("reference", "discovery") if k in images])
    norm = AsinhNorm(linear_width=max((hi-lo)*.08, 1e-6), vmin=lo, vmax=hi)
    radius = max(16, min(90, min(shape) // 5))
    x0, x1 = max(-.5, xy[0]-radius), min(shape[1]-.5, xy[0]+radius)
    y0, y1 = max(-.5, xy[1]-radius), min(shape[0]-.5, xy[1]+radius)
    panels = [("discovery", False, "Discovery: full field"), ("reference", False, "Prior reference: full field"),
              ("difference", False, "Difference: signed residuals"), ("discovery", True, "Discovery: candidate crop"),
              ("reference", True, "Prior reference: same sky position"), ("difference", True, "Difference: same sky position")]
    for index, (kind, zoom, heading) in enumerate(panels, 1):
        ax = fig.add_subplot(2, 3, index)
        ax.set_facecolor("#080a10")
        ax.set_title(heading, color=color, fontsize=13)
        ax.tick_params(colors=color, labelsize=9)
        ax.set_xlabel("Reference-grid x [pixel]", color=color, fontsize=10)
        ax.set_ylabel("Reference-grid y [pixel]", color=color, fontsize=10)
        if kind not in images:
            ax.text(.5, .5, "Image unavailable", transform=ax.transAxes, color=color, ha="center")
            continue
        source_data = images[kind]
        if zoom:
            col0, col1 = max(0, int(math.floor(x0 + .5))), min(shape[1], int(math.ceil(x1 + .5)))
            row0, row1 = max(0, int(math.floor(y0 + .5))), min(shape[0], int(math.ceil(y1 + .5)))
            data = source_data[row0:row1, col0:col1]
            extent = (col0-.5, col1-.5, row0-.5, row1-.5)
        else:
            step = max(1, max(shape) // 1400)
            data = source_data[::step, ::step]
            extent = (-.5, shape[1]-.5, -.5, shape[0]-.5)
        if kind == "difference":
            sampled = source_data[::max(1, shape[0]//300), ::max(1, shape[1]//300)]
            finite = sampled[np.isfinite(sampled)]
            bound = max(float(np.percentile(np.abs(finite), 99.5)), 1e-6) if finite.size else 1.
            ax.imshow(data, origin="lower", extent=extent, cmap="RdBu_r", vmin=-bound, vmax=bound)
        else:
            ax.imshow(data, origin="lower", extent=extent, cmap="gray", norm=norm)
        ax.plot(*xy, marker="o", ms=18 if zoom else 14, markerfacecolor="none", markeredgecolor="#ff5bbc", mew=1.5)
        if zoom:
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        _orientation(ax, wcs, xy, x1-x0 if zoom else shape[1])
    fig.text(.5, .015, "Reference and discovery share an asinh stretch; differences use a zero-centred signed scale. N/E and scale from local WCS.",
             ha="center", color=color, fontsize=10)
    fig.savefig(destination, facecolor=fig.get_facecolor())
    fig.clear()
    return str(destination), notes


def _format(value: Any, suffix: str = "") -> str:
    return "not available" if value is None or value == "" else f"{value}{suffix}"


def build_candidate_packet(candidate: dict, visit: dict, reference: dict, config: dict,
                           output_dir: Path) -> dict:
    """Write JSON, CSV and human-readable evidence, plus a WCS finding chart.

    Input image products must be aligned to a common reference grid. ``candidate``
    is a measured detection, not a celestial classification or upload instruction.
    The result always remains a local draft, even after every check is reviewed.
    """
    identifier = str(candidate.get("id") or "candidate")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier).strip("._")[:90] or "candidate"
    if slug != identifier:
        slug += "_" + hashlib.sha256(identifier.encode()).hexdigest()[:8]
    directory = Path(output_dir) / slug
    directory.mkdir(parents=True, exist_ok=True)
    products = dict(reference.get("products") or {})
    products.update(visit.get("products") or {})
    products.update(candidate.get("products") or {})
    position, wcs, xy = _position(candidate, products)
    discovery = _time_record(candidate.get("discovery") or {})
    confirmations = [_time_record(row) for row in candidate.get("confirmations", [])]
    calibration = dict(candidate.get("calibration") or {})
    non_detection = _non_detection(candidate, discovery)
    checks = _external_checks(candidate)
    blockers = list((candidate.get("readiness") or {}).get("blockers") or [])
    def block(message: str) -> None:
        if message not in blockers:
            blockers.append(message)
    if position["icrs"] is None:
        block("Candidate centroid has no verified celestial position.")
    uncertainty = position["uncertainty"]
    if uncertainty["total_sigma_arcsec"] is None:
        block("A centroid error and externally assessed WCS systematic error are required for a total coordinate uncertainty.")
    if not uncertainty["systematic_provenance"]:
        block("Record the reference catalog/residual assessment supporting the WCS systematic uncertainty.")
    if discovery.get("jd") is None:
        block("Discovery midpoint UTC/JD is missing.")
    if not discovery.get("filter") or not discovery.get("reporting_band"):
        block("Identify the actual filter and reporting passband; luminance must not be silently relabelled V.")
    if not discovery.get("instrument") and not (config.get("equipment") or {}).get("instrument"):
        block("Instrument identification is missing.")
    if not _finite(discovery.get("exposure_seconds")):
        block("Discovery exposure time is missing.")
    # Difference magnitudes may not be represented as total source magnitudes.
    flux_kind = discovery.get("flux_kind", "difference")
    discovery["flux_kind"] = flux_kind
    total_magnitude = _finite(discovery.get("total_magnitude"))
    if total_magnitude is None and flux_kind == "total":
        total_magnitude = _finite(discovery.get("magnitude"))
    discovery["reportable_total_magnitude"] = total_magnitude
    if total_magnitude is None:
        block("A calibrated total source magnitude is not available; difference flux alone is not a total discovery magnitude.")
    magnitude_error = _finite(discovery.get("total_magnitude_error", discovery.get("magnitude_error")))
    if magnitude_error is None or magnitude_error < 0:
        block("A calibrated discovery magnitude uncertainty is missing.")
    flux_error = _finite(discovery.get("flux_error_adu"))
    if flux_error is None or flux_error <= 0 or _finite(discovery.get("snr")) is None:
        block("Discovery background-subtracted flux uncertainty and measured S/N are required.")
    if not calibration.get("catalog_source") or not calibration.get("comparison_stars"):
        block("Photometric catalog provenance and comparison-star measurements require review.")
    if _finite(calibration.get("zeropoint")) is None or _finite(calibration.get("zeropoint_error")) is None:
        block("Photometric zeropoint and its uncertainty are missing.")
    threshold = max(3., _finite(config.get("confirmation_snr")) or 5.)
    independent = {}
    seen_times = set()
    for row in confirmations:
        path = str(Path(row["path"]).resolve()).casefold() if row.get("path") else ""
        snr = _finite(row.get("snr"))
        midpoint = row.get("jd")
        if path and midpoint is not None and midpoint not in seen_times and snr is not None and snr >= threshold:
            independent[path] = row
            seen_times.add(midpoint)
    if len(independent) < 3:
        block("At least three independently recorded exposures with measured detection significance are required.")
    # Registration must be assessed on independently measured positions, not a
    # shared forced aperture centre copied into every row.
    registration = candidate.get("registration_check") or (candidate.get("artifact_checks") or {}).get("registration") or {}
    if not isinstance(registration, dict) or registration.get("status") not in ("passed", "reviewed_clear"):
        block("Verify independently fitted sky centroids are stationary across exposures and detector coordinates change when the field moves.")
    archival = candidate.get("archival_information") or {}
    if not non_detection["valid_measured_non_detection"] and not (isinstance(archival, dict) and archival.get("reviewed")):
        block("A validated last non-detection or reviewed archival information is required.")
    for name, check in checks.items():
        if check.get("status") not in ("reviewed_clear", "clear", "checked_no_match", "no_match", "passed"):
            block(f"External check requires review: {name} ({check.get('status')}).")
    if checks["moving_objects"].get("status") not in ("reviewed_clear", "passed"):
        block("A Solar System catalog non-match alone does not exclude an uncatalogued or slow-moving object; review motion and ephemeris coverage.")
    artifact_checks = candidate.get("artifact_checks") or {}
    if artifact_checks.get("reviewed") is not True:
        block("Review hot pixels/darks, cosmic rays, saturation, ghosts, edges, and neighboring-star PSF consistency.")
    calibration_status = candidate.get("calibration_status") or config.get("calibration_status") or {}
    if calibration_status.get("darks_applied") is not True or calibration_status.get("flats_applied") is not True:
        block("Dark/flat calibration is missing or unverified; assess detector defects and spatial sensitivity before reporting.")
    if candidate.get("crowded_field_reviewed") is not True:
        block("Review crowded M31 background/blending and subtraction residuals; local aperture errors may understate systematic uncertainty.")
    chart, chart_notes = _finding_chart(products, directory / "finding_chart.png", position, wcs, xy, identifier)
    for note in chart_notes:
        block(note)
    equipment = dict(config.get("equipment") or {})
    equipment.update(candidate.get("equipment") or {})
    packet = {
        "schema_version": 1, "packet_type": "local_candidate_evidence_draft", "candidate_id": identifier,
        "visit_id": candidate.get("visit_id", visit.get("id")), "classification": "unclassified candidate",
        "status": "review_required", "submitted": False,
        "position": position, "discovery": discovery, "confirmations": confirmations,
        "independent_detection_count": len(independent), "confirmation_snr_threshold": threshold,
        "last_non_detection": non_detection, "calibration": calibration, "calibration_status": calibration_status,
        "equipment": equipment, "artifact_checks": artifact_checks, "registration_check": registration,
        "external_checks": checks, "readiness_blockers": blockers, "source_products": products,
        "reference": reference, "reporting_guidance": REPORT_GUIDANCE,
        "cautions": ["Candidate detection is not a nova classification or evidence of discovery priority.",
                     "A catalog non-match does not establish a new source; inspect archives and recent reports.",
                     "This is a local review packet, not a TNS/CBAT upload format. Nothing is submitted.",
                     "For unlisted instrument/filter choices, consult current service guidance and describe the actual setup as Other.",
                     "Lum/L is an instrumental luminance band unless a documented color transformation establishes a standard passband."],
    }
    paths = {"manifest": str(directory / "candidate.json"), "report": str(directory / "REVIEW.md"),
             "photometry_csv": str(directory / "photometry.csv"), "finding_chart": chart,
             "context": str(directory / "packet_context.json")}
    packet["artifacts"] = paths
    Path(paths["manifest"]).write_text(json.dumps(_public_context(packet), indent=2, allow_nan=False), encoding="utf-8")
    Path(paths["context"]).write_text(json.dumps(_public_context({"candidate": candidate, "visit": visit,
        "reference": reference, "config": config}), indent=2, allow_nan=False), encoding="utf-8")
    columns = ("path", "utc", "jd", "mjd", "utc_start", "utc_end", "exposure_seconds", "filter", "instrument",
               "ra_deg", "dec_deg", "x", "y", "detector_x", "detector_y", "flux_adu", "flux_error_adu", "flux_kind",
               "total_flux_adu", "total_flux_error_adu", "snr", "magnitude", "magnitude_error", "reporting_band",
               "fwhm_pixels", "sky_adu", "airmass", "flags")
    with Path(paths["photometry_csv"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                          for key, value in _clean(row).items()} for row in confirmations)
    j2000 = position.get("fk5_j2000") or {}
    lines = [f"# {identifier} — local candidate review", "", "**DRAFT — review required. Nothing has been submitted. This is not an upload format.**", "",
             "An unclassified candidate is not a confirmed nova or a claim of discovery priority.", "", "## Candidate position", "",
             f"- FK5 J2000.0 centroid: {_format(j2000.get('ra_hms'))} {_format(j2000.get('dec_dms'))}.",
             f"- ICRS coordinates: {json.dumps(position.get('icrs'))}.",
             f"- Formal centroid error: {_format(uncertainty['formal_centroid_sigma_arcsec'], ' arcsec')}.",
             f"- WCS systematic: {_format(uncertainty['wcs_systematic_arcsec'], ' arcsec')}; provenance: {_format(uncertainty['systematic_provenance'])}.",
             f"- Quadrature uncertainty: {_format(uncertainty['total_sigma_arcsec'], ' arcsec')}. {uncertainty['note']}",
             "", "## Discovery and independent exposures", "",
             f"- UTC midpoint: {_format(discovery.get('utc'))}; JD {_format(discovery.get('jd'))}; MJD {_format(discovery.get('mjd'))} (UTC).",
             f"- Filter: {_format(discovery.get('filter'))}; reporting band: {_format(discovery.get('reporting_band'))}; exposure: {_format(discovery.get('exposure_seconds'), ' s')}.",
             f"- Background-subtracted {flux_kind} flux: {_format(discovery.get('flux_adu'))} ± {_format(discovery.get('flux_error_adu'))} ADU; S/N {_format(discovery.get('snr'))}.",
             f"- Calibrated total magnitude: {_format(total_magnitude)} ± {_format(discovery.get('total_magnitude_error', discovery.get('magnitude_error')))} mag.",
             f"- Qualifying independent exposures: {len(independent)} (S/N ≥ {threshold:g}); see photometry.csv for timing and diagnostics.",
             "", "## Prior evidence", "", f"Validated measured last non-detection: {non_detection['valid_measured_non_detection']}.",
             "", "```json", json.dumps(_clean(non_detection), indent=2), "```", "", "## Required review", ""]
    lines.extend(f"- [ ] {message}" for message in blockers)
    lines.extend(["", "## Images", "", "![Candidate finding chart](finding_chart.png)" if chart else "Finding chart unavailable.", "",
                  "Reference/discovery share a display stretch. The signed difference has its own symmetric scale; display stretch does not change measurements.",
                  "", "## Calibration, instrument and diagnostics", "", "```json", json.dumps(_clean({"calibration": calibration, "equipment": equipment,
                  "calibration_status": calibration_status, "artifact_checks": artifact_checks, "registration_check": registration}), indent=2), "```", "",
                  "## Catalog and Solar System checks", "", "Results and provenance are in candidate.json. Missing, failed, or unauthenticated checks remain unresolved.", ""])
    lines.extend(f"- {name}: {value.get('status')} — {value.get('note', '')}" for name, value in checks.items())
    lines.extend(["", "## Reporting guidance", ""])
    lines.extend(f"- [{name}]({url})" for name, url in REPORT_GUIDANCE.items())
    lines.extend(["", "Before reporting, confirm current form requirements, observers, affiliations and instrument/filter choices manually.", ""])
    Path(paths["report"]).write_text("\n".join(lines), encoding="utf-8")
    return {"candidate_id": identifier, "status": "review_required", "submitted": False, "blockers": blockers,
            "independent_detection_count": len(independent), **paths}
