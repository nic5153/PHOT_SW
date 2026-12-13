"""Light-curve files for transit databases, with a submission-readiness report.

Nothing here uploads anything: the files are written next to the transit fit
for the observer to check and submit by hand.

* VarAstro / Exoplanet Transit Database (var.astro.cz): a plain text file whose
  first column is the Julian date and second the brightness. VarAstro works in
  magnitudes, so the file holds BJD_TDB, the differential magnitude (0 at the
  out-of-transit level) and its error, with no header. The time standard is
  chosen on the upload form.
* AAVSO Exoplanet Database: the report format of the Exoplanet WebObs Users
  Guide (rev. 1.0; the layout EXOTIC writes), ``#TYPE=EXOPLANET`` ...
  ``#DATE,DIFF,ERR,DETREND_1,DETREND_2``, with the raw normalised flux, its
  error, the airmass and the fitted baseline. Measurements carry at most 8
  decimals and errors and detrend values 6, the database's field sizes; a CMOS
  camera is reported as OBSTYPE=CCD and named in NOTES, as the guide asks.

Both files hold the frames the fit used (cloud-flagged and clipped points left
out) and the raw, not detrended, differential flux normalised to its
out-of-transit median. The per-point errors are the photometry's, scaled up so
the fit's reduced chi-square is 1, so they are never smaller than the real
scatter; they are never scaled down.

The readiness report sorts what the automatic checks find into three levels:
problems that would make a submission wrong ("not ready"), weaker points worth
a look ("review"), and checks that cannot be made from the data at all (the
capture PC's clock, the star's identity, the AAVSO observer and filter codes),
which are always listed for the observer to confirm.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SUBMISSION_DIR = "submission"
# The software credited in submitted files (transit and variable-star AAVSO reports): a generic
# description, not the workstation's name.
SOFTWARE = "Custom Python photometry pipeline"
# AAVSO filter codes for the imaging filters this workstation sees; anything
# else is written as given and flagged for the observer to confirm.
AAVSO_FILTERS = {
    "R": ("TR", "tri-colour red, the AAVSO code for an RGB imaging filter"),
    "RED": ("TR", "tri-colour red, the AAVSO code for an RGB imaging filter"),
    "G": ("TG", "tri-colour green, the AAVSO code for an RGB imaging filter"),
    "GREEN": ("TG", "tri-colour green, the AAVSO code for an RGB imaging filter"),
    "B": ("TB", "tri-colour blue, the AAVSO code for an RGB imaging filter"),
    "BLUE": ("TB", "tri-colour blue, the AAVSO code for an RGB imaging filter"),
    "L": ("CV", "clear/luminance reported with V-band comparison magnitudes"),
    "LUM": ("CV", "clear/luminance reported with V-band comparison magnitudes"),
    "CLEAR": ("CV", "clear/luminance reported with V-band comparison magnitudes"),
}
MIN_DETECTION_SIGMA = 3.0
MAX_DISAGREEMENT_SIGMA = 3.0


def clean_obscode(value) -> str | None:
    """An AAVSO observer code (letters and digits, at most 5: the AAVSO limit), upper-cased; None when blank."""
    text = str(value or "").strip().upper()
    if not text:
        return None
    if not re.fullmatch(r"[A-Z0-9]{1,5}", text):
        raise ValueError("The AAVSO observer code is 1-5 letters or digits, e.g. ABCD")
    return text


def star_name(planet: str | None) -> str | None:
    """Host star of a planet designation: 'TOI-6034 b' and 'WASP-12b' -> 'TOI-6034', 'WASP-12'."""
    if not planet:
        return None
    name = re.sub(r"[\s-]*[b-z]$", "", planet.strip())
    return name or None


def _night(jd: float) -> str:
    return (datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=float(jd) - 2451545.0)).strftime("%Y-%m-%d")


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", text).strip("_") or "target"


def _observation_header(csv_path: Path, frame: str) -> dict:
    """Binning, instrument and capture software from the first frame's FITS header, when the run's manifest is near."""
    from .epoch_survey import native_path

    for folder in list(csv_path.parents)[:3]:
        manifest = folder / "calibration_manifest.json"
        if not manifest.exists():
            continue
        try:
            frames = json.loads(manifest.read_text(encoding="utf-8")).get("frames") or []
        except (OSError, ValueError):
            return {}
        for entry in frames:
            names = {Path(str(entry.get(key) or "")).name for key in ("source", "calibrated", "aligned")}
            if frame not in names:
                continue
            for key in ("calibrated", "source", "aligned"):
                path = native_path(entry.get(key) or "")
                if str(path) and path.exists():
                    try:
                        from astropy.io import fits
                        header = fits.getheader(path)
                    except (OSError, ValueError):
                        continue
                    binning = (header.get("XBINNING"), header.get("YBINNING") or header.get("XBINNING"))
                    return {
                        "binning": f"{int(binning[0])}x{int(binning[1])}" if binning[0] else None,
                        "instrument": header.get("INSTRUME"), "telescope": header.get("TELESCOP"),
                        "focal_length_mm": header.get("FOCALLEN"), "software": header.get("CREATOR") or header.get("SWCREATE"),
                        "egain": header.get("EGAIN"), "date_obs": header.get("DATE-OBS"),
                        "site_latitude": header.get("SITELAT"), "site_longitude": header.get("SITELONG"),
                        "site_elevation_m": header.get("SITEELEV"), "filter": header.get("FILTER"),
                    }
            return {}
    return {}


def _comparisons(csv_path: Path) -> int | None:
    import csv
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            values = {row.get("comparisons_used") for row in csv.DictReader(handle)}
        counts = [int(float(v)) for v in values if v not in (None, "")]
        return max(counts) if counts else None
    except (OSError, ValueError):
        return None


def submission_readiness(result: dict, *, error_scale: float, header: dict, obscode: str | None,
                         aavso_filter: tuple[str, str]) -> dict:
    """Automatic checks of a transit fit for database submission; nothing is uploaded."""
    s, coverage = result["summary"], result["coverage"]
    data = result["data"]
    blockers: list[str] = []
    review: list[str] = []
    tc_err_min = (s.get("tc_err") or float("nan")) * 1440

    if data.time_label != "BJD_TDB":
        blockers.append(f"Times are {data.time_label}, not BJD_TDB: the photometry has no barycentric times for most "
                        "frames. Check the target coordinates (WCS) and measure the light curves again.")
    if not s.get("planet"):
        blockers.append("No planet name: use Look up (or --planet) so the files name the right star and planet and the "
                        "depth and mid-time are compared with the catalogue.")
    if not coverage["ingress_observed"] and not coverage["egress_observed"]:
        blockers.append("Neither ingress nor egress was observed, so the mid-time is not measured.")
    snr = s.get("depth_snr")
    if snr is None or not np.isfinite(snr) or snr < MIN_DETECTION_SIGMA:
        blockers.append(f"The transit is detected at only {snr if snr is not None else float('nan'):.1f} sigma; below "
                        f"{MIN_DETECTION_SIGMA:.0f} sigma the mid-time is not usable.")
    sigma = s.get("depth_difference_sigma")
    if sigma is not None and np.isfinite(sigma) and abs(sigma) > MAX_DISAGREEMENT_SIGMA:
        blockers.append(f"The depth differs from the catalogue's {s['expected_depth_ppt']:.1f} ppt by {sigma:+.1f} sigma: "
                        "a wrong or blended star, a variable comparison star, or a bad night. Find the cause first.")
    if "o_minus_c_min" in s and s.get("o_minus_c_err_min"):
        oc_sigma = s["o_minus_c_min"] / s["o_minus_c_err_min"]
        if abs(oc_sigma) > MAX_DISAGREEMENT_SIGMA:
            blockers.append(f"O - C is {s['o_minus_c_min']:+.1f} ± {s['o_minus_c_err_min']:.1f} min ({oc_sigma:+.1f} sigma). "
                            "That is far more often a clock or time-system error than a real timing variation: check "
                            "the capture PC's clock and the time stamps before anything else.")
    for check in result.get("checks") or []:
        if abs(check.get("sigma", 0.0)) >= MAX_DISAGREEMENT_SIGMA:
            blockers.append(f"Check star {check['label']} shows a transit-like dip ({check['sigma']:+.1f} sigma): "
                            "systematics, not only the planet, shape this light curve.")

    if coverage["ingress_observed"] != coverage["egress_observed"]:
        missing = "egress" if coverage["ingress_observed"] else "ingress"
        review.append(f"Partial transit (no {missing}): the mid-time leans on the catalogue shape. ETD accepts partial "
                      "transits; timing projects prefer full ones.")
    elif coverage["ingress_observed"]:
        shortest = min(coverage["baseline_before_h"], coverage["baseline_after_h"])
        if shortest < max(0.5, s["t14_hours"] / 2):
            review.append(f"Short out-of-transit baseline ({coverage['baseline_before_h']:.1f} h before, "
                          f"{coverage['baseline_after_h']:.1f} h after): an hour or more on each side pins the baseline "
                          "and the mid-time.")
    if coverage["in_transit_points"] < 10:
        review.append(f"Only {coverage['in_transit_points']} points inside the transit.")
    if not result.get("checks"):
        review.append("No check stars: add two or three field stars of similar brightness as extra targets, so the "
                      "fit shows they stay flat while the planet transits.")
    if s["beta"] > 1.2:
        review.append(f"Correlated noise (beta {s['beta']:.2f}): the mid-time error may still be optimistic.")
    for variant in result.get("robustness") or []:
        if np.isfinite(tc_err_min) and abs(variant["tc_shift_min"]) > tc_err_min:
            review.append(f"With {variant['variant']} the mid-time moves {variant['tc_shift_min']:+.1f} min, more than "
                          f"its ± {tc_err_min:.1f} min error.")
        if not 0.8 <= variant["depth_ratio"] <= 1.25:
            review.append(f"With {variant['variant']} the depth is {variant['depth_ratio']:.0%} of the main result.")
    if error_scale > 2:
        gain = header.get("egain")
        review.append(f"The photometry's error bars were {error_scale:.1f}x smaller than the real scatter"
                      + (f" (the FITS header says EGAIN = {gain} e-/ADU, which capture software often writes as a "
                         "placeholder)" if gain is not None else "")
                      + ". The files use errors scaled to the scatter; set the camera's real gain for future runs.")

    software = header.get("software") or "the capture software"
    manual = [
        f"The capture PC's clock was synchronised (NTP or GPS) that night. Time stamps come from {software} on that "
        "PC and cannot be checked from the images; a clock that is a minute off moves the mid-time by a minute.",
        f"The measured star is {star_name(s.get('planet')) or 'the host star'}: compare the finder chart with the "
        "archive position.",
        ("AAVSO observer code: " + obscode) if obscode else
        "AAVSO observer code is not set: enter it in the transit options (or edit #OBSCODE in the AAVSO file).",
        f"AAVSO filter code {aavso_filter[0]}: {aavso_filter[1]}. If this filter is a photometric one (Johnson/Cousins "
        "or Sloan), use that code instead.",
        "Recommended for a first submission: reduce the same night once with HOPS, EXOTIC or AstroImageJ; the mid-time "
        "and depth should agree within their errors.",
    ]
    if not header.get("binning"):
        manual.append("Binning could not be read from the frames: check #BINNING in the AAVSO file.")
    status = "not_ready" if blockers else ("review" if review else "ready")
    return {"status": status, "blockers": blockers, "review": review, "manual": manual}


STATUS_TEXT = {
    "not_ready": "NOT READY: fix the problems below before submitting.",
    "review": "REVIEW: no errors found, but look at the points below before submitting.",
    "ready": "READY: the automatic checks found nothing; finish the manual checks before uploading.",
}


def write_submission_files(result: dict, csv_path: Path, product_dir: Path, *, obscode: str | None = None,
                           aavso_filter: str | None = None, cmos: bool = True) -> dict:
    """VarAstro/ETD and AAVSO light-curve files plus a readiness report below ``product_dir/submission``.

    ``cmos``: the camera has a CMOS sensor (nearly every current astronomy camera); the AAVSO file then
    says so in NOTES while keeping OBSTYPE=CCD, as the AAVSO guide asks."""
    data, fit, s = result["data"], result["fit"], result["summary"]
    folder = Path(product_dir) / SUBMISSION_DIR
    folder.mkdir(parents=True, exist_ok=True)
    error_scale = float(max(1.0, math.sqrt(max(fit.reduced_chi2, 0.0))))
    header = _observation_header(Path(csv_path), data.frames[0] if data.frames else "")
    filter_name = str(data.filters[0]) if data.filters.size else ""
    if aavso_filter:
        filter_code = (aavso_filter.strip().upper(), "set in the transit options")
    else:
        filter_code = AAVSO_FILTERS.get(filter_name.upper(), (filter_name or "CV", "the filter name as recorded; "
                                                              "confirm it against the AAVSO filter list"))
    readiness = submission_readiness(result, error_scale=error_scale, header=header, obscode=obscode,
                                     aavso_filter=filter_code)

    contacts = result["contacts"]
    outside = (data.t < contacts["t1"]) | (data.t > contacts["t4"])
    level = float(np.median(data.flux[outside])) if outside.sum() >= 5 else float(np.median(fit.baseline))
    flux = data.flux / level
    err = data.err * error_scale / level
    baseline = fit.baseline / level
    star = star_name(s.get("planet"))
    night = _night(data.t.min())
    files: dict[str, str] = {}
    if star:
        stem = f"{_safe(star)}_{night}_{_safe(filter_name or 'nofilter')}"
        varastro = folder / f"{stem}_varastro.txt"
        magnitude = -2.5 * np.log10(flux)
        magnitude_err = 2.5 / math.log(10) * err / flux
        varastro.write_text("".join(f"{t:.6f} {m:.5f} {e:.5f}\n" for t, m, e in zip(data.t, magnitude, magnitude_err)),
                            encoding="utf-8")
        files["varastro"] = str(varastro.resolve())

        aavso = folder / f"{stem}_aavso.txt"
        ephemeris = result["ephemeris"]
        priors = []
        if ephemeris.get("period"):
            priors.append(f"Period={ephemeris['period']:.7f}" + (f" +/- {ephemeris['period_err']:.7f}"
                                                                if ephemeris.get("period_err") else ""))
        priors += [f"a/R*={s['a_rs']:.4f}", f"inc={s['inclination_deg']:.3f}", "ecc=0",
                   f"u1={s['limb_darkening'][0]:.3f}", f"u2={s['limb_darkening'][1]:.3f}"]
        results = [f"Tc={s['tc']:.6f} +/- {(s.get('tc_err') or float('nan')):.6f}",
                   f"Rp/R*={s['rp_rs']:.5f} +/- {(s.get('rp_rs_err') or float('nan')):.5f}",
                   f"Duration={s['t14_hours'] / 24:.5f}"]
        excluded = ", ".join(f"{n} {k}" for k, n in (s.get("excluded_frames") or {}).items())
        comparisons = _comparisons(Path(csv_path))
        camera = str(header.get("instrument") or "").strip()
        residual_ppt = float(np.std((data.flux - fit.model) / level)) * 1000
        check_notes = [f"check star {c['label']} depth {c['depth'] * 1000:+.1f} +/- {c['depth_err'] * 1000:.1f} ppt"
                       for c in result.get("checks") or []]
        notes = "; ".join(item for item in (
            f"Differential photometry ({data.flux_label})"
            + (f" against {comparisons} comparison stars" if comparisons else ""),
            ("CMOS camera" + (f" ({camera})" if camera else "") + " reported as OBSTYPE=CCD") if cmos
            else (f"camera {camera}" if camera else ""),
            "DIFF is raw normalised flux (not detrended) and DETREND_2 the fitted multiplicative baseline "
            f"({s['baseline']})",
            f"residual RMS {residual_ppt:.1f} ppt per {data.exposure_days * 86400:.0f} s exposure",
            f"errors scaled x{error_scale:.2f} to the scatter about the fit",
            *check_notes,
            f"frames left out: {excluded}" if excluded else "",
            "times are exposure midpoints",
        ) if item).replace(",", ";")
        lines = [
            "#TYPE=EXOPLANET", f"#OBSCODE={obscode or ''}", "#SECONDARY_OBSCODES=",
            f"#SOFTWARE={SOFTWARE}", "#DELIM=,", "#DATE_TYPE=BJD_TDB", "#OBSTYPE=CCD",
            f"#STAR_NAME={star}", f"#EXOPLANET_NAME={s['planet']}", f"#BINNING={header.get('binning') or '1x1'}",
            f"#EXPOSURE_TIME={data.exposure_days * 86400:.0f}", f"#NOTES={notes}",
            "#DETREND_PARAMETERS=AIRMASS, FITTED BASELINE", "#MEASUREMENT_TYPE=Rnflux",
            f"#FILTER={filter_code[0]}", "#PRIORS=" + ",".join(priors), "#RESULTS=" + ",".join(results),
            "#DATE,DIFF,ERR,DETREND_1,DETREND_2",
        ]
        # Field sizes of the AAVSO database: the measurement Decimal(15,8), error and detrend values Decimal(12,6).
        rows = [f"{t:.8f},{f:.7f},{e:.6f},{(a if np.isfinite(a) else 0.0):.6f},{b:.6f}"
                for t, f, e, a, b in zip(data.t, flux, err, data.airmass, baseline)]
        aavso.write_text("\n".join(lines + rows) + "\n", encoding="utf-8")
        files["aavso"] = str(aavso.resolve())

    report = {
        **readiness, "status_text": STATUS_TEXT[readiness["status"]], "files": files, "error_scale": error_scale,
        "points": int(data.t.size), "star": star, "planet": s.get("planet"), "night": night, "filter": filter_name,
        "aavso_filter": filter_code[0], "observation": {k: v for k, v in header.items() if v is not None},
    }
    text = folder / "readiness.txt"
    text.write_text(_readiness_text(report, result, level_note=bool(outside.sum() >= 5)), encoding="utf-8")
    report["report"] = str(text.resolve())
    (folder / "readiness.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _readiness_text(report: dict, result: dict, *, level_note: bool) -> str:
    s, data = result["summary"], result["data"]
    tc_err_min = (s.get("tc_err") or float("nan")) * 1440
    out = [f"{report['planet'] or 'Unknown planet'} - transit of {report['night']} UTC ({report['filter']}) - "
           "submission readiness", "", report["status_text"], ""]
    for title, items, mark in (("Must fix before submitting", report["blockers"], "  - "),
                               ("Look at before submitting", report["review"], "  - "),
                               ("Check yourself (cannot be checked from the data)", report["manual"], "  [ ] ")):
        if items:
            out.append(title + ":")
            out += [mark + item for item in items]
            out.append("")
    excluded = sum((s.get("excluded_frames") or {}).values()) + int(s.get("clipped") or 0)
    out += [
        "What the files contain:",
        f"  {report['points']} frames" + (f" ({excluded} left out by sky conditions or clipping, as in the fit)"
                                         if excluded else "") + f"; {data.flux_label};",
        "  raw differential flux normalised to the " + ("out-of-transit median" if level_note else "fitted baseline")
        + f"; errors scaled x{report['error_scale']:.2f} to the scatter about the fit (never scaled down);",
        "  times are BJD_TDB at exposure midpoints." if data.time_label == "BJD_TDB" else
        f"  times are {data.time_label}.", "",
    ]
    if report["files"]:
        out += ["Files:",
                f"  VarAstro / ETD: {Path(report['files']['varastro']).name} - columns BJD_TDB, magnitude "
                "(0 = out-of-transit level), magnitude error; no header.",
                f"  AAVSO: {Path(report['files']['aavso']).name} - EXOTIC-style header; AAVSO checks the file when "
                "it is uploaded and shows it before it is accepted.", "",
                "VarAstro upload form (var.astro.cz, Upload observation):",
                f"  Star name: {report['star']}",
                "  Time standard: BJD (TDB) - not the geocentric JD the form starts with",
                "  Brightness in: Magnitudes",
                f"  Phot. band: {report['filter']}" + (" (RGB imaging filter)" if report["aavso_filter"].startswith("T")
                                                     else ""),
                f"  JD from / to: {data.t.min():.6f} / {data.t.max():.6f}",
                "  Station / instrument: " + (" / ".join(str(v) for v in (report["observation"].get("telescope"),
                                                                        report["observation"].get("instrument")) if v)
                                              or "your telescope and camera"),
                f"  Then 'Determine transit parameters': planet {report['planet']}; fit JDmid, duration and depth;"
                f" impact factor {s['impact_parameter']:.3f}; linear detrend.",
                f"  Their fit should give a mid-time near {s['tc']:.5f} (± {tc_err_min:.1f} min here); a difference of "
                "more than about two of those errors is worth finding out about before saving.", ""]
    else:
        out += ["No light-curve files were written: give the planet name first.", ""]
    out.append("Nothing has been uploaded; these files are for you to check and submit.")
    return "\n".join(out) + "\n"
