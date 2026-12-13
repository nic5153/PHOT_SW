"""Submission packages: everything a database's upload form asks for, in one folder.

Made from a saved light curve (photometry.csv) without measuring the images
again: the transit is fitted with the chosen options, as "Run transit fit"
does, and each package folder below ``analysis/submission`` gets

* AAVSO Exoplanet Database (Submit Observation): the report file, the field
  image the form requires (the plate-solved stack with its RA/Dec grid, the
  target, the comparison stars and the check stars marked), the light-curve
  figure, and README.txt with what goes in each form field. The AAVSO guide's
  image limits are kept: at most 10 images, under 2 MB together.
* VarAstro / Exoplanet Transit Database: the data file, the light-curve
  figure and README.txt with the upload form's values.

Comparison-star positions come from the request (the app's Comparisons box),
else from photometry_sources.json, which photometry runs write beside each
light curve. Nothing is uploaded.
"""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np

from .finder import _directions, _wcs
from .fitsio import read_fits
from .models import StarPosition
from .periods import _measured_position
from .transit_submission import SUBMISSION_DIR, _comparisons

DATABASES = ("aavso", "varastro")
PACKAGE_DIRS = {"aavso": "AAVSO_package", "varastro": "VarAstro_package"}
SOURCES_FILE = "photometry_sources.json"
AAVSO_IMAGE_LIMIT_BYTES = 2_000_000   # the AAVSO form: "total size of image(s) less than 2 MB"
AAVSO_IMAGE_LIMIT_FILES = 10
FIELD_CHART_TARGET_BYTES = 900_000


def parse_databases(value) -> list[str]:
    text = str(value or "aavso").strip().lower()
    if text == "both":
        return list(DATABASES)
    if text not in DATABASES:
        raise ValueError("The package database must be aavso, varastro or both")
    return [text]


def parse_stars(value) -> list[StarPosition]:
    """Comparison stars from a request: a list of {label, x, y}, or 'label, x, y' lines (the app's Comparisons box)."""
    if not value:
        return []
    if isinstance(value, str):
        items = []
        for line in (line.strip() for line in value.splitlines()):
            if not line:
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 2:
                parts = ["", *parts]
            if len(parts) != 3:
                raise ValueError(f"Comparison star '{line}' is not 'label, x, y'")
            items.append({"label": parts[0], "x": parts[1], "y": parts[2]})
        value = items
    stars = []
    for index, item in enumerate(value):
        if isinstance(item, str):
            stars += parse_stars(item)
            continue
        try:
            stars.append(StarPosition.from_dict(item, f"COMP-{index + 1}"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Comparison star {item!r} needs x and y pixel positions") from exc
    return stars


def write_sources_record(folder: Path, target: StarPosition, comparisons: list[StarPosition]) -> Path:
    """Where the target and its comparison stars were measured (pixels on the aligned stack's grid)."""
    path = Path(folder) / SOURCES_FILE
    path.write_text(json.dumps({
        "frame": "aligned_stack.fits pixel grid (0-based x, y)",
        "target": {"label": target.label, "x": float(target.x), "y": float(target.y)},
        "comparisons": [{"label": star.label, "x": float(star.x), "y": float(star.y)} for star in comparisons],
    }, indent=2), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def run_folder(csv_path: Path) -> Path | None:
    """The photometry run folder (the one holding aligned_stack.fits) of a light curve."""
    folder = Path(csv_path).parent
    for candidate in (folder, *list(folder.parents)[:2]):
        if (candidate / "aligned_stack.fits").exists():
            return candidate
    return None


def _star_position(csv_path: Path) -> dict | None:
    """Where a light curve's star was measured: the photometry's own record, else the finder chart's."""
    saved = _read_json(Path(csv_path).parent / SOURCES_FILE).get("target")
    if saved and saved.get("x") is not None:
        return {"x": float(saved["x"]), "y": float(saved["y"])}
    measured = _measured_position(csv_path)
    if measured and measured.get("x") is not None:
        return {"x": float(measured["x"]), "y": float(measured["y"])}
    return None


def field_stars(csv_path: Path, *, comparisons: list[StarPosition] | None, check_csvs=()) -> dict:
    """Target, comparison and check stars of a light curve, with where each position came from."""
    csv_path = Path(csv_path)
    target = _star_position(csv_path)
    saved = _read_json(csv_path.parent / SOURCES_FILE).get("comparisons") or []
    if comparisons:
        comps, source = [{"label": s.label, "x": s.x, "y": s.y} for s in comparisons], "the Comparisons box in the app"
    elif saved:
        comps, source = [{"label": s.get("label"), "x": float(s["x"]), "y": float(s["y"])} for s in saved], \
            "the photometry run's record"
    else:
        comps, source = [], None
    checks = []
    for path in check_csvs:
        position = _star_position(Path(path))
        if position:
            checks.append({"label": Path(path).parent.name, **position})
    return {"target": target, "comparisons": comps, "comparison_source": source, "checks": checks,
            "comparisons_used": _comparisons(csv_path)}


COMPARISON_FLUX_TOLERANCE = 0.10


def _aperture_flux(image: np.ndarray, x: float, y: float, radius: float, inner: float, outer: float) -> float | None:
    """Sky-subtracted aperture sum at (x, y), after a centroid step of at most 3 px."""
    size = int(np.ceil(outer)) + 4
    for _ in range(2):
        ix, iy = int(round(x)), int(round(y))
        if iy - size < 0 or ix - size < 0 or iy + size >= image.shape[0] or ix + size >= image.shape[1]:
            return None
        box = np.asarray(image[iy - size:iy + size + 1, ix - size:ix + size + 1], dtype=np.float64)
        yy, xx = np.mgrid[-size:size + 1, -size:size + 1]
        distance = np.hypot(xx + ix - x, yy + iy - y)
        sky = float(np.nanmedian(box[(distance >= inner) & (distance <= outer)]))
        weights = np.clip(np.nan_to_num(box - sky), 0, None) * (distance <= radius)
        if weights.sum() <= 0:
            return None
        cx, cy = ix + float((weights * xx).sum() / weights.sum()), iy + float((weights * yy).sum() / weights.sum())
        if np.hypot(cx - x, cy - y) > 3:
            break
        x, y = cx, cy
    return float(np.nansum(box[distance <= radius] - sky))


def comparison_flux_check(stack: np.ndarray, csv_path: Path, target: dict, comparisons: list[dict]) -> dict | None:
    """Do the marked comparison stars give the comparison/target flux ratio the photometry recorded?

    The ratio is measured on the aligned stack with the run's aperture and compared with the median of the
    per-frame ratios in photometry.json; a wrong or missing star changes it by far more than seeing does."""
    try:
        frames = json.loads((Path(csv_path).parent / "photometry.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not comparisons or not isinstance(frames, list) or not frames:
        return None
    ratios = []
    for frame in frames:
        try:
            target_flux, comparison_flux = float(frame["target_aperture_flux"]), float(frame["comparison_aperture_flux"])
        except (KeyError, TypeError, ValueError):
            continue
        if target_flux > 0 and comparison_flux > 0:
            ratios.append(comparison_flux / target_flux)
    try:
        radius, inner, outer = (float(frames[0][key]) for key in ("aperture_radius_px", "annulus_inner_px",
                                                                   "annulus_outer_px"))
    except (KeyError, TypeError, ValueError):
        return None
    if len(ratios) < 3:
        return None
    target_flux = _aperture_flux(stack, float(target["x"]), float(target["y"]), radius, inner, outer)
    fluxes = [_aperture_flux(stack, float(s["x"]), float(s["y"]), radius, inner, outer) for s in comparisons]
    if not target_flux or target_flux <= 0 or any(f is None for f in fluxes):
        return None
    recorded, measured = float(np.median(ratios)), float(sum(fluxes) / target_flux)
    return {"recorded_ratio": recorded, "stack_ratio": measured, "agreement": measured / recorded,
            "matches": abs(measured / recorded - 1) <= COMPARISON_FLUX_TOLERANCE}


def _sexagesimal(ra: float, dec: float) -> str:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    return SkyCoord(ra * u.deg, dec * u.deg).to_string("hmsdms", sep=":", precision=1)


def _save_jpeg(figure, destination: Path, target_bytes: int) -> int:
    from PIL import Image

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=figure.dpi, facecolor="white")
    image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    for quality in (92, 85, 75, 65):
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=quality, optimize=True)
        if out.tell() <= target_bytes or quality == 65:
            destination.write_bytes(out.getvalue())
            return out.tell()
    return destination.stat().st_size


def write_field_chart(run_dir: Path, destination: Path, *, target: dict, comparisons: list[dict], checks: list[dict],
                      name: str, night: str, target_note: str = "", csv_path: Path | None = None) -> dict:
    """The plate-solved field with an RA/Dec grid and the target, comparison and check stars marked (JPEG).

    With ``csv_path`` the comparison stars are also checked against the light curve's recorded fluxes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    stack, header = read_fits(Path(run_dir) / "aligned_stack.fits")
    wcs = _wcs(header)
    if wcs is None:
        raise ValueError("aligned_stack.fits has no plate solution (WCS), so the field image cannot show coordinates; "
                         "plate-solve the run (Solve WCS) and generate the package again")
    flux_check = comparison_flux_check(stack, csv_path, target, comparisons) if csv_path else None
    scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0)
    stars = [("target", target)] + [("comparison", s) for s in comparisons] + [("check", s) for s in checks]
    xs = np.array([float(s["x"]) for _, s in stars])
    ys = np.array([float(s["y"]) for _, s in stars])
    margin = 120.0 / scale
    half = max(360.0 / scale, (np.ptp(xs) / 2 + margin), (np.ptp(ys) / 2 + margin))
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    x0, x1 = int(max(0, np.floor(cx - half))), int(min(stack.shape[1], np.ceil(cx + half)))
    y0, y1 = int(max(0, np.floor(cy - half))), int(min(stack.shape[0], np.ceil(cy + half)))
    crop = np.asarray(stack[y0:y1, x0:x1], dtype=np.float64)
    crop = crop - np.nanmedian(crop)
    finite = crop[np.isfinite(crop)]
    lo, hi = np.percentile(finite, [5.0, 99.7]) if finite.size else (0.0, 1.0)
    shown = np.arcsinh(12 * np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1)) / np.arcsinh(12)
    local = wcs.slice((slice(y0, y1), slice(x0, x1)))
    north, east = _directions(wcs, cx, cy)

    rows = len(stars)
    legend_inches = 0.35 + 0.24 * min(rows, 15)
    height = 8.15 + legend_inches
    figure = plt.figure(figsize=(8.6, height), dpi=110, facecolor="white")
    ax = figure.add_axes([0.13, (legend_inches + 0.55) / height, 0.82, 6.75 / height], projection=local)
    ax.imshow(shown, cmap="gray_r", origin="lower", interpolation="lanczos")
    ax.coords.grid(True, color="#2a78d6", alpha=0.45, linestyle=":", linewidth=0.7)
    ax.coords[0].set_major_formatter("hh:mm:ss")
    ax.coords[1].set_major_formatter("dd:mm")
    ax.coords[0].set_axislabel("Right ascension (ICRS)")
    ax.coords[1].set_axislabel("Declination (ICRS)")
    # North up and east left, the convention of published charts, by reversing the pixel axes where needed.
    flip_x, flip_y = east[0] > 0, north[1] < 0
    left, right = (x1 - x0 - 0.5, -0.5) if flip_x else (-0.5, x1 - x0 - 0.5)
    bottom, top = (y1 - y0 - 0.5, -0.5) if flip_y else (-0.5, y1 - y0 - 0.5)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    radius = max(6.0, 12.0 / scale)
    colours = {"target": "#eb6834", "comparison": "#1f5fbf", "check": "#138a5e"}
    legend = []
    for kind, star in stars:
        x, y = float(star["x"]) - x0, float(star["y"]) - y0
        ra, dec = (float(v) for v in wcs.all_pix2world([[float(star["x"]), float(star["y"])]], 0)[0])
        star["ra"], star["dec"] = ra, dec
        if kind == "target":
            tag = "T"
            ax.add_patch(Circle((x, y), radius * 1.3, fill=False, ec=colours[kind], lw=2.0))
        elif kind == "comparison":
            tag = f"C{sum(1 for k, _ in legend if k == kind) + 1}"
            ax.add_patch(Circle((x, y), radius, fill=False, ec=colours[kind], lw=1.6))
        else:
            tag = f"K{sum(1 for k, _ in legend if k == kind) + 1}"
            ax.add_patch(Rectangle((x - radius, y - radius), 2 * radius, 2 * radius, fill=False, ec=colours[kind],
                                   lw=1.6))
        star["tag"] = tag
        ax.annotate(tag, (x, y), xytext=(radius * 1.4 + 3, radius * 1.4 + 3), textcoords="offset pixels",
                    color=colours[kind], fontsize=11, fontweight="bold")
        legend.append((kind, star))
    # North and east arrows, along the true sky directions at the field centre, in the lower-left corner.
    anchor = np.array([left + 0.15 * (right - left), bottom + 0.12 * (top - bottom)])
    length = 0.08 * min(x1 - x0, y1 - y0)
    for vector, text in ((north, "N"), (east, "E")):
        end = anchor + vector * length
        ax.annotate("", xy=end, xytext=anchor, arrowprops={"arrowstyle": "-|>", "color": "#1d1d1b", "lw": 1.4})
        ax.text(*(anchor + vector * length * 1.3), text, color="#1d1d1b", fontsize=10, fontweight="bold",
                ha="center", va="center")
    width_arcmin, height_arcmin = (x1 - x0) * scale / 60, (y1 - y0) * scale / 60
    figure.text(0.04, 1 - 0.3 / height, f"{name} field · {night} UTC", fontsize=15, fontweight="bold",
                color="#1d1d1b", va="top")
    figure.text(0.04, 1 - 0.62 / height, f"Plate-solved stack (RA/Dec grid from its WCS), north up, east left, "
                f"{width_arcmin:.0f}′ × {height_arcmin:.0f}′, {scale:.2f}″/px", fontsize=10, color="#5f5e5a", va="top")
    lines = []
    for kind, star in legend:
        what = {"target": f"target {name}", "comparison": f"comparison star {star.get('label') or ''}".strip(),
                "check": f"check star {star.get('label') or ''}".strip()}[kind]
        lines.append((colours[kind], f"{star['tag']}  {_sexagesimal(star['ra'], star['dec'])}   {what}"
                      + (f"  ({target_note})" if kind == "target" and target_note else "")))
    for row, (colour, text) in enumerate(lines[:14]):
        figure.text(0.06, (legend_inches - 0.1 - row * 0.24) / height, text, fontsize=9, color=colour,
                    family="monospace", va="top")
    if len(lines) > 14:
        figure.text(0.06, (legend_inches - 0.1 - 14 * 0.24) / height, f"... and {len(lines) - 14} more", fontsize=9,
                    color="#5f5e5a", va="top")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = _save_jpeg(figure, destination, FIELD_CHART_TARGET_BYTES)
    plt.close(figure)
    return {"path": str(destination.resolve()), "bytes": size, "width_arcmin": width_arcmin,
            "height_arcmin": height_arcmin, "comparison_check": flux_check,
            "stars": [{"kind": kind, "tag": star["tag"], "label": star.get("label"), "x": float(star["x"]),
                       "y": float(star["y"]), "ra": star["ra"], "dec": star["dec"]} for kind, star in legend]}


def _copy(source, folder: Path) -> Path:
    destination = folder / Path(source).name
    shutil.copyfile(source, destination)
    return destination


def _light_curve_image(png: Path, destination: Path, budget: int) -> Path:
    """The fit figure as PNG, or as JPEG when the PNG would not fit the AAVSO image budget."""
    png = Path(png)
    if png.stat().st_size <= budget:
        shutil.copyfile(png, destination.with_suffix(".png"))
        return destination.with_suffix(".png")
    from PIL import Image
    image = Image.open(io.BytesIO(png.read_bytes())).convert("RGB")
    out = destination.with_suffix(".jpg")
    for quality in (90, 80, 70, 60):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        if buffer.tell() <= budget or quality == 60:
            out.write_bytes(buffer.getvalue())
            return out


def _file_entry(path: Path, role: str) -> dict:
    return {"role": role, "name": Path(path).name, "path": str(Path(path).resolve()), "bytes": Path(path).stat().st_size}


def _observation_lines(observation: dict) -> tuple[str, str]:
    site = ", ".join(str(observation[k]) for k in ("site_latitude", "site_longitude") if observation.get(k))
    if site and observation.get("site_elevation_m") is not None:
        site += f", {observation['site_elevation_m']} m"
    equipment = "; ".join(f"{label} {observation[key]}" for label, key in (
        ("telescope", "telescope"), ("camera", "instrument"), ("focal length (mm)", "focal_length_mm"),
        ("binning", "binning")) if observation.get(key))
    return site, equipment


def _checklist(submission: dict, problems: list[str]) -> list[str]:
    out = [submission["status_text"] if not problems else
           "NOT READY: fix the problems below before submitting.", ""]
    for title, items, mark in (("Must fix before submitting", problems + submission["blockers"], "  - "),
                               ("Look at before submitting", submission["review"], "  - "),
                               ("Check yourself (cannot be checked from the data)", submission["manual"], "  [ ] ")):
        if items:
            out.append(title + ":")
            out += [mark + item for item in items]
            out.append("")
    return out


def _aavso_package(payload: dict, folder: Path, stars: dict, chart: dict | None, chart_problem: str | None,
                   cmos: bool) -> dict:
    submission = payload["submission"]
    folder.mkdir(parents=True, exist_ok=True)
    problems, files = [], []
    report = _copy(submission["files"]["aavso"], folder)
    files.append(_file_entry(report, "Report form (the light-curve file)"))
    stem = report.name[: -len("_aavso.txt")]
    images = []
    if chart:
        images.append(_file_entry(Path(chart["path"]), "Image: plate-solved field with the target and comparison stars"))
    else:
        problems.append(f"No field image: {chart_problem}. The AAVSO form needs at least one image of the plate-solved "
                        "field showing the target and the comparison stars.")
    used, marked = stars.get("comparisons_used"), len(stars.get("comparisons") or [])
    if chart and not marked:
        problems.append("The comparison stars are not marked on the field image: this run did not save their "
                        "positions. Open the run in the app (its saved selections fill the Comparisons box) or "
                        "enter them there, then generate the package again.")
    elif chart and used and marked != used:
        problems.append(f"The field image marks {marked} comparison stars, but the photometry used {used}: check the "
                        "Comparisons box holds exactly the stars this light curve was measured against.")
    flux_check = (chart or {}).get("comparison_check")
    if marked and flux_check and not flux_check["matches"]:
        problems.append(f"The marked comparison stars are not the ones this light curve was measured against: on the "
                        f"stack they give {flux_check['stack_ratio']:.2f} times the target's flux, but the photometry "
                        f"recorded {flux_check['recorded_ratio']:.2f} times. Fix the Comparisons box (or re-run the "
                        "photometry) and generate the package again.")
    budget = AAVSO_IMAGE_LIMIT_BYTES - sum(item["bytes"] for item in images) - 50_000
    if payload.get("plot") and Path(payload["plot"]).exists() and budget > 100_000:
        figure = _light_curve_image(Path(payload["plot"]), folder / f"{stem}_lightcurve", budget)
        images.append(_file_entry(figure, "Image (optional): the light curve and transit fit"))
    image_bytes = sum(item["bytes"] for item in images)
    if image_bytes >= AAVSO_IMAGE_LIMIT_BYTES or len(images) > AAVSO_IMAGE_LIMIT_FILES:
        problems.append(f"The images total {image_bytes / 1e6:.2f} MB; the AAVSO form takes at most 10 under 2 MB.")
    files += images

    observation = submission.get("observation") or {}
    site, equipment = _observation_lines(observation)
    header = {line.split("=", 1)[0]: line.split("=", 1)[1] for line in report.read_text(encoding="utf-8").splitlines()
              if line.startswith("#") and "=" in line}
    comparison_note = (f"{marked} comparison star{'s' if marked != 1 else ''} marked (positions from "
                       f"{stars['comparison_source']})" if marked else "no comparison stars marked")
    if marked and flux_check:
        comparison_note += (f"; their flux on the stack is {flux_check['stack_ratio']:.3f} times the target's, against "
                            f"{flux_check['recorded_ratio']:.3f} in the photometry ("
                            + ("they are the stars measured" if flux_check["matches"] else "NOT the stars measured")
                            + ")")
    elif marked:
        comparison_note += "; not checked against the photometry's fluxes (photometry.json has none)"
    lines = [f"AAVSO Exoplanet Database submission package - {submission.get('planet')}, {submission.get('night')} UTC "
             f"({header.get('#FILTER', '')})", "", *_checklist(submission, problems),
             "Upload (log in to your AAVSO account first): AAVSO Exoplanet Database, Submit Observation",
             "  Select Site:        your saved observing site" + (f" (the FITS headers give {site})" if site else ""),
             "  Equipment Package:  your saved equipment" + (f" (the FITS headers give {equipment}"
                                                              + (", CMOS sensor" if cmos else "") + ")" if equipment else ""),
             f"  Report form:        {report.name}"]
    lines += [f"  Image(s):           {item['name']} - {item['role'].split(': ', 1)[-1]} ({item['bytes'] / 1e6:.2f} MB)"
              for item in images]
    lines += [f"                      {len(images)} image{'s' if len(images) != 1 else ''}, {image_bytes / 1e6:.2f} MB "
              "of the 2 MB allowed",
              "  GDPR checkbox:      read and tick it yourself.", "",
              f"Field image: {comparison_note}; check stars are the green squares. Compare it with the stars you "
              "selected before uploading.", "",
              "The report's header (check it before uploading):"]
    lines += [f"  {key}={value}" for key, value in header.items()]
    lines += ["", "Nothing has been uploaded; these files are for you to check and submit."]
    readme = folder / "README.txt"
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files.append(_file_entry(readme, "Checklist and form values"))
    return {"database": "aavso", "title": "AAVSO Exoplanet Database", "folder": str(folder.resolve()),
            "files": files, "problems": problems, "image_bytes": image_bytes,
            "status": "not_ready" if problems else submission["status"], "readme": str(readme.resolve())}


def _varastro_package(payload: dict, folder: Path) -> dict:
    submission = payload["submission"]
    folder.mkdir(parents=True, exist_ok=True)
    data = _copy(submission["files"]["varastro"], folder)
    files = [_file_entry(data, "Light-curve file to upload")]
    stem = data.name[: -len("_varastro.txt")]
    if payload.get("plot") and Path(payload["plot"]).exists():
        figure = folder / f"{stem}_lightcurve.png"
        shutil.copyfile(payload["plot"], figure)
        files.append(_file_entry(figure, "Light curve and transit fit, to compare with VarAstro's own fit"))
    readiness = Path(submission["report"]).read_text(encoding="utf-8")
    lines = [f"VarAstro / Exoplanet Transit Database submission package - {submission.get('planet')}, "
             f"{submission.get('night')} UTC", "",
             f"Upload {data.name} at var.astro.cz (log in, Upload observation) with the form values below.", "",
             readiness.rstrip()]
    readme = folder / "README.txt"
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files.append(_file_entry(readme, "Checklist and form values"))
    return {"database": "varastro", "title": "VarAstro / ETD", "folder": str(folder.resolve()), "files": files,
            "problems": [], "status": submission["status"], "readme": str(readme.resolve())}


def write_submission_package(csv_path: Path, output_dir: Path | None = None, *, database="aavso", comparisons=None,
                             cmos: bool = True, **transit_kwargs) -> dict:
    """Fit the transit and write the AAVSO and/or VarAstro package folders; nothing is uploaded."""
    from .transits import write_transit_product

    csv_path = Path(csv_path)
    databases = parse_databases(database)
    comparisons = parse_stars(comparisons)
    payload = write_transit_product(csv_path, output_dir, cmos=cmos, **transit_kwargs)
    submission = payload["submission"]
    if not submission.get("files"):
        raise ValueError("No submission files were written: give the planet name (Look up) and generate again")
    root = Path(payload["json"]).parent / SUBMISSION_DIR
    packages = []
    if "aavso" in databases:
        check_csvs = [check["csv"] for check in payload.get("checks") or [] if check.get("csv")]
        stars = field_stars(csv_path, comparisons=comparisons, check_csvs=check_csvs)
        chart, chart_problem = None, None
        run = run_folder(csv_path)
        if stars["target"] is None:
            chart_problem = "the target's position on the stack is not recorded beside the light curve"
        elif run is None:
            chart_problem = "aligned_stack.fits was not found beside the light curve"
        else:
            finder = _read_json(csv_path.parent / "finder_chart.json")
            gaia = (finder.get("gaia_match") or {}).get("id")
            stem = Path(submission["files"]["aavso"]).name[: -len("_aavso.txt")]
            try:
                chart = write_field_chart(run, root / PACKAGE_DIRS["aavso"] / f"{stem}_field.jpg",
                                          target=dict(stars["target"]), comparisons=[dict(s) for s in stars["comparisons"]],
                                          checks=[dict(s) for s in stars["checks"]], name=submission.get("star") or "target",
                                          night=submission.get("night") or "", target_note=f"Gaia DR3 {gaia}" if gaia else "",
                                          csv_path=csv_path)
            except (ValueError, OSError) as exc:
                chart_problem = str(exc)
        packages.append(_aavso_package(payload, root / PACKAGE_DIRS["aavso"], stars, chart, chart_problem, cmos))
    if "varastro" in databases:
        packages.append(_varastro_package(payload, root / PACKAGE_DIRS["varastro"]))
    return {"fit": payload, "packages": packages, "folder": str(root.resolve())}
