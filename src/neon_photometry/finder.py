"""Finder chart: confirm which star is being measured.

Puts the measured position on the reference stack beside the catalogue
truth (Gaia DR3 sources and the VSX position), with north/east from the
WCS, and compares the same field night by night: averaged clear frames
from each observing night and their difference, in which only a star that
changed brightness remains.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from .fitsio import read_fits

NIGHT_FRAMES = 12   # lowest-sky frames averaged per night
ZOOM_ARCSEC = 75.0  # half-width of the close-up panels


def _wcs(header):
    from astropy.wcs import WCS
    wcs = WCS(header).celestial
    return wcs if wcs.has_celestial else None


def _directions(wcs, x, y):
    """Unit pixel vectors pointing north and east at (x, y)."""
    ra, dec = wcs.all_pix2world([[x, y]], 0)[0]
    step = 10.0 / 3600.0
    north = wcs.all_world2pix([[ra, dec + step]], 0)[0] - (x, y)
    east = wcs.all_world2pix([[ra + step / np.cos(np.radians(dec)), dec]], 0)[0] - (x, y)
    return north / np.hypot(*north), east / np.hypot(*east)


def _vizier(source: str, ra: float, dec: float, radius_arcmin: float, columns: str, extra: dict | None = None):
    from astropy.io.votable import parse_single_table
    from .survey_catalogs import ENDPOINTS, _fetch
    params = {"-source": source, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rm": f"{radius_arcmin:.2f}", "-out": columns,
              "-out.max": "5000", **(extra or {})}
    return parse_single_table(io.BytesIO(_fetch(ENDPOINTS["vizier"], params, timeout=60))).to_table()


def _catalogues(ra: float, dec: float, radius_arcmin: float, log) -> tuple[list[dict], list[dict]]:
    """Gaia DR3 (G < 20) and VSX near the target; empty lists when offline (coordinates only are sent)."""
    gaia, vsx = [], []
    try:
        for row in _vizier("I/355/gaiadr3", ra, dec, radius_arcmin, "Source RA_ICRS DE_ICRS Gmag VarFlag",
                           {"Gmag": "<20"}):
            gaia.append({"id": str(row["Source"]), "ra": float(row["RA_ICRS"]), "dec": float(row["DE_ICRS"]),
                         "g": float(row["Gmag"]), "variable": str(row["VarFlag"]) == "VARIABLE"})
    except Exception as exc:  # the chart still shows the data without catalogues
        log(f"Finder chart: Gaia DR3 unavailable ({type(exc).__name__}: {exc})")
    try:
        for row in _vizier("B/vsx/vsx", ra, dec, radius_arcmin, "Name RAJ2000 DEJ2000 Type max min"):
            vsx.append({"name": str(row["Name"]), "ra": float(row["RAJ2000"]), "dec": float(row["DEJ2000"]),
                        "type": str(row["Type"]), "range": f"{row['max']}–{row['min']}"})
    except Exception as exc:
        log(f"Finder chart: VSX unavailable ({type(exc).__name__}: {exc})")
    return gaia, vsx


def _night_means(output_dir: Path, x: float, y: float, half: int, flags: dict[str, str]) -> list[dict]:
    """Average of each night's clearest frames, cut around (x, y) on the aligned (stack) grid."""
    from .epoch_survey import native_path
    manifest = json.loads((output_dir / "calibration_manifest.json").read_text())
    nights: dict[str, list[dict]] = {}
    for frame in manifest.get("frames", []):
        if frame.get("included", True) and frame.get("aligned"):
            nights.setdefault(str(frame.get("observing_night") or "unknown"), []).append(frame)
    means = []
    for night, frames in sorted(nights.items()):
        clear = [f for f in frames if flags.get(Path(f["aligned"]).name, "clear") == "clear"] or frames
        clear.sort(key=lambda f: f.get("sky_level") or np.inf)
        cutouts = []
        for frame in clear[:NIGHT_FRAMES]:
            path = native_path(frame["aligned"])
            if not path.exists():
                continue
            data, _ = read_fits(path)
            ix, iy = int(round(x)), int(round(y))
            box = np.asarray(data[iy - half:iy + half + 1, ix - half:ix + half + 1], dtype=np.float64)
            if box.shape == (2 * half + 1, 2 * half + 1):
                cutouts.append(box - np.nanmedian(box))
        if len(cutouts) >= 3:  # a night of one or two frames is too noisy to compare
            means.append({"night": night, "frames": len(cutouts), "image": np.nanmean(cutouts, axis=0)})
    return means


def _scale_to(reference: np.ndarray, image: np.ndarray, centre: int, exclude: float) -> float:
    """Flux scale matching ``image`` to ``reference`` on bright pixels away from the target."""
    yy, xx = np.indices(reference.shape)
    noise = 1.4826 * np.nanmedian(np.abs(reference - np.nanmedian(reference)))
    use = (np.hypot(xx - centre, yy - centre) > exclude) & (reference > 8 * noise) & (image > 8 * noise)
    if use.sum() < 10:
        return 1.0
    return float(np.median(reference[use] / image[use]))


def write_finder_chart(output_dir: Path, target_x: float, target_y: float, *, label: str = "target",
                       ra: float | None = None, dec: float | None = None, comparisons=(), destination: Path | None = None,
                       photometry_csv: Path | None = None, log=print) -> dict:
    """Write ``finder_chart.png`` and return the identification summary.

    (target_x, target_y) is the measured position on aligned_stack.fits;
    ``ra``/``dec`` are the catalogue coordinates the star should have.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Circle

    output_dir = Path(output_dir)
    stack, header = read_fits(output_dir / "aligned_stack.fits")
    wcs = _wcs(header)
    if wcs is None:
        raise ValueError("The aligned stack has no WCS; plate-solve it to make a finder chart")
    scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0)
    measured_ra, measured_dec = (float(v) for v in wcs.all_pix2world([[target_x, target_y]], 0)[0])
    ra = measured_ra if ra is None else float(ra)
    dec = measured_dec if dec is None else float(dec)
    expected_x, expected_y = (float(v) for v in wcs.all_world2pix([[ra, dec]], 0)[0])
    gaia, vsx = _catalogues(ra, dec, 4.0, log)

    def pixels(rows):
        if not rows:
            return np.zeros((0, 2))
        return wcs.all_world2pix(np.array([[r["ra"], r["dec"]] for r in rows]), 0)

    gaia_xy, vsx_xy = pixels(gaia), pixels(vsx)
    summary = {"label": label, "measured": {"x": target_x, "y": target_y, "ra": measured_ra, "dec": measured_dec},
               "catalogue": {"ra": ra, "dec": dec, "x": expected_x, "y": expected_y},
               "offset_arcsec": float(np.hypot(expected_x - target_x, expected_y - target_y) * scale),
               "pixel_scale_arcsec": scale}
    if gaia:
        distance = np.hypot(gaia_xy[:, 0] - target_x, gaia_xy[:, 1] - target_y)
        nearest = int(np.argmin(distance))
        summary["gaia_match"] = {**gaia[nearest], "offset_arcsec": float(distance[nearest] * scale)}
        summary["gaia_neighbours"] = [{**gaia[i], "separation_arcsec": float(distance[i] * scale)}
                                      for i in np.argsort(distance)[1:8] if distance[i] * scale < 20]
    if vsx:
        distance = np.hypot(vsx_xy[:, 0] - target_x, vsx_xy[:, 1] - target_y)
        nearest = int(np.argmin(distance))
        summary["vsx_match"] = {**vsx[nearest], "offset_arcsec": float(distance[nearest] * scale)}

    flags = {}
    if photometry_csv and Path(photometry_csv).exists():
        import csv
        with Path(photometry_csv).open(newline="", encoding="utf-8") as handle:
            flags = {row["frame"]: row.get("sky_flag") or "clear" for row in csv.DictReader(handle)}
    half = int(np.ceil(ZOOM_ARCSEC / scale))
    nights = _night_means(output_dir, target_x, target_y, half, flags)

    north, east = _directions(wcs, target_x, target_y)
    ink, muted, accent, catalogue_color, vsx_color, comparison_color = (
        "#1d1d1b", "#5f5e5a", "#eb6834", "#2a78d6", "#1baf7a", "#2a78d6")

    def stretch(image, low=1.0, high=99.8, soft=10.0):
        finite = image[np.isfinite(image)]
        lo, hi = np.percentile(finite, [low, high]) if finite.size else (0, 1)
        return np.arcsinh(soft * np.clip((image - lo) / max(hi - lo, 1e-9), 0, 1)) / np.arcsinh(soft)

    def orient(ax, x0, x1, y0, y1):
        """Show the pixels north up and east left (the convention of published charts) by flipping axes."""
        ax.set_xlim((x1, x0) if east[0] > 0 else (x0, x1))
        ax.set_ylim((y0, y1) if north[1] > 0 else (y1, y0))

    def compass(ax, color="white", anchor=(0.12, 0.12), length=0.07):
        """N and E arrows in the axes corner, along the true sky directions."""
        ax.apply_aspect()
        origin = ax.transData.transform((target_x, target_y))
        for vector, text in ((north, "N"), (east, "E")):
            tip = ax.transData.transform((target_x + vector[0] * 10, target_y + vector[1] * 10)) - origin
            direction = tip / np.hypot(*tip)
            end = (anchor[0] + direction[0] * length, anchor[1] + direction[1] * length)
            ax.annotate("", xy=end, xytext=anchor, xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4})
            ax.text(anchor[0] + direction[0] * length * 1.45, anchor[1] + direction[1] * length * 1.45, text,
                    transform=ax.transAxes, color=color, fontsize=9, ha="center", va="center", fontweight="bold")

    def scale_bar(ax, color="white"):
        ax.apply_aspect()
        width = abs(ax.transData.transform((20 / scale, 0))[0] - ax.transData.transform((0, 0))[0])
        fraction = width / ax.bbox.width
        ax.plot([0.94 - fraction, 0.94], [0.07, 0.07], color=color, lw=2, transform=ax.transAxes)
        ax.text(0.94 - fraction / 2, 0.1, "20″", color=color, fontsize=8, ha="center", transform=ax.transAxes)

    def pointer(ax, x, y, gap, length, color):
        """AAVSO-style tick marks pointing at the star from the east and the north."""
        for vector in (north, east):
            ax.plot([x + vector[0] * gap, x + vector[0] * (gap + length)],
                    [y + vector[1] * gap, y + vector[1] * (gap + length)], color=color, lw=2.0)

    columns = max(3, len(nights) + 1 if len(nights) >= 2 else len(nights))
    figure = plt.figure(figsize=(5.2 * columns, 11.4), dpi=110, facecolor="white")
    grid = GridSpec(2, columns, figure=figure, hspace=0.2, wspace=0.12, left=0.04, right=0.985, top=0.88, bottom=0.03)
    figure.text(0.04, 0.96, f"Finder chart · {label}", fontsize=15, fontweight="bold", color=ink)
    verdict = []
    if "vsx_match" in summary:
        match = summary["vsx_match"]
        verdict.append(f"VSX {match['name']} ({match['type']}) is {match['offset_arcsec']:.2f}″ from the measured position")
    if "gaia_match" in summary:
        match = summary["gaia_match"]
        verdict.append(f"Gaia DR3 {match['id']} (G {match['g']:.2f}{', flagged VARIABLE' if match['variable'] else ''}) "
                       f"is {match['offset_arcsec']:.2f}″ away")
    figure.text(0.04, 0.935, ";  ".join(verdict) or "No catalogue available offline", fontsize=10, color=ink)
    figure.text(0.04, 0.913, "North up, east left. Orange ring: the measured position; the night panels show the same "
                "field averaged over each night's clearest frames, and their difference.", fontsize=9, color=muted)

    # Wide field.
    ax = figure.add_subplot(grid[0, 0])
    wide = int(np.ceil(360.0 / scale))
    x0, x1 = max(0, int(target_x) - wide), min(stack.shape[1], int(target_x) + wide)
    y0, y1 = max(0, int(target_y) - wide), min(stack.shape[0], int(target_y) + wide)
    ax.imshow(stretch(stack[y0:y1, x0:x1] - np.nanmedian(stack[y0:y1, x0:x1])), cmap="gray_r",
              extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), interpolation="lanczos")
    orient(ax, x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5)
    pointer(ax, target_x, target_y, 14 / scale * 1.05, 40 / scale, accent)
    for star in comparisons:
        if x0 <= star.x <= x1 and y0 <= star.y <= y1:
            ax.add_patch(Circle((star.x, star.y), 10 / scale, fill=False, ec=comparison_color, lw=1.2))
            ax.annotate(star.label.split("-")[0], (star.x, star.y), xytext=(8, 0), textcoords="offset points",
                        color=comparison_color, fontsize=8, va="center", fontweight="bold")
    ax.set_title(f"Reference stack, {2 * wide * scale / 60:.0f}′ field (target between the tick marks)",
                 loc="left", fontsize=10, color=ink)
    ax.set_xticks([]), ax.set_yticks([])
    compass(ax, color=ink, anchor=(0.88, 0.12))

    # Close-ups.
    def close_up(ax, image, title, with_catalogue):
        x0c, y0c = int(round(target_x)) - half, int(round(target_y)) - half
        extent = (x0c - 0.5, x0c + image.shape[1] - 0.5, y0c + image.shape[0] - 0.5, y0c - 0.5)
        ax.imshow(stretch(image), cmap="gray", extent=extent, interpolation="nearest")
        orient(ax, extent[0], extent[1], extent[3], extent[2])
        ax.add_patch(Circle((target_x, target_y), 4.0, fill=False, ec=accent, lw=1.6))
        if with_catalogue:
            for (gx, gy), row in zip(gaia_xy, gaia):
                if abs(gx - target_x) < half and abs(gy - target_y) < half:
                    radius = max(1.5, 4.5 - 0.25 * (row["g"] - 14))
                    ax.add_patch(Circle((gx, gy), radius, fill=False, ec="#7fc4ff", lw=0.9))
                    # Label only stars near the target or bright enough to orient by.
                    if row["g"] < 17.0 or np.hypot(gx - target_x, gy - target_y) * scale < 25:
                        ax.annotate(f"{row['g']:.1f}", (gx, gy), xytext=(radius * 2 + 2, 2), textcoords="offset points",
                                    color="#bfe1ff", fontsize=7.5)
            for (vx, vy), row in zip(vsx_xy, vsx):
                if abs(vx - target_x) < half and abs(vy - target_y) < half:
                    ax.plot(vx, vy, "+", ms=14, mew=1.4, color="#6ff0c0")
                    if np.hypot(vx - target_x, vy - target_y) * scale < 3:
                        ax.annotate(row["name"], (vx, vy), xytext=(10, -14), textcoords="offset points",
                                    color="#6ff0c0", fontsize=9, fontweight="bold")
        compass(ax)
        scale_bar(ax)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.set_xticks([]), ax.set_yticks([])

    ix, iy = int(round(target_x)), int(round(target_y))
    stack_box = np.asarray(stack[iy - half:iy + half + 1, ix - half:ix + half + 1], dtype=np.float64)
    close_up(figure.add_subplot(grid[0, 1]), stack_box - np.nanmedian(stack_box),
             f"Stack, {2 * ZOOM_ARCSEC / 60:.1f}′ · Gaia DR3 (blue, G) · VSX (green +)", True)

    info = figure.add_subplot(grid[0, 2])
    info.set_axis_off()
    info.set_title("Identification", loc="left", fontsize=10, color=ink)
    rows = [("Measured position", f"{measured_ra:.5f}  {measured_dec:+.5f}")]
    if "vsx_match" in summary:
        rows += [("VSX", f"{summary['vsx_match']['name']} · {summary['vsx_match']['type']}"),
                 ("  offset from measured", f"{summary['vsx_match']['offset_arcsec']:.2f}″")]
    if "gaia_match" in summary:
        rows += [("Gaia DR3 match", summary["gaia_match"]["id"]),
                 ("  G (DR3 mean) / variable flag", f"{summary['gaia_match']['g']:.2f} / "
                                                     f"{'VARIABLE' if summary['gaia_match']['variable'] else '—'}"),
                 ("  offset from measured", f"{summary['gaia_match']['offset_arcsec']:.2f}″")]
        for neighbour in summary.get("gaia_neighbours", [])[:5]:
            rows.append((f"  neighbour G {neighbour['g']:.2f}", f"{neighbour['separation_arcsec']:.1f}″"))
    rows.append(("Pixel scale", f"{scale:.3f}″/px"))
    for position, (name, text) in enumerate(rows):
        y = 0.95 - position * 0.07
        info.text(0.0, y, name, fontsize=9, color=muted, transform=info.transAxes, va="top")
        info.text(1.0, y, text, fontsize=9, color=ink, transform=info.transAxes, va="top", ha="right")

    # Night by night, and what changed.
    if nights:
        for column, night in enumerate(nights[:columns - 1] if len(nights) >= 2 else nights):
            close_up(figure.add_subplot(grid[1, column]), night["image"],
                     f"Night {night['night']} · mean of {night['frames']} clearest frames", False)
        if len(nights) >= 2:
            first, last = nights[0], nights[-1]
            factor = _scale_to(first["image"], last["image"], half, 8.0)
            difference = first["image"] - factor * last["image"]
            ax = figure.add_subplot(grid[1, columns - 1])
            limit = max(float(np.nanpercentile(np.abs(difference), 99.7)), 1e-6)
            x0c, y0c = ix - half, iy - half
            extent = (x0c - 0.5, x0c + difference.shape[1] - 0.5, y0c + difference.shape[0] - 0.5, y0c - 0.5)
            ax.imshow(difference, cmap="RdBu_r", vmin=-limit, vmax=limit, extent=extent, interpolation="nearest")
            orient(ax, extent[0], extent[1], extent[3], extent[2])
            ax.add_patch(Circle((target_x, target_y), 4.0, fill=False, ec=ink, lw=1.2))

            def change(x, y):
                """Magnitude change between the nights in a 4 px aperture (positive: fainter later)."""
                yy, xx = np.indices(difference.shape)
                inside = np.hypot(xx + x0c - x, yy + y0c - y) <= 4.0
                early, late = float(np.sum(first["image"][inside])), float(factor * np.sum(last["image"][inside]))
                if early <= 0:
                    return None
                return float(-2.5 * np.log10(late / early)) if late > 0 else float("inf")

            summary["change_mag"] = change(target_x, target_y)
            # Field stars clear of the target (and of each other) show what "no change" looks like.
            field_changes = []
            for (gx, gy), row in zip(gaia_xy, gaia):
                inside = abs(gx - target_x) < half - 4 and abs(gy - target_y) < half - 4
                clear = np.hypot(gx - target_x, gy - target_y) * scale > 15
                isolated = np.sum(np.hypot(gaia_xy[:, 0] - gx, gaia_xy[:, 1] - gy) * scale < 8) == 1
                if row["g"] < 17.5 and inside and clear and isolated:
                    value = change(gx, gy)
                    if value is not None and np.isfinite(value):
                        field_changes.append(value)
            text = f"Difference {first['night']} − {last['night']} (red: brighter)"
            if summary["change_mag"] is not None:
                faded = summary["change_mag"]
                if len(field_changes) >= 3:
                    # Seeing and transparency differ between nights; the field's own change removes both.
                    middle = float(np.median(field_changes))
                    spread = float(1.4826 * np.median(np.abs(np.array(field_changes) - middle)))
                    summary["field_change_mag"] = {"median": middle, "scatter": spread, "stars": len(field_changes)}
                    relative = faded - middle if np.isfinite(faded) else faded
                    summary["change_vs_field_mag"] = relative
                    text += (f"\nmeasured star {'faded > 3' if not np.isfinite(relative) else f'{relative:+.2f}'} mag "
                             f"vs {len(field_changes)} field stars (±{spread:.2f})")
                else:
                    text += f"\nmeasured star: {'faded > 3' if not np.isfinite(faded) else f'{faded:+.2f}'} mag"
            ax.set_title(text, loc="left", fontsize=10, color=ink)
            ax.set_xticks([]), ax.set_yticks([])
            compass(ax, color=ink)
    destination = Path(destination) if destination else output_dir / "finder_chart.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=110, facecolor="white")
    plt.close(figure)
    summary["png"] = str(destination.resolve())
    summary["nights"] = [{"night": n["night"], "frames": n["frames"]} for n in nights]
    destination.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary
