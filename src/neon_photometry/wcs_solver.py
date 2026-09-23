from __future__ import annotations

import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from .fitsio import header_has_wcs


ASTAP_LOCATIONS = [
    Path(r"C:\Program Files\astap\astap.exe"),
    Path(r"C:\Program Files (x86)\astap\astap.exe"),
    Path(r"C:\ASTAP\astap.exe"),
]


def find_plate_solver(preferred: str = "auto") -> tuple[str, str] | None:
    """Return solver kind and executable path for ASTAP or astrometry.net."""
    requested = preferred.strip()
    if requested and requested.lower() not in {"auto", "solve-field", "astap", "astap.exe"}:
        executable = shutil.which(requested)
        if executable:
            kind = "astap" if Path(executable).name.lower() == "astap.exe" else "solve-field"
            return kind, executable
    if requested.lower() in {"auto", "astap", "astap.exe"}:
        executable = shutil.which("astap.exe") or shutil.which("astap")
        if executable:
            return "astap", executable
        for location in ASTAP_LOCATIONS:
            if location.exists():
                return "astap", str(location)
    if requested.lower() in {"auto", "solve-field"}:
        executable = shutil.which("solve-field")
        if executable:
            return "solve-field", executable
        wsl = shutil.which("wsl.exe") or shutil.which("wsl")
        if platform.system() == "Windows" and wsl:
            distro = os.environ.get("NEON_ASTRO_WSL_DISTRO", "Debian")
            completed = subprocess.run(
                [wsl, "-d", distro, "--", "bash", "-lc", "command -v solve-field"],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                return "wsl-solve-field", wsl
    return None


def _merge_wcs_header(original: fits.Header, solved: fits.Header) -> fits.Header:
    header = original.copy()
    header.extend(solved, update=True)
    return header


def _celestial_wcs_header(reference_header: fits.Header) -> fits.Header:
    """Export sky-coordinate cards without time metadata inferred by Astropy."""
    celestial = WCS(reference_header).celestial.to_header(relax=True)
    for key in list(celestial):
        if key.startswith(("DATE", "MJD", "JD", "TIME", "TSTART", "TSTOP", "EXPTIME")):
            del celestial[key]
    return celestial


def propagate_celestial_wcs(
    header: fits.Header,
    reference_header: fits.Header | None,
) -> fits.Header:
    """Copy only celestial WCS cards while preserving frame-specific metadata."""
    propagated = header.copy()
    if reference_header is None or not header_has_wcs(reference_header):
        return propagated
    propagated.extend(_celestial_wcs_header(reference_header), update=True)
    return propagated


def update_fits_celestial_wcs(path: Path, reference_header: fits.Header) -> None:
    """Apply a solved aligned-grid WCS to an existing FITS product in place."""
    celestial = _celestial_wcs_header(reference_header)
    with fits.open(
        path, mode="update", memmap=False, do_not_scale_image_data=True
    ) as hdul:
        for hdu in hdul:
            if int(hdu.header.get("NAXIS", 0)) == 2:
                hdu.header.extend(celestial, update=True)
                hdul.flush()
                return
    raise ValueError(f"No 2D image HDU found in {path}")


def _solve_with_astap(
    path: Path, header: fits.Header, executable: str, log: Callable[[str], None]
) -> fits.Header | None:
    # ASTAP reads RA/DEC, focal length, and pixel size hints from common FITS
    # cards and writes a header-only .wcs file next to the input.
    solved_path = path.with_suffix(".wcs")
    solved_path.unlink(missing_ok=True)
    command = [executable, "-f", str(path), "-r", "50", "-z", "0"]
    log(f"Solving reference WCS with ASTAP: {path.name}")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not solved_path.exists():
        log(f"ASTAP solve failed for {path.name}; continuing with pixel coordinates")
        return None
    with fits.open(solved_path, memmap=False) as hdul:
        return _merge_wcs_header(header, hdul[0].header)


def _solve_with_astrometry_net(
    path: Path,
    header: fits.Header,
    executable: str,
    output_dir: Path,
    log: Callable[[str], None],
) -> fits.Header | None:
    solve_dir = output_dir / "wcs"
    solve_dir.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        str(path),
        "--overwrite",
        "--no-plots",
        "--downsample",
        "4",
        "--guess-scale",
        "--cpulimit",
        "60",
        "--dir",
        str(solve_dir),
    ]
    log(f"Solving reference WCS with astrometry.net: {path.name}")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    solved_path = solve_dir / f"{path.stem}.new"
    if completed.returncode != 0 or not solved_path.exists():
        log(f"astrometry.net solve failed for {path.name}; continuing with pixel coordinates")
        return None
    with fits.open(solved_path, memmap=False) as hdul:
        return _merge_wcs_header(header, hdul[0].header)


def _windows_to_wsl_path(path: Path) -> str:
    resolved = str(path.resolve())
    if platform.system() == "Windows" and len(resolved) >= 3 and resolved[1:3] == ":\\":
        return f"/mnt/{resolved[0].lower()}/{resolved[3:].replace(chr(92), '/')}"
    return resolved


def _scale_hint(header: fits.Header) -> float | None:
    try:
        focal_length = float(header["FOCALLEN"])
        pixel_size = float(header["XPIXSZ"])
        if focal_length > 0 and pixel_size > 0:
            return 206.265 * pixel_size / focal_length
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _solve_with_wsl_astrometry_net(
    path: Path,
    header: fits.Header,
    executable: str,
    output_dir: Path,
    log: Callable[[str], None],
) -> fits.Header | None:
    solve_dir = output_dir / "wcs"
    solve_dir.mkdir(parents=True, exist_ok=True)
    distro = os.environ.get("NEON_ASTRO_WSL_DISTRO", "Debian")
    command = [
        executable,
        "-d",
        distro,
        "--",
        "solve-field",
        _windows_to_wsl_path(path),
        "--overwrite",
        "--no-plots",
        "--downsample",
        "4",
        "--cpulimit",
        "90",
        "--dir",
        _windows_to_wsl_path(solve_dir),
    ]
    scale = _scale_hint(header)
    if scale:
        command.extend(
            [
                "--scale-units",
                "arcsecperpix",
                "--scale-low",
                f"{scale * 0.82:.5f}",
                "--scale-high",
                f"{scale * 1.18:.5f}",
            ]
        )
    if "RA" in header and "DEC" in header:
        command.extend(
            [
                "--ra",
                str(float(header["RA"])),
                "--dec",
                str(float(header["DEC"])),
                "--radius",
                "4",
            ]
        )
    log(f"Solving reference WCS with astrometry.net under WSL/{distro}: {path.name}")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    solved_path = solve_dir / f"{path.stem}.new"
    if completed.returncode != 0 or not solved_path.exists():
        detail = completed.stderr.strip().splitlines()
        message = detail[-1] if detail else "no solved FITS product returned"
        log(f"WSL astrometry.net solve failed: {message}")
        return None
    with fits.open(solved_path, memmap=False) as hdul:
        return _merge_wcs_header(header, hdul[0].header)


def ensure_wcs(
    path: Path,
    header: fits.Header,
    executable: str,
    output_dir: Path,
    log: Callable[[str], None],
) -> fits.Header:
    """Use existing WCS or invoke an auto-detected local plate solver."""
    if header_has_wcs(header):
        log(f"WCS present: {path.name}")
        return header
    solver = find_plate_solver(executable)
    if not solver:
        log("WCS unavailable; install ASTAP on Windows or solve-field under WSL/Linux")
        return header
    kind, solver_path = solver
    if kind == "astap":
        return _solve_with_astap(path, header, solver_path, log) or header
    if kind == "wsl-solve-field":
        return _solve_with_wsl_astrometry_net(path, header, solver_path, output_dir, log) or header
    return _solve_with_astrometry_net(path, header, solver_path, output_dir, log) or header
