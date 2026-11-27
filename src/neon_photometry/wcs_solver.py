from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from .fitsio import header_has_wcs


Log = Callable[[str], None]
SOLVER_TIMEOUT_S = 600
ASTAP_LOCATIONS = [
    Path(r"C:\Program Files\astap\astap.exe"),
    Path(r"C:\Program Files (x86)\astap\astap.exe"),
    Path(r"C:\ASTAP\astap.exe"),
]
# The same installs as seen from inside WSL, where the workstation may run.
WSL_ASTAP_LOCATIONS = [
    Path("/mnt/c/Program Files/astap/astap.exe"),
    Path("/mnt/c/Program Files (x86)/astap/astap.exe"),
    Path("/mnt/c/ASTAP/astap.exe"),
]
# The ASTAP .deb installs the program and star databases in /opt/astap; the
# command-line build is astap_cli.
LINUX_ASTAP_HOME = Path("/opt/astap")
LINUX_ASTAP_LOCATIONS = [
    LINUX_ASTAP_HOME / "astap_cli",
    LINUX_ASTAP_HOME / "astap",
    Path("/usr/local/bin/astap_cli"),
    Path("/usr/local/bin/astap"),
]
ASTAP_NAMES = {"astap", "astap.exe", "astap_cli", "astap_cli.exe"}


def _astap_locations() -> list[Path]:
    if running_under_wsl():
        return WSL_ASTAP_LOCATIONS + LINUX_ASTAP_LOCATIONS
    if platform.system() == "Windows":
        return ASTAP_LOCATIONS
    return LINUX_ASTAP_LOCATIONS


def _quiet(_message: str) -> None:
    return None


@lru_cache(maxsize=1)
def running_under_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def _wsl_distro_args() -> list[str]:
    # Use the default WSL distribution unless one is named explicitly.
    distro = os.environ.get("NEON_ASTRO_WSL_DISTRO", "").strip()
    return ["-d", distro] if distro else []


def _tail(text: str, lines: int = 6) -> str:
    kept = [line.strip() for line in (text or "").strip().splitlines() if line.strip()]
    return " | ".join(kept[-lines:]) if kept else "(no output)"


def find_plate_solver(preferred: str = "auto", detail: Log = _quiet) -> tuple[str, str] | None:
    """Return solver kind and executable path for ASTAP or astrometry.net."""
    requested = preferred.strip()
    if requested and requested.lower() not in {"auto", "solve-field"} | ASTAP_NAMES:
        executable = shutil.which(requested)
        if executable:
            kind = "astap" if Path(executable).name.lower() in ASTAP_NAMES else "solve-field"
            detail(f"plate solver: using configured {kind} executable {executable}")
            return kind, executable
        detail(f"plate solver: configured executable {requested!r} was not found; trying auto-detection")
        requested = "auto"
    if requested.lower() in {"auto"} | ASTAP_NAMES:
        executable = next(filter(None, (shutil.which(name) for name in ("astap.exe", "astap_cli", "astap"))), None)
        if executable:
            detail(f"plate solver: found ASTAP on PATH: {executable}")
            return "astap", executable
        locations = _astap_locations()
        for location in locations:
            if location.exists():
                detail(f"plate solver: found ASTAP at {location}")
                return "astap", str(location)
        detail("plate solver: ASTAP not found on PATH or in " + ", ".join(str(item) for item in locations))
    if requested.lower() in {"auto", "solve-field"}:
        executable = shutil.which("solve-field")
        if executable:
            detail(f"plate solver: found astrometry.net solve-field: {executable}")
            return "solve-field", executable
        wsl = shutil.which("wsl.exe") or shutil.which("wsl")
        if platform.system() == "Windows" and wsl:
            completed = subprocess.run(
                [wsl, *_wsl_distro_args(), "--", "bash", "-lc", "command -v solve-field"],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                detail(f"plate solver: found solve-field under WSL: {completed.stdout.strip()}")
                return "wsl-solve-field", wsl
            detail("plate solver: solve-field not found under WSL "
                   f"({'default distribution' if not _wsl_distro_args() else _wsl_distro_args()[1]})")
        else:
            detail("plate solver: solve-field not found on PATH")
    return None


def describe_wcs(header: fits.Header) -> str:
    """Short human-readable summary of a celestial WCS."""
    try:
        celestial = WCS(header).celestial
        width, height = header.get("NAXIS1"), header.get("NAXIS2")
        if width and height:
            ra, dec = celestial.pixel_to_world_values((width - 1) / 2, (height - 1) / 2)
        else:
            ra, dec = celestial.wcs.crval
        scale = float(np.mean(proj_plane_pixel_scales(celestial))) * 3600.0
        return f"centre RA {float(ra):.4f} deg, Dec {float(dec):+.4f} deg, {scale:.3f} arcsec/px"
    except Exception as exc:  # summary only; never block on formatting
        return f"WCS present (summary unavailable: {exc})"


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
    """Apply a solved aligned-grid WCS to an existing FITS product.

    Writes a complete new file beside it and atomically replaces the old one.
    Astropy's in-place update must rewrite the file when the header grows and
    then calls chmod; on a Windows drive mounted in WSL that failed with
    "Operation not permitted" right after ASTAP (a Windows process) had read
    the same file. Brief Windows-side locks are retried.
    """
    path = Path(path)
    celestial = _celestial_wcs_header(reference_header)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.wcs.tmp")
    try:
        with fits.open(path, memmap=False, do_not_scale_image_data=True) as hdul:
            for hdu in hdul:
                if int(hdu.header.get("NAXIS", 0)) == 2:
                    hdu.header.extend(celestial, update=True)
                    break
            else:
                raise ValueError(f"No 2D image HDU found in {path}")
            hdul.writeto(temporary, overwrite=True)
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.25 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _read_astap_wcs_header(path: Path) -> fits.Header:
    """Read ASTAP's line-delimited header or a standard FITS header file."""
    with path.open("rb") as stream:
        prefix = stream.read(2880)
    if not prefix.strip():
        raise ValueError("empty WCS output")
    if b"\n" in prefix or b"\r" in prefix:
        solved = fits.Header.fromtextfile(path)
    else:
        solved = fits.Header.fromfile(path)
    required = ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2")
    if (
        solved.get("PLTSOLVD") is False
        or any(key not in solved for key in required)
        or not (
            ("CDELT1" in solved and "CDELT2" in solved)
            or any(key in solved for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"))
        )
        or not header_has_wcs(solved)
    ):
        raise ValueError("output does not contain a solved celestial WCS")
    # Strip structural/time cards before constructing a two-dimensional WCS.
    celestial_header = _celestial_wcs_header(solved)
    celestial = WCS(celestial_header)
    matrix = celestial.pixel_scale_matrix
    if not np.all(np.isfinite(matrix)) or np.linalg.det(matrix) == 0:
        raise ValueError("invalid WCS pixel scale")
    position = celestial.all_pix2world([celestial.wcs.crpix], 1)
    if not np.all(np.isfinite(position)):
        raise ValueError("invalid WCS sky coordinates")
    return celestial_header


def _windows_path_from_wsl(path: Path) -> str:
    """A Windows program launched from WSL needs a Windows path argument."""
    completed = subprocess.run(["wslpath", "-w", str(path.resolve())], capture_output=True, text=True, check=False)
    if completed.returncode == 0 and completed.stdout.strip():
        return completed.stdout.strip()
    return str(path)


def _run_solver(command: list[str], detail: Log) -> subprocess.CompletedProcess | None:
    detail("plate solver command: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    started = time.monotonic()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=SOLVER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        detail(f"plate solver timed out after {SOLVER_TIMEOUT_S} s")
        return None
    except OSError as exc:
        detail(f"plate solver could not be started: {exc}")
        return None
    detail(f"plate solver exit code {completed.returncode} after {time.monotonic() - started:.1f} s; "
           f"stdout: {_tail(completed.stdout)}; stderr: {_tail(completed.stderr)}")
    return completed


def _astap_report(path: Path) -> str:
    """ASTAP records solve status and any ERROR/WARNING text in a .ini file."""
    report = path.with_suffix(".ini")
    if not report.exists():
        return "no ASTAP report written"
    lines = [line.strip() for line in report.read_text(encoding="utf-8", errors="replace").splitlines()]
    kept = [line for line in lines if line.split("=", 1)[0] in {"PLTSOLVD", "ERROR", "WARNING", "CMDLINE"}]
    return " | ".join(kept) or "empty ASTAP report"


def _solve_with_astap(
    path: Path, header: fits.Header, executable: str, log: Log, detail: Log = _quiet,
) -> fits.Header | None:
    # ASTAP reads RA/DEC, focal length, and pixel size hints from common FITS
    # cards and writes a text .wcs header next to the input.
    solved_path = path.with_suffix(".wcs")
    solved_path.unlink(missing_ok=True)
    target = _windows_path_from_wsl(path) if running_under_wsl() and executable.lower().endswith(".exe") else str(path)
    command = [executable, "-f", target, "-r", "50", "-z", "0"]
    detail(f"ASTAP hints from header: OBJCTRA={header.get('OBJCTRA')} OBJCTDEC={header.get('OBJCTDEC')} "
           f"RA={header.get('RA')} DEC={header.get('DEC')} FOCALLEN={header.get('FOCALLEN')} XPIXSZ={header.get('XPIXSZ')}")
    log(f"Solving reference WCS with ASTAP: {path.name}")
    completed = _run_solver(command, detail)
    if completed is None or completed.returncode != 0 or not solved_path.exists():
        log(f"ASTAP solve failed for {path.name} ({_astap_report(path)}); continuing with pixel coordinates")
        return None
    try:
        solved = _read_astap_wcs_header(solved_path)
    except (OSError, ValueError) as exc:
        log(f"ASTAP WCS output rejected for {path.name}: {exc}; reference remains unsolved")
        return None
    detail(f"ASTAP solution: {describe_wcs(solved)}; {_astap_report(path)}")
    # ASTAP's minimal header can contain NAXIS=0 and copied observation cards.
    # Only the celestial solution belongs in the original image header.
    merged = propagate_celestial_wcs(header, solved)
    merged["PLTSOLVD"] = True
    return merged


def _solve_with_astrometry_net(
    path: Path,
    header: fits.Header,
    executable: str,
    output_dir: Path,
    log: Log,
    detail: Log = _quiet,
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
    completed = _run_solver(command, detail)
    solved_path = solve_dir / f"{path.stem}.new"
    if completed is None or completed.returncode != 0 or not solved_path.exists():
        reason = _tail(completed.stderr or completed.stdout, 1) if completed is not None else "did not run"
        log(f"astrometry.net solve failed for {path.name} ({reason}); continuing with pixel coordinates")
        return None
    with fits.open(solved_path, memmap=False) as hdul:
        merged = _merge_wcs_header(header, hdul[0].header)
    detail(f"astrometry.net solution: {describe_wcs(merged)}")
    return merged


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
    log: Log,
    detail: Log = _quiet,
) -> fits.Header | None:
    solve_dir = output_dir / "wcs"
    solve_dir.mkdir(parents=True, exist_ok=True)
    distro_args = _wsl_distro_args()
    command = [
        executable,
        *distro_args,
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
    distro_label = distro_args[1] if distro_args else "default distribution"
    log(f"Solving reference WCS with astrometry.net under WSL ({distro_label}): {path.name}")
    completed = _run_solver(command, detail)
    solved_path = solve_dir / f"{path.stem}.new"
    if completed is None or completed.returncode != 0 or not solved_path.exists():
        message = _tail(completed.stderr, 1) if completed is not None else "did not run"
        log(f"WSL astrometry.net solve failed: {message}")
        return None
    with fits.open(solved_path, memmap=False) as hdul:
        merged = _merge_wcs_header(header, hdul[0].header)
    detail(f"astrometry.net solution: {describe_wcs(merged)}")
    return merged


def ensure_wcs(
    path: Path,
    header: fits.Header,
    executable: str,
    output_dir: Path,
    log: Log,
    detail: Log = _quiet,
) -> fits.Header:
    """Use existing WCS or invoke an auto-detected local plate solver."""
    if header_has_wcs(header):
        log(f"WCS present: {path.name}")
        return header
    solver = find_plate_solver(executable, detail)
    if not solver:
        hint = ("ASTAP (Windows, also used from WSL) or astrometry.net solve-field"
                if platform.system() == "Windows" or running_under_wsl()
                else "ASTAP (the .deb installs /opt/astap) or astrometry.net (sudo apt install astrometry.net)")
        log(f"WCS unavailable: no plate solver found. Install {hint}, or enter the solver path in the workstation")
        return header
    kind, solver_path = solver
    if kind == "astap":
        return _solve_with_astap(path, header, solver_path, log, detail) or header
    if kind == "wsl-solve-field":
        return _solve_with_wsl_astrometry_net(path, header, solver_path, output_dir, log, detail) or header
    return _solve_with_astrometry_net(path, header, solver_path, output_dir, log, detail) or header
