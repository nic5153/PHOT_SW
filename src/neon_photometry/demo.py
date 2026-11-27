from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


IMAGE_SHAPE = (160, 220)
TARGET = {"label": "TIC-DEMO-01", "x": 108.0, "y": 81.0}
VARIABLE_TARGET = {"label": "VAR-SAMPLE-01", "x": 108.0, "y": 81.0}
DSO_TARGET = {"label": "M-SAMPLE-01", "x": 110.0, "y": 82.0}
COMPARISONS = [
    {"label": "COMP-01", "x": 54.0, "y": 44.0},
    {"label": "COMP-02", "x": 168.0, "y": 62.0},
    {"label": "COMP-03", "x": 145.0, "y": 126.0},
]
SAMPLE_PRESETS = {"exoplanet_transit", "variable_star", "dso"}


def _gaussian_star(
    image: np.ndarray, x: float, y: float, flux: float, sigma: float = 2.0
) -> None:
    yy, xx = np.indices(image.shape)
    image += flux / (2.0 * np.pi * sigma**2) * np.exp(
        -((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2)
    )


def _header(image_type: str, index: int = 0, filter_name: str = "TESS", exposure: float = 45.0) -> fits.Header:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [IMAGE_SHAPE[1] / 2, IMAGE_SHAPE[0] / 2]
    wcs.wcs.cdelt = np.array([-0.00042, 0.00042])
    wcs.wcs.crval = [285.6794, 50.2413]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["IMAGETYP"] = image_type
    header["EXPTIME"] = float(exposure)
    header["FILTER"] = filter_name
    header["DATE-OBS"] = f"2026-05-30T04:{index:02d}:00"
    return header


def _base_fields() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.indices(IMAGE_SHAPE)
    sensor_pattern = 1.0 + 0.10 * (xx / IMAGE_SHAPE[1]) + 0.04 * np.sin(yy / 13.0)
    dark_signal = 118.0 + 0.07 * yy
    return yy, xx, sensor_pattern, dark_signal


def _prepare_root(root: Path, overwrite: bool) -> Path:
    root = root.resolve()
    if overwrite and root.exists():
        shutil.rmtree(root)
    for name in ("darks", "flats", "lights", "output"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _write_darks(root: Path, rng: np.random.Generator, dark_signal: np.ndarray, exposure: float = 45.0,
                 suffix: str = "") -> None:
    for index in range(5):
        dark = dark_signal + rng.normal(0.0, 2.8, IMAGE_SHAPE)
        fits.PrimaryHDU(dark.astype(np.float32), _header("Dark Frame", index, exposure=exposure)).writeto(
            root / "darks" / f"dark{suffix}_{index + 1:02d}.fits"
        )


def _filter_response(sensor_pattern: np.ndarray, filter_name: str) -> np.ndarray:
    offsets = {"L": 0.00, "R": 0.05, "G": -0.02, "B": 0.08, "V": -0.01, "TESS": 0.0, "Ha": 0.03}
    yy, xx = np.indices(IMAGE_SHAPE)
    return sensor_pattern * (1.0 + offsets.get(filter_name, 0.0) + 0.015 * np.sin((xx + yy) / 31.0))


def _write_flats(
    root: Path,
    rng: np.random.Generator,
    dark_signal: np.ndarray,
    sensor_pattern: np.ndarray,
    filters: list[str],
    count: int = 4,
) -> None:
    for filter_name in filters:
        flat_dir = root / "flats" / filter_name if len(filters) > 1 else root / "flats"
        flat_dir.mkdir(parents=True, exist_ok=True)
        response = _filter_response(sensor_pattern, filter_name)
        for index in range(count):
            flat = dark_signal + response * 18000.0 + rng.normal(0.0, 18.0, IMAGE_SHAPE)
            fits.PrimaryHDU(
                flat.astype(np.float32),
                _header("Flat Field", index, filter_name),
            ).writeto(flat_dir / f"flat_{filter_name.lower()}_{index + 1:02d}.fits")


def _star_field(
    target_flux: float,
    shift_x: float,
    shift_y: float,
    filter_name: str,
    sky_level: float = 920.0,
    extra_stars: tuple[tuple[float, float, float], ...] = (),
) -> np.ndarray:
    sky = np.full(IMAGE_SHAPE, sky_level)
    color_scale = {
        "L": 1.00,
        "R": 0.92,
        "G": 1.00,
        "B": 0.78,
        "V": 0.96,
        "TESS": 1.00,
        # Narrowband: a thin slice of the stars' continuum.
        "Ha": 0.12,
    }.get(filter_name, 1.0)
    all_stars = [
        (TARGET["x"], TARGET["y"], target_flux * color_scale),
        (COMPARISONS[0]["x"], COMPARISONS[0]["y"], 94000.0 * color_scale),
        (COMPARISONS[1]["x"], COMPARISONS[1]["y"], 86000.0 * color_scale),
        (COMPARISONS[2]["x"], COMPARISONS[2]["y"], 102000.0 * color_scale),
        (30.0, 131.0, 28000.0 * color_scale),
        (196.0, 112.0, 35000.0 * color_scale),
    ] + [(x, y, flux * color_scale) for x, y, flux in extra_stars]
    for x, y, flux in all_stars:
        _gaussian_star(sky, x - shift_x, y - shift_y, flux)
    return sky


# Fainter field stars, so the DSO sample has stars well below the brightest
# (stack normalization and the Hα continuum ratio use unsaturated stars).
DSO_FIELD_STARS = ((26.0, 90.0, 21000.0), (88.0, 48.0, 33000.0), (110.0, 125.0, 16000.0), (190.0, 28.0, 26000.0),
                   # Very bright: saturates the 45 s broadband frames, not the 5 s ones.
                   (70.0, 128.0, 2500000.0))
SATURATION_ADU = 65535.0
SHORT_EXPOSURE = 5.0


def _dso_field(filter_name: str, shift_x: float, shift_y: float) -> np.ndarray:
    yy, xx = np.indices(IMAGE_SHAPE)
    sky = _star_field(76000.0, shift_x, shift_y, filter_name, 140.0 if filter_name == "Ha" else 920.0,
                      extra_stars=DSO_FIELD_STARS)
    channel_flux = {"L": 620.0, "R": 520.0, "G": 410.0, "B": 650.0, "Ha": 90.0}.get(filter_name, 450.0)
    nebula = channel_flux * np.exp(-(((xx - 112.0 + shift_x) / 38.0) ** 2 + ((yy - 82.0 + shift_y) / 25.0) ** 2))
    knot = channel_flux * 0.42 * np.exp(-(((xx - 83.0 + shift_x) / 16.0) ** 2 + ((yy - 103.0 + shift_y) / 12.0) ** 2))
    # Faint Hα filament: the same line ADU in Hα, R and L (each passes 656 nm),
    # but on a much darker sky in the narrow filter.
    line = {"Ha": 160.0, "R": 160.0, "L": 160.0}.get(filter_name, 0.0)
    filament = line * np.exp(-(((yy - 40.0 + shift_y) - 0.25 * (xx - 150.0 + shift_x)) / 5.0) ** 2
                             - ((xx - 150.0 + shift_x) / 45.0) ** 2)
    return sky + nebula + knot + filament


def create_sample_dataset(
    root: Path,
    preset: str,
    overwrite: bool = True,
) -> dict[str, object]:
    """Create a preset-specific synthetic FITS run for pipeline and plot testing."""
    if preset not in SAMPLE_PRESETS:
        raise ValueError(f"Unsupported sample preset: {preset}")
    root = _prepare_root(root, overwrite)
    rng = np.random.default_rng({"exoplanet_transit": 86101, "variable_star": 86102, "dso": 86103}[preset])
    _, _, sensor_pattern, dark_signal = _base_fields()
    if preset == "dso":
        filters = ["L", "R", "G", "B", "Ha"]
        light_filters = [filter_name for filter_name in filters for _ in range(3)]
        # Short L exposures keep the bright star's core unsaturated (HDR).
        light_filters += ["L"] * 3
    elif preset == "variable_star":
        filters = ["V", "R"]
        light_filters = ["V", "R"] * 25
    else:
        filters = ["R"]
        light_filters = ["R"] * 50
    _write_darks(root, rng, dark_signal)
    if preset == "dso":
        _write_darks(root, rng, dark_signal, SHORT_EXPOSURE, "_short")
    _write_flats(root, rng, dark_signal, sensor_pattern, filters)
    shifts = [(0.0, 0.0), (0.8, -0.6), (-1.2, 0.7), (1.1, 1.2), (-0.7, -1.0), (1.4, 0.6)]
    for index, filter_name in enumerate(light_filters):
        shift_x, shift_y = shifts[index % len(shifts)]
        short = preset == "dso" and index >= 15
        exposure = SHORT_EXPOSURE if short else 45.0
        if preset == "exoplanet_transit":
            center = (len(light_filters) - 1) / 2.0
            normalized_time = (index - center) / center
            trend = 1.0 + 0.018 * normalized_time - 0.010 * normalized_time**2
            transit = 1.0 - 0.036 * np.exp(-0.5 * ((index - center) / 5.2) ** 2)
            sky = _star_field(118000.0 * trend * transit, shift_x, shift_y, filter_name)
        elif preset == "variable_star":
            variable = 1.0 + 0.090 * np.sin(index * 0.38) + 0.022 * np.sin(index * 0.91)
            sky = _star_field(118000.0 * variable, shift_x, shift_y, filter_name)
        else:
            sky = _dso_field(filter_name, shift_x, shift_y) * (exposure / 45.0)
        response = _filter_response(sensor_pattern, filter_name)
        raw = dark_signal + response * sky + rng.normal(0.0, 5.0, IMAGE_SHAPE)
        if preset == "dso":
            raw = np.minimum(raw, SATURATION_ADU)
        light_dir = root / "lights" / filter_name if preset == "dso" else root / "lights"
        light_dir.mkdir(parents=True, exist_ok=True)
        name = f"light_{filter_name.lower()}{'_short' if short else ''}_{index + 1:02d}.fits"
        fits.PrimaryHDU(
            raw.astype(np.float32),
            _header("Light Frame", index, filter_name, exposure),
        ).writeto(light_dir / name)
    return {
        "root": str(root),
        "output_dir": str(root / "output"),
        "workflow_mode": preset,
        "target": DSO_TARGET if preset == "dso" else (VARIABLE_TARGET if preset == "variable_star" else TARGET),
        "comparisons": [] if preset == "dso" else COMPARISONS,
        "description": {
            "exoplanet_transit": "50-frame R-band transit with a shallow dip plus curved baseline trend",
            "variable_star": "50-frame alternating V/R variable-star sequence with sinusoidal target flux",
            "dso": "LRGB + Hα deep-sky color field with filter-specific flats, nebulosity and an Hα filament",
        }[preset],
        "light_count": len(light_filters),
    }


def create_sample_suite(root: Path, overwrite: bool = True) -> dict[str, object]:
    root = root.resolve()
    if overwrite and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    return {
        preset: create_sample_dataset(root / preset, preset, overwrite=False)
        for preset in sorted(SAMPLE_PRESETS)
    }


def create_demo_dataset(root: Path, overwrite: bool = True) -> dict[str, object]:
    root = _prepare_root(root, overwrite)
    rng = np.random.default_rng(220618)
    _, _, sensor_pattern, dark_signal = _base_fields()
    _write_darks(root, rng, dark_signal)
    _write_flats(root, rng, dark_signal, sensor_pattern, ["TESS"], count=5)

    shifts = [(0.0, 0.0), (1.0, -1.0), (-2.0, 1.0), (1.0, 2.0), (-1.0, -2.0), (2.0, 1.0)]
    all_stars = [
        (TARGET["x"], TARGET["y"], 118000.0),
        (COMPARISONS[0]["x"], COMPARISONS[0]["y"], 94000.0),
        (COMPARISONS[1]["x"], COMPARISONS[1]["y"], 86000.0),
        (COMPARISONS[2]["x"], COMPARISONS[2]["y"], 102000.0),
        (30.0, 131.0, 28000.0),
        (196.0, 112.0, 35000.0),
    ]
    for index, (shift_x, shift_y) in enumerate(shifts):
        sky = np.full(IMAGE_SHAPE, 920.0)
        for x, y, flux in all_stars:
            variable_flux = flux
            if x == TARGET["x"] and y == TARGET["y"]:
                variable_flux *= 1.0 + 0.018 * np.sin(index * 0.9)
            _gaussian_star(sky, x - shift_x, y - shift_y, variable_flux)
        raw = dark_signal + sensor_pattern * sky + rng.normal(0.0, 5.0, IMAGE_SHAPE)
        fits.PrimaryHDU(raw.astype(np.float32), _header("Light Frame", index)).writeto(
            root / "lights" / f"light_{index + 1:02d}.fits"
        )

    return {
        "root": str(root),
        "output_dir": str(root / "output"),
        "target": TARGET,
        "comparisons": COMPARISONS,
    }
