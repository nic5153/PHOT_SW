from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any


SCIENCE_PRESETS = {"exoplanet_transit", "variable_star", "dso"}
PHOTOMETRY_PRESETS = {"exoplanet_transit", "variable_star"}
COLOR_PRESETS = {"dso"}
DETREND_METHODS = {"none", "polynomial", "svg"}
DETREND_METHOD_ALIASES = {
    "poly": "polynomial",
    "polynomial_fit": "polynomial",
    "savitzky_golay": "svg",
    "savgol": "svg",
    "sg": "svg",
}
PRESET_ALIASES = {
    "science": "variable_star",
    "photometry": "variable_star",
    "variable": "variable_star",
    "variable_star_photometry": "variable_star",
    "exoplanet": "exoplanet_transit",
    "transit": "exoplanet_transit",
    "imaging": "dso",
    "astrophotography": "dso",
}


def normalize_science_preset(value: object | None) -> str:
    preset = str(value or "variable_star").strip().lower().replace("-", "_").replace(" ", "_")
    preset = PRESET_ALIASES.get(preset, preset)
    if preset not in SCIENCE_PRESETS:
        raise ValueError(f"Unsupported science preset: {value}")
    return preset


def normalize_detrend_method(value: object | None) -> str:
    method = str(value or "polynomial").strip().lower().replace("-", "_").replace(" ", "_")
    method = DETREND_METHOD_ALIASES.get(method, method)
    if method not in DETREND_METHODS:
        raise ValueError(f"Unsupported detrending method: {value}")
    return method


def _optional_float(value: object | None) -> float | None:
    """Blank form fields mean "not configured", not zero."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


@dataclass(frozen=True)
class StarPosition:
    label: str
    x: float
    y: float

    @classmethod
    def from_dict(cls, value: dict[str, Any], default_label: str) -> "StarPosition":
        return cls(
            label=str(value.get("label") or default_label),
            x=float(value["x"]),
            y=float(value["y"]),
        )


@dataclass
class FrameRecord:
    path: str
    frame_type: str
    exposure: float | None = None
    filter_name: str | None = None
    date_obs: str | None = None
    shape: tuple[int, int] | None = None
    has_wcs: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.shape:
            value["shape"] = list(self.shape)
        return value


@dataclass
class CalibrationConfig:
    darks: list[Path]
    flats: list[Path]
    lights: list[Path]
    output_dir: Path
    align_frames: bool = True
    solve_wcs: bool = True
    solve_field_executable: str = "auto"
    workflow_mode: str = "variable_star"
    staging_root: Path | None = None
    archive_dir: Path | None = None
    archive_on_complete: bool = False
    dark_flats: list[Path] = field(default_factory=list)
    verbose: bool = False
    biases: list[Path] = field(default_factory=list)
    # Opt-in corrections for calibration mismatches; defaults keep the strict
    # rejection. None for cosmetic correction means the preset default.
    dark_offset_shift: bool = False
    dark_optimization: bool = False
    dark_scaling: bool = False
    cosmetic_correction: bool | None = None
    # Which filter each flat calibrates, by the filter name it was recorded
    # under: "labelled", or a swap ("swap_rg", "swap_gb", "swap_rb") for flats
    # taken while the filter wheel's slot names were swapped relative to the
    # lights. Optionally only for flats from observing nights in a range
    # (YYYY-MM-DD, inclusive).
    flat_filter_map: str = "labelled"
    flat_map_from: str | None = None
    flat_map_until: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CalibrationConfig":
        config = cls(
            darks=[Path(path) for path in value.get("darks", [])],
            flats=[Path(path) for path in value.get("flats", [])],
            dark_flats=[Path(path) for path in value.get("dark_flats", [])],
            biases=[Path(path) for path in value.get("biases", [])],
            lights=[Path(path) for path in value.get("lights", [])],
            output_dir=Path(value["output_dir"]),
            align_frames=bool(value.get("align_frames", True)),
            solve_wcs=bool(value.get("solve_wcs", True)),
            solve_field_executable=str(value.get("solve_field_executable", "auto")),
            workflow_mode=normalize_science_preset(value.get("workflow_mode", "variable_star")),
            staging_root=Path(value["staging_root"]) if value.get("staging_root") else None,
            archive_dir=Path(value["archive_dir"]) if value.get("archive_dir") else None,
            archive_on_complete=bool(value.get("archive_on_complete", False)),
            verbose=bool(value.get("verbose", False)),
            dark_offset_shift=bool(value.get("dark_offset_shift", False)),
            dark_optimization=bool(value.get("dark_optimization", False)),
            dark_scaling=bool(value.get("dark_scaling", False)),
            cosmetic_correction=(None if value.get("cosmetic_correction") is None
                                 else bool(value.get("cosmetic_correction"))),
            flat_filter_map=str(value.get("flat_filter_map") or "labelled").strip().lower(),
            flat_map_from=observing_night_text(value.get("flat_map_from")),
            flat_map_until=observing_night_text(value.get("flat_map_until")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.lights:
            raise ValueError("At least one light frame is required")
        self.workflow_mode = normalize_science_preset(self.workflow_mode)
        if self.flat_map_from and self.flat_map_until and self.flat_map_from > self.flat_map_until:
            raise ValueError(f"The flat swap's night range is reversed: {self.flat_map_from} is after {self.flat_map_until}.")


def observing_night_text(value: Any) -> str | None:
    """A YYYY-MM-DD observing-night date, or None when blank."""
    text = str(value or "").strip()
    if not text:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"Observing nights are dates like 2026-11-10, not {text!r}.")
    return text


@dataclass
class PipelineConfig:
    darks: list[Path]
    flats: list[Path]
    lights: list[Path]
    output_dir: Path
    target: StarPosition
    targets: list[StarPosition] = field(default_factory=list)
    comparisons: list[StarPosition] = field(default_factory=list)
    aperture_radius: float = 5.0
    annulus_inner: float = 8.0
    annulus_outer: float = 12.0
    align_frames: bool = True
    solve_wcs: bool = True
    solve_field_executable: str = "auto"
    save_intermediates: bool = True
    generate_diagnostics: bool = True
    workflow_mode: str = "variable_star"
    detrend_method: str = "polynomial"
    detrend_polynomial_degree: int = 1
    staging_root: Path | None = None
    archive_dir: Path | None = None
    archive_on_complete: bool = False
    dark_flats: list[Path] = field(default_factory=list)
    verbose: bool = False
    biases: list[Path] = field(default_factory=list)
    # Noise model for CCD-equation flux errors. None falls back to headers
    # (EGAIN/GAIN, RDNOISE/READNOIS) with a logged warning.
    gain: float | None = None  # electrons per ADU
    read_noise: float | None = None  # electrons RMS per pixel
    dark_current: float | None = None  # electrons per pixel per second
    # Raw ADU at which a star aperture is flagged as saturated/nonlinear.
    # None uses the SATURATE header, else DEFAULT_SATURATION_ADU.
    saturation_level: float | None = None
    # Seeing-adaptive apertures: radius = factor x per-frame FWHM, with the
    # annulus scaled by the configured annulus/aperture ratios.
    adaptive_apertures: bool = False
    aperture_fwhm_factor: float = 1.5
    detrend_airmass: bool = False
    # PSF photometry with one shared Moffat shape per frame, fitting each
    # star together with the neighbours found on the reference stack.
    psf_deblend: bool = True

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PipelineConfig":
        targets = [
            StarPosition.from_dict(item, f"TARGET-{index + 1:02d}")
            for index, item in enumerate(value.get("targets", []))
        ]
        if not targets:
            targets = [StarPosition.from_dict(value["target"], "TARGET-01")]
        comparisons = [
            StarPosition.from_dict(item, f"COMP-{index + 1:02d}")
            for index, item in enumerate(value.get("comparisons", []))
        ]
        config = cls(
            darks=[Path(path) for path in value.get("darks", [])],
            flats=[Path(path) for path in value.get("flats", [])],
            dark_flats=[Path(path) for path in value.get("dark_flats", [])],
            biases=[Path(path) for path in value.get("biases", [])],
            lights=[Path(path) for path in value.get("lights", [])],
            output_dir=Path(value["output_dir"]),
            target=targets[0],
            targets=targets,
            comparisons=comparisons,
            aperture_radius=float(value.get("aperture_radius", 5.0)),
            annulus_inner=float(value.get("annulus_inner", 8.0)),
            annulus_outer=float(value.get("annulus_outer", 12.0)),
            align_frames=bool(value.get("align_frames", True)),
            solve_wcs=bool(value.get("solve_wcs", True)),
            solve_field_executable=str(value.get("solve_field_executable", "auto")),
            save_intermediates=bool(value.get("save_intermediates", True)),
            generate_diagnostics=bool(value.get("generate_diagnostics", True)),
            workflow_mode=normalize_science_preset(value.get("workflow_mode", "variable_star")),
            detrend_method=normalize_detrend_method(value.get("detrend_method", "polynomial")),
            detrend_polynomial_degree=int(value.get("detrend_polynomial_degree", 1)),
            staging_root=Path(value["staging_root"]) if value.get("staging_root") else None,
            archive_dir=Path(value["archive_dir"]) if value.get("archive_dir") else None,
            archive_on_complete=bool(value.get("archive_on_complete", False)),
            verbose=bool(value.get("verbose", False)),
            gain=_optional_float(value.get("gain")),
            read_noise=_optional_float(value.get("read_noise")),
            dark_current=_optional_float(value.get("dark_current")),
            saturation_level=_optional_float(value.get("saturation_level")),
            adaptive_apertures=bool(value.get("adaptive_apertures", False)),
            aperture_fwhm_factor=float(value.get("aperture_fwhm_factor") or 1.5),
            detrend_airmass=bool(value.get("detrend_airmass", False)),
            psf_deblend=bool(value.get("psf_deblend", True)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.targets:
            self.targets = [self.target]
        if self.aperture_radius <= 0:
            raise ValueError("Aperture radius must be positive")
        if self.gain is not None and not self.gain > 0:
            raise ValueError("Gain must be a positive number of electrons per ADU")
        if self.read_noise is not None and not self.read_noise >= 0:
            raise ValueError("Read noise must be zero or a positive number of electrons")
        if self.dark_current is not None and not self.dark_current >= 0:
            raise ValueError("Dark current must be zero or positive (electrons per pixel per second)")
        if self.saturation_level is not None and not self.saturation_level > 0:
            raise ValueError("Saturation level must be a positive raw ADU value")
        if not self.aperture_fwhm_factor > 0:
            raise ValueError("Aperture FWHM factor must be positive")
        if self.annulus_inner <= self.aperture_radius:
            raise ValueError("Inner annulus radius must exceed the aperture radius")
        if self.annulus_outer <= self.annulus_inner:
            raise ValueError("Outer annulus radius must exceed the inner annulus radius")
        self.workflow_mode = normalize_science_preset(self.workflow_mode)
        self.detrend_method = normalize_detrend_method(self.detrend_method)
        self.detrend_polynomial_degree = max(0, min(int(self.detrend_polynomial_degree), 5))
        if self.workflow_mode not in PHOTOMETRY_PRESETS:
            raise ValueError(f"{self.workflow_mode} does not support photometry analysis")


@dataclass
class PhotometryMeasurement:
    frame: str
    index: int
    filter_name: str | None
    jd: float | None
    shift_x: float
    shift_y: float
    target_aperture_flux: float
    comparison_aperture_flux: float | None
    relative_aperture_flux: float | None
    target_psf_flux: float
    comparison_psf_flux: float | None
    relative_psf_flux: float | None
    target_fwhm: float
    target_background: float
    detrend_baseline: float | None = None
    relative_aperture_detrended_flux: float | None = None
    relative_psf_detrended_flux: float | None = None
    meridian_flipped: bool = False
    meridian_segment: int = 0
    rotation_deg: float = 0.0
    alignment_score: float | None = None
    alignment_reliable: bool = True
    measurement_pixels: str = "aligned"
    ai_reject_score: float | None = None
    ai_quality_suggestion: str | None = None
    # Barycentric Julian Date (TDB) of the exposure midpoint; ``jd`` stays UTC.
    bjd_tdb: float | None = None
    airmass: float | None = None
    airmass_source: str | None = None
    # 1-sigma CCD-equation uncertainties, in the units of the matching column.
    target_aperture_flux_err: float | None = None
    comparison_aperture_flux_err: float | None = None
    relative_aperture_flux_err: float | None = None
    relative_aperture_detrended_flux_err: float | None = None
    gain_e_per_adu: float | None = None
    # Saturation/nonlinearity guard, judged on raw detector pixels when available.
    target_peak_adu: float | None = None
    target_saturated: bool = False
    saturated_comparisons: str = ""
    comparisons_used: int | None = None
    aperture_radius_px: float | None = None
    annulus_inner_px: float | None = None
    annulus_outer_px: float | None = None
    frame_fwhm: float | None = None
    # PSF photometry details: 1-sigma errors and the method used.
    target_psf_flux_err: float | None = None
    relative_psf_flux_err: float | None = None
    psf_method: str | None = None
    target_neighbours: int | None = None
    # Sky conditions from the comparison ensemble: light lost beyond the
    # clear-sky extinction line, scatter between the comparison stars, and a
    # flag ("clear", "cloud", "patchy cloud", "low altitude").
    transparency_loss_mag: float | None = None
    comparison_dispersion_mag: float | None = None
    sky_flag: str = ""
    # Exposure duration [s]; transit models are averaged over it.
    exposure_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
