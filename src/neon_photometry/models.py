from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SCIENCE_PRESETS = {"exoplanet_transit", "variable_star", "dso"}
PHOTOMETRY_PRESETS = {"exoplanet_transit", "variable_star"}
COLOR_PRESETS = {"dso"}
DETREND_METHODS = {"polynomial", "svg"}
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

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CalibrationConfig":
        config = cls(
            darks=[Path(path) for path in value.get("darks", [])],
            flats=[Path(path) for path in value.get("flats", [])],
            lights=[Path(path) for path in value.get("lights", [])],
            output_dir=Path(value["output_dir"]),
            align_frames=bool(value.get("align_frames", True)),
            solve_wcs=bool(value.get("solve_wcs", True)),
            solve_field_executable=str(value.get("solve_field_executable", "auto")),
            workflow_mode=normalize_science_preset(value.get("workflow_mode", "variable_star")),
            staging_root=Path(value["staging_root"]) if value.get("staging_root") else None,
            archive_dir=Path(value["archive_dir"]) if value.get("archive_dir") else None,
            archive_on_complete=bool(value.get("archive_on_complete", False)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.darks:
            raise ValueError("At least one dark frame is required")
        if not self.flats:
            raise ValueError("At least one flat frame is required")
        if not self.lights:
            raise ValueError("At least one light frame is required")
        self.workflow_mode = normalize_science_preset(self.workflow_mode)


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
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.targets:
            self.targets = [self.target]
        if self.aperture_radius <= 0:
            raise ValueError("Aperture radius must be positive")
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
