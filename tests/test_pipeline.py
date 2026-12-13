from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from neon_photometry.demo import create_demo_dataset, create_sample_dataset
from neon_photometry.analysis import write_aas_light_curve_plot, write_periodogram_product
from neon_photometry.archive import sync_tree_to_archive
from neon_photometry.diagnostics import _heatmap
from neon_photometry.fitsio import discover_fits
from neon_photometry.fitsio import frame_sort_key
from neon_photometry.fitsio import header_has_wcs
from neon_photometry.fitsio import infer_frame_type
from neon_photometry.alignment import apply_translation, estimate_translation
from astropy.io import fits
from PIL import Image
from neon_photometry.models import CalibrationConfig, PipelineConfig
from neon_photometry.native import native_core
from neon_photometry.psf import fit_moffat_stamp, moffat_2d
from neon_photometry.pipeline import run_aligned_photometry, run_pipeline
from neon_photometry.preprocessing import (
    _alignment_quality_flags,
    _blockwise_stack_and_rms,
    _default_stack_memory_mb,
    _frame_quality_flags_against_baseline,
    _is_trusted_wcs_candidate,
    _scan_recovery_quality_metrics,
    _update_scout_status,
    _write_scout_status,
    apply_frame_review,
    rebuild_reviewed_calibration_products,
    resume_calibration_products,
    run_calibration_pipeline,
)
from neon_photometry.wcs_solver import (
    propagate_celestial_wcs,
    update_fits_celestial_wcs,
)
from neon_photometry.variability import (
    create_rms_map,
    measure_frame_quality,
    recommend_aperture_settings,
    vet_variable_sources,
    write_rms_preview,
)
import numpy as np
from neon_photometry.batch import prepare_slurm_job


class PipelineTest(unittest.TestCase):
    @staticmethod
    def _add_star(
        image: np.ndarray, x: float, y: float, flux: float, sigma: float
    ) -> None:
        yy, xx = np.indices(image.shape)
        image += flux / (2.0 * np.pi * sigma**2) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2)
        )

    def _write_sample_aligned_series(
        self,
        aligned_dir: Path,
        filters: tuple[str, ...] = ("R", "G", "B"),
        target_fluxes: tuple[float, ...] = (90000.0, 87000.0, 91000.0),
    ) -> list[Path]:
        aligned_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, (filter_name, target_flux) in enumerate(zip(filters, target_fluxes)):
            image = np.full((80, 100), 700.0, dtype=np.float32)
            self._add_star(image, 42.3, 52.7, target_flux, 1.7)
            self._add_star(image, 72.4, 31.6, 82000.0 + index * 500.0, 1.8)
            path = aligned_dir / f"aligned_{index:02d}_{filter_name}.fits"
            fits.PrimaryHDU(image, header=fits.Header({"FILTER": filter_name, "CTYPE1":"RA---TAN", "CTYPE2":"DEC--TAN", "CRPIX1":12., "CRPIX2":10., "CRVAL1":330., "CRVAL2":12., "CDELT1":-.001, "CDELT2":.001})).writeto(path)
            paths.append(path)
        return paths

    def _assert_valid_preview_image(self, path: str | Path) -> None:
        with Image.open(path) as image:
            self.assertGreater(image.size[0], 16)
            self.assertGreater(image.size[1], 16)

    def test_frame_type_uses_parent_directories(self) -> None:
        header = fits.Header()
        self.assertEqual(infer_frame_type(Path("Darks") / "0001.fits", header), "dark")
        self.assertEqual(infer_frame_type(Path("Flats") / "L" / "0002.fits", header), "flat")
        self.assertEqual(infer_frame_type(Path("Lights") / "0003.fits", header), "light")

    def test_frame_type_ignores_calibration_words_inside_unrelated_folder_names(self) -> None:
        light = fits.Header({"IMAGETYP": "Light Frame"})
        self.assertEqual(infer_frame_type(Path("DarkSkySite") / "M31" / "0001.fits", light), "light")
        self.assertEqual(infer_frame_type(Path("Flatiron") / "Lights" / "0002.fits", light), "light")
        # APT writes dark flats as "Flat Frame"; the folder distinguishes them.
        flat = fits.Header({"IMAGETYP": "Flat Frame"})
        self.assertEqual(infer_frame_type(Path("Dark Flats") / "B" / "0.0071s" / "F_B_1.fit", flat), "dark_flat")
        self.assertEqual(infer_frame_type(Path("Flats") / "B" / "0.0071s" / "F_B_1.fit", flat), "flat")
        self.assertEqual(infer_frame_type(Path("Bias_Frames") / "b1.fit", fits.Header()), "bias")

    def test_residual_heatmap_centers_zero_on_neutral_color(self) -> None:
        heatmap = _heatmap(
            np.asarray([[-10.0, 0.0, 10.0]]),
            "coolwarm",
            symmetric_scale=10.0,
        )
        negative, zero, positive = list(heatmap.getdata())
        self.assertLess(negative[0], negative[2])
        self.assertLess(positive[2], positive[0])
        self.assertLess(abs(zero[0] - zero[2]), 40)

    def test_rotated_moffat_psf_fit_recovers_flux_and_fwhm(self) -> None:
        yy, xx = np.indices((19, 19))
        stamp = moffat_2d(
            (xx, yy),
            16000.0,
            9.2,
            8.7,
            4.8,
            3.6,
            0.7,
            710.0,
        )
        fitted = fit_moffat_stamp(stamp, 9.0, 9.0, background_hint=710.0)
        self.assertIsNotNone(fitted)
        assert fitted is not None
        expected_flux = 16000.0 * np.pi * 4.8 * 3.6 / (3.5 - 1.0)
        expected_fwhm = (
            2.0 * np.sqrt(2.0 ** (1.0 / 3.5) - 1.0) * np.sqrt(4.8 * 3.6)
        )
        self.assertAlmostEqual(fitted.flux, expected_flux, delta=expected_flux * 0.01)
        self.assertAlmostEqual(fitted.fwhm, expected_fwhm, delta=0.05)
        self.assertAlmostEqual(fitted.background, 710.0, delta=0.05)

    def test_camera_sequence_numbers_sort_before_random_filename_prefixes(self) -> None:
        paths = [
            Path("1780262347531-z9-L_TARGET_2431_Bin1x1_3s.fit"),
            Path("1780262347531-a1-L_TARGET_2423_Bin1x1_3s.fit"),
            Path("1780262347531-b2-L_TARGET_2424_Bin1x1_3s.fit"),
        ]
        ordered = sorted(paths, key=frame_sort_key)
        self.assertEqual([path.name for path in ordered], [paths[1].name, paths[2].name, paths[0].name])

    def test_alignment_padding_is_nan_and_pointing_jumps_are_flagged(self) -> None:
        image = np.arange(30, dtype=np.float32).reshape(5, 6)
        shifted = apply_translation(image, 2.0, -1.0)
        self.assertTrue(np.all(np.isnan(shifted[:, :2])))
        self.assertTrue(np.all(np.isnan(shifted[-1, :])))
        accepted = [(24.0 + index % 4, 4.0) for index in range(12)]
        self.assertEqual(_alignment_quality_flags(30.0, 7.0, accepted), [])
        self.assertEqual(
            _alignment_quality_flags(140.0, -46.0, accepted),
            ["large_pointing_jump"],
        )

    def test_alignment_estimates_subpixel_translation(self) -> None:
        reference = np.zeros((120, 150), dtype=np.float32)
        self._add_star(reference, 42.3, 52.7, 90000.0, 1.7)
        self._add_star(reference, 83.8, 71.4, 82000.0, 1.8)
        self._add_star(reference, 116.2, 39.5, 76000.0, 1.6)
        moving = apply_translation(reference, -1.35, 0.65)
        shift_x, shift_y = estimate_translation(reference, moving)
        self.assertAlmostEqual(shift_x, 1.35, delta=0.2)
        self.assertAlmostEqual(shift_y, -0.65, delta=0.2)

    def test_native_bridge_aperture_and_fwhm_match_numpy(self) -> None:
        image = np.full((120, 150), 700.0, dtype=np.float32)
        self._add_star(image, 42.3, 52.7, 90000.0, 1.7)
        flux, background = native_core.aperture_photometry(
            image, 42.3, 52.7, 6.0, 9.0, 13.0
        )
        yy, xx = np.indices(image.shape)
        distance_squared = (xx - 42.3) ** 2 + (yy - 52.7) ** 2
        source_mask = distance_squared <= 6.0**2
        sky_mask = (distance_squared >= 9.0**2) & (distance_squared <= 13.0**2)
        expected_background = float(np.median(image[sky_mask]))
        expected_flux = float(
            np.sum(image[source_mask]) - expected_background * np.count_nonzero(source_mask)
        )
        self.assertAlmostEqual(background, expected_background, delta=1e-3)
        self.assertAlmostEqual(flux, expected_flux, delta=0.1)
        self.assertAlmostEqual(
            native_core.source_fwhm(image, 42.3, 52.7),
            2.35482 * 1.7,
            delta=0.25,
        )

    def test_recommended_aperture_settings_follow_selected_source_fwhm(self) -> None:
        image = np.full((120, 150), 700.0, dtype=np.float32)
        self._add_star(image, 42.3, 52.7, 90000.0, 2.0)
        self._add_star(image, 83.3, 72.7, 82000.0, 2.0)
        recommendation = recommend_aperture_settings(
            image,
            [
                {"label": "TARGET-01", "x": 42.3, "y": 52.7},
                {"label": "COMP-01", "x": 83.3, "y": 72.7},
            ],
        )
        self.assertEqual(recommendation["measured_source_count"], 2)
        self.assertAlmostEqual(recommendation["median_fwhm"], 4.71, delta=0.3)
        self.assertGreater(recommendation["annulus_inner"], recommendation["aperture_radius"])
        self.assertGreater(recommendation["annulus_outer"], recommendation["annulus_inner"])

    def test_scout_status_retains_progress_log_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _write_scout_status(root, scout_id="demo", status="running", logs=["started"])
            status = _update_scout_status(
                root,
                "demo",
                progress=0.25,
                log_message="Background RMS scout progress: 25%",
            )
            self.assertEqual(status["progress"], 0.25)
            self.assertEqual(status["logs"][-1], "Background RMS scout progress: 25%")

    def test_rms_preview_keeps_click_mapping_dimensions_with_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "annotated-rms.png"
            rms = np.arange(120 * 150, dtype=np.float32).reshape(120, 150)
            write_rms_preview(
                rms,
                [
                    {
                        "label": "VAR-01",
                        "rank": 1,
                        "status": "likely_variable",
                        "x": 42.3,
                        "y": 52.7,
                    }
                ],
                path,
            )
            with Image.open(path) as image:
                self.assertEqual(image.size, (150, 120))

    def test_frame_quality_flags_cover_focus_background_and_source_loss(self) -> None:
        baseline = [
            {
                "background_std": 3.0 + index * 0.01,
                "background_median": 700.0 + index,
                "detected_sources": 30,
                "median_fwhm": 3.0 + index * 0.01,
            }
            for index in range(12)
        ]
        flags = _frame_quality_flags_against_baseline(
            {
                "background_std": 12.0,
                "background_median": 1200.0,
                "detected_sources": 4,
                "median_fwhm": 7.0,
            },
            baseline,
        )
        self.assertEqual(
            flags,
            [
                "high_background_noise",
                "background_level_outlier",
                "low_source_count",
                "poor_focus",
                "cloud_suspected",
            ],
        )

    def test_frame_quality_background_std_detects_trail_like_contamination(self) -> None:
        rng = np.random.default_rng(8821)
        clean = np.full((120, 150), 700.0) + rng.normal(0.0, 2.0, (120, 150))
        self._add_star(clean, 42.0, 52.0, 90000.0, 1.7)
        self._add_star(clean, 83.0, 71.0, 82000.0, 1.8)
        contaminated = clean.copy()
        contaminated[35:38, 15:135] += 80.0
        clean_metrics = measure_frame_quality(clean)
        contaminated_metrics = measure_frame_quality(contaminated)
        self.assertGreater(
            contaminated_metrics["background_std"],
            clean_metrics["background_std"] * 2.0,
        )

    def test_wcs_reference_requires_clean_quality_metrics(self) -> None:
        clean = {
            "included": True,
            "quality_flags": [],
            "quality_metrics": {
                "background_std": 3.0,
                "background_median": 700.0,
                "detected_sources": 24,
                "median_fwhm": 3.2,
            },
        }
        flagged = {**clean, "quality_flags": ["poor_focus"]}
        sparse = {
            **clean,
            "quality_metrics": {**clean["quality_metrics"], "detected_sources": 4},
        }
        self.assertTrue(_is_trusted_wcs_candidate(clean))
        self.assertFalse(_is_trusted_wcs_candidate(flagged))
        self.assertFalse(_is_trusted_wcs_candidate(sparse))

    def test_wcs_propagation_preserves_frame_metadata(self) -> None:
        reference = fits.Header(
            {
                "CTYPE1": "RA---TAN",
                "CTYPE2": "DEC--TAN",
                "CRPIX1": 75.0,
                "CRPIX2": 60.0,
                "CRVAL1": 121.25,
                "CRVAL2": -14.5,
                "CDELT1": -0.0005,
                "CDELT2": 0.0005,
                "DATE-OBS": "2026-05-01T01:02:03",
            }
        )
        current = fits.Header(
            {
                "DATE-OBS": "2026-05-01T01:02:08",
                "EXPTIME": 3.0,
            }
        )
        propagated = propagate_celestial_wcs(current, reference)
        self.assertTrue(header_has_wcs(propagated))
        self.assertEqual(propagated["DATE-OBS"], current["DATE-OBS"])
        self.assertEqual(propagated["EXPTIME"], current["EXPTIME"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "aligned.fits"
            fits.PrimaryHDU(np.zeros((12, 16), dtype=np.float32), header=current).writeto(path)
            update_fits_celestial_wcs(path, reference)
            updated = fits.getheader(path)
            self.assertTrue(header_has_wcs(updated))
            self.assertEqual(updated["DATE-OBS"], current["DATE-OBS"])

    def test_demo_pipeline_generates_photometry_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "demo"
            demo = create_demo_dataset(root)
            records = discover_fits(root)
            self.assertEqual(len(records), 16)
            self.assertEqual(len([item for item in records if item.frame_type == "dark"]), 5)
            self.assertEqual(len([item for item in records if item.frame_type == "flat"]), 5)
            self.assertEqual(len([item for item in records if item.frame_type == "light"]), 6)

            config = PipelineConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": demo["output_dir"],
                    "target": demo["target"],
                    "comparisons": demo["comparisons"],
                }
            )
            result = run_pipeline(config, log=lambda _: None)
            measurements = result["measurements"]
            self.assertEqual(len(measurements), 6)
            self.assertTrue(all(item["relative_aperture_flux"] for item in measurements))
            self.assertTrue(all(item["relative_psf_flux"] for item in measurements))
            self.assertTrue(Path(result["csv"]).exists())
            # The comparison stars' positions are kept beside the light curve, for submission packages.
            sources = json.loads((Path(result["csv"]).parent / "photometry_sources.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sources["comparisons"]), len(demo["comparisons"]))
            # The pipeline recentres the target on the star, so the saved position is within a pixel of the click.
            self.assertAlmostEqual(sources["target"]["x"], float(demo["target"]["x"]), delta=1.0)
            self.assertTrue(Path(result["summary_plot"]).exists())
            self.assertEqual(len(result["diagnostic_images"]), 6)
            self.assertTrue(all(Path(path).exists() for path in result["diagnostic_images"]))
            self.assertTrue(any(abs(item["shift_x"]) > 0 for item in measurements[1:]))
            batch = prepare_slurm_job(config, {"cpus": 6, "memory": "12G"})
            self.assertTrue(Path(batch["config_path"]).exists())
            self.assertTrue(Path(batch["script_path"]).exists())
            self.assertIn("#SBATCH --cpus-per-task=6", batch["script"])
            self.assertIn("#SBATCH --mem=12G", batch["script"])
            self.assertIn("python -m neon_photometry run", batch["script"])
            # Windows paths are translated for WSL; on Linux they are already POSIX.
            self.assertTrue(batch["linux_script_path"].startswith("/mnt/" if os.name == "nt" else "/"))

    def test_staged_calibration_rms_scout_and_aligned_photometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "staged-demo"
            demo = create_demo_dataset(root)
            records = discover_fits(root)
            calibration = CalibrationConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": demo["output_dir"],
                }
            )
            calibrated = run_calibration_pipeline(calibration, log=lambda _: None)
            self.assertTrue(Path(calibrated["master_dark"]).exists())
            self.assertTrue(Path(calibrated["master_flat"]).exists())
            calibrated = rebuild_reviewed_calibration_products(
                Path(demo["output_dir"]), log=lambda _: None
            )
            self.assertTrue(Path(calibrated["aligned_stack"]).exists())
            self.assertTrue(Path(calibrated["variability_rms"]).exists())
            self.assertTrue(Path(calibrated["aligned_stack_preview"]).exists())
            self.assertTrue(Path(calibrated["variability_rms_preview"]).exists())
            self.assertEqual(len(calibrated["frames"]), 6)
            self.assertGreater(len(calibrated["rms_candidates"]), 0)

            photometry = PipelineConfig.from_dict(
                {
                    "darks": [],
                    "flats": [],
                    "lights": [item["aligned"] for item in calibrated["frames"]],
                    "output_dir": demo["output_dir"],
                    "target": demo["target"],
                    "comparisons": demo["comparisons"],
                }
            )
            result = run_aligned_photometry(photometry, log=lambda _: None)
            self.assertEqual(len(result["measurements"]), 6)
            self.assertTrue(Path(result["csv"]).exists())

    def test_generated_exoplanet_sample_fits_build_rms_confirmation_and_previews(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            sample = create_sample_dataset(
                Path(temporary_directory) / "exoplanet",
                "exoplanet_transit",
            )
            records = discover_fits(Path(sample["root"]))
            self.assertEqual(
                len([item for item in records if item.frame_type == "light"]),
                50,
            )
            calibration = CalibrationConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": sample["output_dir"],
                    "workflow_mode": "exoplanet_transit",
                    "solve_wcs": False,
                }
            )
            calibrated = run_calibration_pipeline(calibration, log=lambda _: None)
            calibrated = rebuild_reviewed_calibration_products(
                Path(sample["output_dir"]),
                log=lambda _: None,
            )
            self._assert_valid_preview_image(calibrated["aligned_stack_preview"])
            self._assert_valid_preview_image(calibrated["variability_rms_preview"])
            photometry = PipelineConfig.from_dict(
                {
                    "lights": [item["aligned"] for item in calibrated["frames"]],
                    "output_dir": sample["output_dir"],
                    "target": sample["target"],
                    "comparisons": sample["comparisons"],
                    "workflow_mode": "exoplanet_transit",
                }
            )
            result = run_aligned_photometry(photometry, log=lambda _: None)
            self.assertEqual(result["workflow_mode"], "exoplanet_transit")
            self.assertTrue(result["detrended"])
            self.assertEqual(result["detrend_method"], "polynomial")
            self.assertIsNotNone(result["detrend_details"])
            self._assert_valid_preview_image(result["summary_plot"])
            self._assert_valid_preview_image(result["diagnostic_images"][0])
            self.assertIsNotNone(result["rms_confirmation"])
            assert result["rms_confirmation"] is not None
            self.assertIn(
                result["rms_confirmation"]["evidence_level"],
                {"diagnostic_only"},
            )
            self.assertIsNotNone(result["rms_confirmation"]["target_rms"])
            self.assertTrue(
                all(
                    item["relative_aperture_detrended_flux"] is not None
                    for item in result["measurements"]
                )
            )

    def test_generated_variable_star_sample_fits_run_pipeline_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            sample = create_sample_dataset(
                Path(temporary_directory) / "variable-star",
                "variable_star",
            )
            records = discover_fits(Path(sample["root"]))
            self.assertEqual(
                len([item for item in records if item.frame_type == "light"]),
                50,
            )
            config = PipelineConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": sample["output_dir"],
                    "target": sample["target"],
                    "comparisons": sample["comparisons"],
                    "workflow_mode": "variable_star",
                }
            )
            result = run_pipeline(config, log=lambda _: None)
            self.assertEqual(result["workflow_mode"], "variable_star")
            self.assertFalse(result["detrended"])
            self.assertEqual(result["filter_names"], ["R", "V"])
            self._assert_valid_preview_image(result["summary_plot"])
            self._assert_valid_preview_image(result["diagnostic_images"][0])
            self.assertTrue(
                all(
                    item["relative_aperture_detrended_flux"] is None
                    for item in result["measurements"]
                )
            )

    def test_generated_dso_sample_fits_build_color_products(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            sample = create_sample_dataset(Path(temporary_directory) / "dso", "dso")
            records = discover_fits(Path(sample["root"]))
            calibration = CalibrationConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": sample["output_dir"],
                    "workflow_mode": "dso",
                    "solve_wcs": False,
                }
            )
            calibrated = run_calibration_pipeline(calibration, log=lambda _: None)
            self.assertEqual(calibrated["workflow_mode"], "dso")
            self.assertEqual(set(calibrated["master_flats"]), {"B", "G", "L", "R", "HA"})
            logs: list[str] = []
            rebuilt = rebuild_reviewed_calibration_products(
                Path(sample["output_dir"]),
                log=logs.append,
            )
            self.assertFalse(rebuilt["photometry_enabled"])
            self._assert_valid_preview_image(rebuilt["aligned_stack_preview"])
            self._assert_valid_preview_image(rebuilt["color_products"]["lrgb_preview"])
            self.assertTrue(Path(rebuilt["color_products"]["lrgb_stack"]).exists())
            color = rebuilt["color_products"]
            self.assertEqual(set(color["channel_stacks"]), {"L", "R", "G", "B", "HA"})
            # The sample's short L frames are HDR-merged with the 45 s ones.
            self.assertEqual([group["exposure"] for group in color["hdr"]["L"]["groups"]], [5.0, 45.0])
            self.assertEqual(set(calibrated["master_darks"]), {"45", "5"})
            self.assertEqual(color["color_mode"], "true")
            self.assertEqual(color["ha_blend"]["continuum"], "R")
            self.assertTrue(Path(color["ha_blend"]["line"]).exists())
            self.assertEqual(fits.getheader(color["lrgb_stack"])["HABLEND"], 1.0)
            self.assertTrue(any("Hα" in line and "added to red, to blue as Hβ" in line and "to luminance" in line
                                for line in logs))

    def test_web_preview_sections_are_wired_for_sample_results(self) -> None:
        root = Path(__file__).resolve().parents[1]
        index = (root / "web" / "index.html").read_text(encoding="utf-8")
        app = (root / "web" / "app.js").read_text(encoding="utf-8")
        for element_id in (
            "stack-preview",
            "rms-preview",
            "imaging-preview",
            "summary-image",
            "diagnostic-image",
            "target-result-select",
            "report-select",
            "csv-link",
            "detrend-method",
            "detrend-degree",
            "photometry-csv-select",
            "periodogram-method",
            "periodogram-button",
            "aas-plot-button",
            "periodogram-image",
            "aas-plot-image",
        ):
            self.assertIn(f'id="{element_id}"', index)
        self.assertIn("function renderTargetResult", app)
        self.assertIn('"target-result-select").addEventListener("change"', app)
        self.assertIn('"report-select").addEventListener("change"', app)
        self.assertIn("detrend_method", app)
        self.assertIn("detrend_polynomial_degree", app)
        self.assertIn("/api/periodogram", app)
        self.assertIn("/api/aas-plot", app)
        self.assertIn('setPreviewImage("summary-image"', app)
        self.assertIn('setPreviewImage("diagnostic-image"', app)

    def test_periodogram_and_aas_products_use_selected_photometry_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            paths = self._write_sample_aligned_series(
                output_dir / "aligned",
                filters=("R", "R", "R", "R", "R", "R", "R", "R"),
                target_fluxes=(
                    90000.0,
                    93000.0,
                    97000.0,
                    92500.0,
                    88000.0,
                    86000.0,
                    89000.0,
                    92000.0,
                ),
            )
            config = PipelineConfig.from_dict(
                {
                    "lights": paths,
                    "output_dir": output_dir,
                    "target": {"label": "TARGET", "x": 42.3, "y": 52.7},
                    "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                    "workflow_mode": "variable_star",
                    "generate_diagnostics": False,
                }
            )
            result = run_aligned_photometry(config, log=lambda _: None)
            periodogram = write_periodogram_product(Path(result["csv"]), "lomb_scargle")
            aas = write_aas_light_curve_plot(Path(result["csv"]))
            self._assert_valid_preview_image(periodogram["plot"])
            self._assert_valid_preview_image(aas["png"])
            self.assertTrue(Path(aas["pdf"]).exists())
            self.assertEqual(periodogram["method"], "lomb_scargle")
            self.assertIn("peak_period", periodogram["periodogram"])

    def test_aligned_photometry_writes_separate_products_for_multiple_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "multi-target-demo"
            demo = create_demo_dataset(root)
            records = discover_fits(root)
            config = PipelineConfig.from_dict(
                {
                    "darks": [],
                    "flats": [],
                    "lights": [
                        item.path for item in records if item.frame_type == "light"
                    ],
                    "output_dir": demo["output_dir"],
                    "targets": [demo["target"], demo["comparisons"][0]],
                    "comparisons": demo["comparisons"][1:],
                    "generate_diagnostics": False,
                }
            )
            result = run_aligned_photometry(config, log=lambda _: None)
            self.assertEqual(len(result["target_results"]), 2)
            self.assertEqual(len(result["targets"]), 2)
            csv_paths = [Path(item["csv"]) for item in result["target_results"]]
            self.assertTrue(all(path.exists() for path in csv_paths))
            self.assertNotEqual(csv_paths[0], csv_paths[1])
            self.assertTrue(all(len(item["measurements"]) == 6 for item in result["target_results"]))

    def test_dso_preset_rejects_photometry_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not support photometry"):
            PipelineConfig.from_dict(
                {
                    "lights": ["light.fits"],
                    "output_dir": "output",
                    "target": {"label": "TARGET", "x": 42.0, "y": 52.0},
                    "workflow_mode": "dso",
                }
            )

    def test_sample_exoplanet_transit_pipeline_detrends_multifilter_photometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            paths = self._write_sample_aligned_series(
                output_dir / "aligned",
                filters=("R", "G", "B", "R", "G", "B"),
                target_fluxes=(90000.0, 89000.0, 88000.0, 85000.0, 87000.0, 86000.0),
            )
            config = PipelineConfig.from_dict(
                {
                    "lights": paths,
                    "output_dir": output_dir,
                    "target": {"label": "TARGET", "x": 42.3, "y": 52.7},
                    "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                    "workflow_mode": "exoplanet_transit",
                    "generate_diagnostics": False,
                }
            )
            result = run_aligned_photometry(config, log=lambda _: None)
            self.assertEqual(result["workflow_mode"], "exoplanet_transit")
            self.assertEqual(result["filter_names"], ["B", "G", "R"])
            self.assertEqual(
                [item["filter_name"] for item in result["measurements"]],
                ["R", "G", "B", "R", "G", "B"],
            )
            self.assertTrue(result["detrended"])
            self.assertTrue(
                all(
                    item["relative_aperture_detrended_flux"] is not None
                    and item["detrend_baseline"] is not None
                    for item in result["measurements"]
                )
            )
            self.assertTrue(Path(result["csv"]).exists())

    def test_sample_exoplanet_transit_pipeline_supports_svg_detrending_logs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            paths = self._write_sample_aligned_series(
                output_dir / "aligned",
                filters=("R", "R", "R", "R", "R", "R", "R"),
                target_fluxes=(
                    90000.0,
                    90500.0,
                    89000.0,
                    86500.0,
                    88800.0,
                    90800.0,
                    91200.0,
                ),
            )
            config = PipelineConfig.from_dict(
                {
                    "lights": paths,
                    "output_dir": output_dir,
                    "target": {"label": "TARGET", "x": 42.3, "y": 52.7},
                    "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                    "workflow_mode": "exoplanet_transit",
                    "detrend_method": "svg",
                    "detrend_polynomial_degree": 2,
                    "generate_diagnostics": False,
                }
            )
            messages: list[str] = []
            result = run_aligned_photometry(config, log=messages.append)
            self.assertEqual(result["detrend_method"], "svg")
            self.assertEqual(result["detrend_polynomial_degree"], 2)
            self.assertEqual(result["detrend_details"]["method"], "svg")
            self.assertTrue(any("Detrending exoplanet target" in message for message in messages))
            self.assertTrue(any("window=" in message for message in messages))
            self.assertTrue(
                all(
                    item["relative_aperture_detrended_flux"] is not None
                    for item in result["measurements"]
                )
            )

    def test_sample_variable_star_pipeline_keeps_raw_multifilter_light_curve(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            paths = self._write_sample_aligned_series(
                output_dir / "aligned",
                filters=("V", "V", "R", "R"),
                target_fluxes=(90000.0, 97000.0, 89000.0, 94000.0),
            )
            config = PipelineConfig.from_dict(
                {
                    "lights": paths,
                    "output_dir": output_dir,
                    "targets": [
                        {"label": "VAR-01", "x": 42.3, "y": 52.7},
                        {"label": "CHECK-01", "x": 72.4, "y": 31.6},
                    ],
                    "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                    "workflow_mode": "variable_star",
                    "generate_diagnostics": False,
                }
            )
            result = run_aligned_photometry(config, log=lambda _: None)
            self.assertEqual(result["workflow_mode"], "variable_star")
            self.assertEqual(result["filter_names"], ["R", "V"])
            self.assertFalse(result["detrended"])
            self.assertEqual(len(result["target_results"]), 2)
            self.assertTrue(
                all(
                    item["relative_aperture_detrended_flux"] is None
                    for target_result in result["target_results"]
                    for item in target_result["measurements"]
                )
            )
            self.assertTrue(all(Path(item["csv"]).exists() for item in result["target_results"]))

    def test_aligned_photometry_uses_stack_to_lock_faint_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            aligned_dir = output_dir / "aligned"
            aligned_dir.mkdir(parents=True)
            rng = np.random.default_rng(817)
            images = []
            paths = []
            for index in range(20):
                image = rng.normal(700.0, 8.0, (80, 100)).astype(np.float32)
                self._add_star(image, 42.3, 52.7, 180.0, 1.6)
                self._add_star(image, 72.4, 31.6, 4000.0, 1.8)
                images.append(image)
                path = aligned_dir / f"aligned_{index:02d}.fits"
                fits.PrimaryHDU(image).writeto(path)
                paths.append(path)
            fits.PrimaryHDU(np.mean(images, axis=0)).writeto(
                output_dir / "aligned_stack.fits"
            )
            config = PipelineConfig.from_dict(
                {
                    "darks": [],
                    "flats": [],
                    "lights": paths,
                    "output_dir": output_dir,
                    "target": {"label": "FAINT", "x": 42.3, "y": 52.7},
                    "comparisons": [{"label": "COMP", "x": 72.4, "y": 31.6}],
                    "generate_diagnostics": False,
                }
            )
            messages = []
            result = run_aligned_photometry(config, log=messages.append)
            self.assertEqual(len(result["measurements"]), len(paths))
            self.assertTrue(
                any("Using aligned stack for source locking" in item for item in messages)
            )

    def test_rms_scout_does_not_promote_focus_correlated_source(self) -> None:
        rng = np.random.default_rng(4471)
        images = []
        focus = np.asarray([1.4, 1.8, 2.2, 2.6, 2.3, 1.9, 1.5, 2.0, 2.5, 1.7])
        for index, sigma in enumerate(focus):
            image = np.full((120, 150), 700.0) + rng.normal(0.0, 2.0, (120, 150))
            self._add_star(image, 42.0, 52.0, 90000.0, sigma)
            self._add_star(image, 83.0, 71.0, 82000.0, sigma)
            variable_flux = 76000.0 * (1.0 + 0.16 * np.sin(index * 0.8))
            self._add_star(image, 116.0, 39.0, variable_flux, sigma)
            images.append(image)
        stack = np.median(np.stack(images), axis=0)
        rms = create_rms_map(images, stack)
        candidates, _ = vet_variable_sources(images, stack, rms)
        variable = min(candidates, key=lambda item: abs(item["x"] - 116.0) + abs(item["y"] - 39.0))
        self.assertEqual(variable["status"], "review")
        self.assertIn("small_comparison_ensemble", variable["flags"])
        focus_sources = [
            item
            for item in candidates
            if abs(item["x"] - 42.0) + abs(item["y"] - 52.0) < 3.0
            or abs(item["x"] - 83.0) + abs(item["y"] - 71.0) < 3.0
        ]
        self.assertTrue(
            all(item["status"] != "likely_variable" for item in focus_sources)
        )

    def test_blockwise_stack_matches_in_memory_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rng = np.random.default_rng(9914)
            images = [rng.normal(index, 2.0, (23, 31)).astype(np.float32) for index in range(7)]
            paths = []
            for index, image in enumerate(images):
                path = root / f"aligned_{index:02d}.fits"
                fits.PrimaryHDU(image).writeto(path)
                paths.append(path)
            stack, rms = _blockwise_stack_and_rms(
                paths, log=lambda _: None, target_memory_mb=1
            )
            expected_stack = np.median(np.stack(images), axis=0)
            expected_rms = np.sqrt(
                np.mean((np.stack(images) - expected_stack) ** 2, axis=0)
            )
            np.testing.assert_allclose(stack, expected_stack, rtol=1e-6)
            np.testing.assert_allclose(rms, expected_rms, rtol=1e-6)

    def test_stack_memory_budget_is_bounded_by_available_ram(self) -> None:
        with patch("neon_photometry.preprocessing._available_memory_mb", return_value=1024):
            self.assertEqual(_default_stack_memory_mb(), 256)
        with patch("neon_photometry.preprocessing._available_memory_mb", return_value=8192):
            self.assertEqual(_default_stack_memory_mb(), 512)
        with patch("neon_photometry.preprocessing._available_memory_mb", return_value=65536):
            self.assertEqual(_default_stack_memory_mb(), 512)

    def test_recovery_quality_scan_reports_progress_and_reuses_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve()   # Windows CI's temp path is an 8.3 short name
            rng = np.random.default_rng(2381)
            paths = []
            for index in range(3):
                image = rng.normal(700.0, 2.0, (40, 50)).astype(np.float32)
                path = root / f"aligned_{index:02d}.fits"
                fits.PrimaryHDU(image).writeto(path)
                paths.append(path)
            existing_metrics = {
                "quality_version": 2,
                "background_median": 700.0,
                "background_std": 2.0,
                "detected_sources": 0,
                "median_fwhm": None,
            }
            existing = {
                str(paths[0].resolve()): {"quality_metrics": existing_metrics}
            }
            logs: list[str] = []
            progress: list[float] = []
            measured = _scan_recovery_quality_metrics(
                paths, existing, logs.append, progress.append
            )
            self.assertNotIn(str(paths[0].resolve()), measured)
            self.assertEqual(set(measured), {str(path.resolve()) for path in paths[1:]})
            self.assertAlmostEqual(progress[-1], 0.08)
            self.assertTrue(any("with 2 worker(s)" in line for line in logs))
            self.assertTrue(any("completed 003/003" in line for line in logs))

    def test_calibration_resume_reuses_completed_aligned_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "resume-demo"
            demo = create_demo_dataset(root)
            records = discover_fits(root)
            calibration = CalibrationConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": demo["output_dir"],
                }
            )
            first = run_calibration_pipeline(calibration, log=lambda _: None)
            aligned_path = Path(first["frames"][0]["aligned"])
            aligned_timestamp = aligned_path.stat().st_mtime_ns
            time.sleep(0.01)
            logs: list[str] = []
            resumed = run_calibration_pipeline(calibration, log=logs.append)
            self.assertEqual(len(resumed["frames"]), 6)
            self.assertEqual(aligned_path.stat().st_mtime_ns, aligned_timestamp)
            self.assertTrue(any("skipping calibration and alignment" in line for line in logs))

            recovered = resume_calibration_products(Path(demo["output_dir"]), log=lambda _: None)
            self.assertEqual(len(recovered["frames"]), 6)
            recovered = rebuild_reviewed_calibration_products(
                Path(demo["output_dir"]), log=lambda _: None
            )
            self.assertTrue(Path(recovered["aligned_stack"]).exists())

    def test_reviewed_frame_rebuild_respects_explicit_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "review-demo"
            demo = create_demo_dataset(root)
            records = discover_fits(root)
            calibration = CalibrationConfig.from_dict(
                {
                    "darks": [item.path for item in records if item.frame_type == "dark"],
                    "flats": [item.path for item in records if item.frame_type == "flat"],
                    "lights": [item.path for item in records if item.frame_type == "light"],
                    "output_dir": demo["output_dir"],
                }
            )
            calibrated = run_calibration_pipeline(calibration, log=lambda _: None)
            rejected = calibrated["frames"][2]["aligned"]
            reviewed = apply_frame_review(Path(demo["output_dir"]), Path(rejected), False)
            self.assertEqual(reviewed["excluded_frame_count"], 1)
            self.assertEqual(reviewed["stacked_frame_count"], 5)
            rebuilt = rebuild_reviewed_calibration_products(
                Path(demo["output_dir"]), log=lambda _: None
            )
            self.assertEqual(rebuilt["stacked_frame_count"], 5)
            rejected_frame = next(
                item for item in rebuilt["frames"] if item["aligned"] == rejected
            )
            self.assertFalse(rejected_frame["included"])
            self.assertEqual(rejected_frame["review_decision"], "exclude")

    def test_imaging_calibration_builds_filter_specific_master_flats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "output"
            dark_path = root / "dark.fits"
            fits.PrimaryHDU(np.full((28, 36), 10.0, dtype=np.float32)).writeto(dark_path)
            flats = []
            lights = []
            yy, xx = np.indices((28, 36))
            scene = 400.0 + 150.0 * np.exp(-((xx - 18.0) ** 2 + (yy - 14.0) ** 2) / 8.0)
            for index, filter_name in enumerate(("L", "R", "G", "B")):
                response = 1.0 + (index + 1) * 0.03 * (xx / xx.max())
                header = fits.Header({"FILTER": filter_name})
                flat_path = root / f"flat_{filter_name}.fits"
                light_path = root / f"light_{filter_name}.fits"
                fits.PrimaryHDU(10.0 + 1000.0 * response, header=header).writeto(flat_path)
                fits.PrimaryHDU(10.0 + scene * response, header=header).writeto(light_path)
                flats.append(flat_path)
                lights.append(light_path)
            config = CalibrationConfig(
                darks=[dark_path],
                flats=flats,
                lights=lights,
                output_dir=output_dir,
                align_frames=False,
                solve_wcs=False,
                workflow_mode="imaging",
            )
            result = run_calibration_pipeline(config, log=lambda _: None)
            self.assertEqual(set(result["master_flats"]), {"L", "R", "G", "B"})
            self.assertEqual(
                {item["filter_name"] for item in result["frames"]},
                {"L", "R", "G", "B"},
            )
            self.assertTrue(all(Path(path).exists() for path in result["master_flats"].values()))

    def test_imaging_rebuild_writes_lrgb_products(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "output"
            aligned_dir = output_dir / "aligned"
            masters_dir = output_dir / "masters"
            aligned_dir.mkdir(parents=True)
            masters_dir.mkdir()
            fits.PrimaryHDU(np.zeros((20, 24), dtype=np.float32)).writeto(masters_dir / "master_dark.fits")
            fits.PrimaryHDU(np.ones((20, 24), dtype=np.float32)).writeto(masters_dir / "master_flat.fits")
            products = []
            yy, xx = np.indices((20, 24))
            for channel_index, filter_name in enumerate(("L", "R", "G", "B")):
                for frame_index in range(2):
                    image = (
                        100.0
                        + channel_index * 20.0
                        + 500.0 * np.exp(-((xx - 12.0) ** 2 + (yy - 10.0) ** 2) / 10.0)
                        + frame_index
                    ).astype(np.float32)
                    path = aligned_dir / f"{filter_name}_{frame_index}.fits"
                    fits.PrimaryHDU(image, header=fits.Header({"FILTER": filter_name, "CTYPE1":"RA---TAN", "CTYPE2":"DEC--TAN", "CRPIX1":12., "CRPIX2":10., "CRVAL1":330., "CRVAL2":12., "CDELT1":-.001, "CDELT2":.001})).writeto(path)
                    products.append(
                        {
                            "aligned": str(path.resolve()),
                            "calibrated": str(path.resolve()),
                            "filter_name": filter_name,
                            "included": True,
                            "quality_flags": [],
                        }
                    )
            (output_dir / "calibration_manifest.json").write_text(
                json.dumps(
                    {
                        "workflow_mode": "imaging",
                        "master_dark": str((masters_dir / "master_dark.fits").resolve()),
                        "master_flat": str((masters_dir / "master_flat.fits").resolve()),
                        "frames": products,
                    }
                ),
                encoding="utf-8",
            )
            result = rebuild_reviewed_calibration_products(
                output_dir,
                log=lambda _: None,
                stack_method="mean",
            )
            imaging = result["imaging_products"]
            self.assertEqual(set(imaging["channel_stacks"]), {"L", "R", "G", "B"})
            self.assertTrue(all(Path(path).exists() for path in imaging["channel_stacks"].values()))
            self.assertTrue(Path(imaging["lrgb_stack"]).exists())
            self.assertTrue(Path(imaging["lrgb_preview"]).exists())

    def test_archive_sync_copies_staging_tree_and_retains_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            staging = root / "C-stage"
            archive = root / "D-archive"
            source = staging / "out" / "aligned_stack.fits"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"stack-data")
            logs: list[str] = []
            result = sync_tree_to_archive(staging, archive, log=logs.append)
            self.assertTrue(source.exists())
            self.assertEqual((archive / "out" / "aligned_stack.fits").read_bytes(), b"stack-data")
            self.assertTrue((archive / ".neon_archive_manifest.json").exists())
            self.assertEqual(result["copied_files"], 1)
            self.assertTrue(result["staging_retained"])
            self.assertTrue(any("checkpoint retained" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
