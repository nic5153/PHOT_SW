from __future__ import annotations

import importlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.parse import parse_qs

from astropy.io import fits

from . import __version__
from .stretch import preview_payload, registration_crops, render_artistic, zoom_crop
from .watermark import watermark_preview
from .calibration_inspect import load_report as load_calibration_inspection, run_calibration_inspection
from .dso_processing import process_reviewed_image
from .variability_noise import refresh_noise_products
from .quality_ai import train_reviewed_quality
from .catalogs import sky_position, star_position
from .aavso import export_aavso
from .archive import sync_tree_to_archive
from .analysis import write_aas_light_curve_plot, write_periodogram_product
from .periods import period_search_options, write_period_search_product
from .transits import lookup_planet, transit_options, write_transit_product
from .plot_views import render_saved_plot
from .integration import integration_summary
from .survey_watch import SurveyWatcher, watch_config
from .batch import prepare_slurm_job, submit_slurm_job
from .demo import create_demo_dataset, create_sample_dataset
from .fitsio import discover_fits, header_has_wcs_hint, observation_jd
from .models import CalibrationConfig, PipelineConfig, observing_night_text
from .native import native_core
from .wcs_solver import LINUX_ASTAP_HOME, find_plate_solver, running_under_wsl
from .pipeline import run_aligned_photometry, run_pipeline
from .preprocessing import (
    _load_calibration_manifest,
    apply_frame_review,
    apply_frame_reviews,
    path_key,
    rebuild_reviewed_calibration_products,
    resume_calibration_products,
    run_calibration_pipeline,
    start_existing_background_rms_scout,
    _load_scout_status,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PROJECT_ROOT / "web"
# Verbose runs emit several lines per frame; keep enough for the console.
JOB_LOG_LIMIT = 4000
# Distinct "WARNING:" lines kept for the UI banner even after the log is trimmed.
JOB_WARNING_LIMIT = 100
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/stretch.js": ("stretch.js", "text/javascript; charset=utf-8"),
    "/review.js": ("review.js", "text/javascript; charset=utf-8"),
    "/survey.js": ("survey.js", "text/javascript; charset=utf-8"),
    "/epoch_survey.js": ("epoch_survey.js", "text/javascript; charset=utf-8"),
    "/zoom.js": ("zoom.js", "text/javascript; charset=utf-8"),
    "/calib_inspect.js": ("calib_inspect.js", "text/javascript; charset=utf-8"),
}


class PipelineStopped(RuntimeError):
    pass


@dataclass
class JobState:
    label: str = "Idle"
    status: str = "idle"
    progress: float = 0.0
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    # Absolute index of logs[0]; lines trimmed from the front advance it so
    # incremental readers (?since=N) never re-read or skip a line.
    log_base: int = 0
    warnings: list[str] = field(default_factory=list)
    job_id: int = 0

    def append(self, message: str) -> None:
        self.logs.append(message)
        overflow = len(self.logs) - JOB_LOG_LIMIT
        if overflow > 0:
            del self.logs[:overflow]
            self.log_base += overflow
        text = str(message).strip()
        if text.startswith("WARNING:") and text not in self.warnings and len(self.warnings) < JOB_WARNING_LIMIT:
            self.warnings.append(text)


class Application:
    def __init__(self) -> None:
        self.job = JobState()
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self._job_counter = 0

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.job.status,
                "label": self.job.label,
                "progress": self.job.progress,
                "logs": list(self.job.logs),
                "result": self.job.result,
                "error": self.job.error,
                "job_id": self.job.job_id,
                "warnings": list(self.job.warnings),
                "next": self.job.log_base + len(self.job.logs),
            }

    def log_slice(self, since: int, job_id: int | None = None) -> dict[str, Any]:
        """Lines appended since absolute index ``since`` for append-only consoles.

        A different ``job_id`` (a new job started) or an index older than the
        retained window returns every retained line with ``reset`` set.
        """
        with self.lock:
            job = self.job
            end = job.log_base + len(job.logs)
            reset = (job_id is not None and job_id != job.job_id) or since < job.log_base or since > end
            start = job.log_base if reset else since
            payload = {
                "status": job.status,
                "label": job.label,
                "progress": job.progress,
                "error": job.error,
                "job_id": job.job_id,
                "lines": job.logs[start - job.log_base:],
                "start": start,
                "next": end,
                "reset": reset,
                "trimmed": job.log_base,
                "warnings": list(job.warnings),
            }
            # Results can be large (one entry per frame); send them once the job ends.
            if job.status != "running":
                payload["result"] = job.result
            return payload

    def log_text(self) -> tuple[str, str]:
        with self.lock:
            job = self.job
            lines = list(job.logs)
            header = [f"# NEON Astro Console job log: {job.label} ({job.status})"]
            if job.log_base:
                header.append(f"# {job.log_base} earlier line(s) were trimmed from memory; "
                              "verbose calibration runs keep the full log under <output>/logs/.")
            return job.label, "\n".join(header + lines) + "\n"

    def update_live(self, **values: Any) -> None:
        with self.lock:
            if self.job.result is None:
                self.job.result = {}
            self.job.result.update(values)

    def _append_log(self, message: str) -> None:
        with self.lock:
            self.job.append(message)

    def _set_progress(self, value: float) -> None:
        if self.cancel_event.is_set():
            raise PipelineStopped("Stop requested")
        with self.lock:
            self.job.progress = max(0.0, min(1.0, float(value)))

    def start(
        self,
        config: CalibrationConfig | PipelineConfig | Path | dict,
        runner: Any = run_pipeline,
        label: str = "Pipeline",
    ) -> bool:
        with self.lock:
            if self.job.status == "running":
                return False
            self.cancel_event.clear()
            self._job_counter += 1
            self.job = JobState(label=label, status="running", logs=[f"{label} job queued"],
                                job_id=self._job_counter)
            job = self.job

        def job_log(message: str) -> None:
            # Optional scouts may outlive their parent job. Keep those messages
            # in scout_status.json, never in a newer light-curve job's console.
            with self.lock:
                if self.job is job:
                    job.append(message)

        def worker() -> None:
            try:
                result = runner(config, job_log, self._set_progress)
                with self.lock:
                    self.job.status = "complete"
                    self.job.progress = 1.0
                    self.job.result = result
            except PipelineStopped:
                self._append_log("Pipeline stopped at a resumable checkpoint")
                with self.lock:
                    self.job.status = "stopped"
                    self.job.error = None
            except Exception as exc:
                self._append_log(traceback.format_exc())
                with self.lock:
                    self.job.status = "error"
                    self.job.error = str(exc)

        threading.Thread(target=worker, daemon=True).start()
        return True

    def stop(self) -> bool:
        with self.lock:
            if self.job.status != "running":
                return False
            self.cancel_event.set()
            self.job.append("Stop requested; current atomic step will finish before pausing")
            return True


APP = Application()


def _flat_map_options(body: dict[str, Any]) -> dict[str, Any]:
    """The flat filter-label options of a calibration request (see CalibrationConfig)."""
    return {"flat_filter_map": str(body.get("flat_filter_map") or "labelled").strip().lower(),
            "flat_map_from": observing_night_text(body.get("flat_map_from")),
            "flat_map_until": observing_night_text(body.get("flat_map_until"))}


def _run_survey(config, log, progress):
    from .survey import run_survey
    return run_survey(config, log, progress)


SURVEY = SurveyWatcher(lambda config, runner, label: APP.start(config, runner, label), _run_survey)


def _survey_reference(config, log, progress):
    from .survey import build_reference
    config = dict(config)
    reviewed = config.pop('reviewed_paths')
    if config.get('auto_calibration', True):
        frames = discover_fits(Path(config['input_dir']), exclude_roots=[config['output_dir']], exclude_generated=True,
                               include_archives=False)
        for frame_type, key in [('dark', 'darks'), ('flat', 'flats'), ('dark_flat', 'dark_flats')]:
            config[key] = [f.path for f in frames if f.frame_type == frame_type]
    result = build_reference(config, reviewed, log, progress)
    config['reference_paths'] = result['reference_paths']
    SURVEY.configure(config)
    return dict(result, kind='survey_reference')


class EpochSurveyService:
    """The live epoch-survey watcher: one background thread, its own log."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.root: str | None = None
        self.started: float | None = None
        self.lines: list[str] = []

    def log(self, message: str) -> None:
        import time
        with self.lock:
            self.lines.append(f"{time.strftime('%H:%M:%S')} {message}")
            del self.lines[:-600]

    def watching(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, root: str, poll: float, quiet: float) -> None:
        import time
        from .epoch_search import watch_survey
        with self.lock:
            if self.watching():
                raise ValueError(f"Already watching {self.root}; stop it first.")
            self.stop_event, self.root, self.started = threading.Event(), root, time.time()
            stop = self.stop_event

        def run() -> None:
            try:
                watch_survey(Path(root), poll_seconds=poll, quiet_minutes=quiet, stop=stop, log=self.log)
            except Exception as exc:
                self.log(f"Watch stopped by an error: {type(exc).__name__}: {exc}")
            self.log("Watch stopped.")

        self.thread = threading.Thread(target=run, name="neon-epoch-watch", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {"watching": self.watching(), "root": self.root, "started": self.started, "log": self.lines[-250:]}


EPOCH_SURVEY = EpochSurveyService()
EPOCH_SURVEY_SETTINGS = ("name", "objects", "sources", "exclude", "calibration", "frames_per_visit", "visit_gap_minutes",
                         "detection_sigma", "frame_sigma", "min_frames", "photometric_catalog", "catalog_checks",
                         "observer_code", "derived_quantize", "injections_per_visit", "r2", "instrument", "telescope",
                         "alert_webhook")


def _csv_rows(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    import csv
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows if limit is None else rows[-limit:]


def epoch_survey_snapshot(root_text: str) -> dict[str, Any]:
    from .epoch_search import status
    from .epoch_survey import Survey, native_path
    from .survey_archive import load_index
    root = native_path(root_text)
    watch = EPOCH_SURVEY.snapshot()
    if not (root / "survey.json").is_file():
        return {"configured": False, "root": str(root), "watch": watch}
    survey = Survey(root, log=lambda _: None)
    result = status(survey)
    references = {}
    for item in survey.fields["fields"]:
        reference = survey.reference(item["id"])
        if reference is not None:
            meta = reference.meta
            references[item["id"]] = {"id": meta.get("id"), "visits": len(meta.get("visits", [])), "nights": meta.get("nights"),
                                      "fwhm_px": meta.get("fwhm"), "pixel_scale": meta.get("pixel_scale_arcsec"),
                                      "zp": (meta.get("photometry") or {}).get("zp"),
                                      "astrometry_rms": (meta.get("astrometry") or {}).get("rms_arcsec"),
                                      "depth": (meta.get("limiting_mag_5sigma") or {}).get("median"), "created": meta.get("created_utc"),
                                      "preview": str(reference.directory / "ref.fits")}
    candidates = _csv_rows(root / "candidates" / "candidates_all.csv")
    for row in candidates:
        folder = root / "candidates" / row["object"]
        row["stamps"] = str(folder / "stamps.png") if (folder / "stamps.png").is_file() else None
        row["lc_plot"] = str(folder / "lc.png") if (folder / "lc.png").is_file() else None
        row["report_path"] = str(folder / "report.txt") if (folder / "report.txt").is_file() else None
        row["lc_path"] = str(root / row["lc_file"]) if row.get("lc_file") else None
    tables = {name: str(path) for name, path in (
        ("candidates_all.csv", root / "candidates" / "candidates_all.csv"), ("detections.csv", root / "candidates" / "detections.csv"),
        ("alerts.csv", root / "candidates" / "alerts.csv"), ("frames.csv", root / "tables" / "frames.csv"),
        ("visits.csv", root / "tables" / "visits.csv"), ("epochs.csv", root / "tables" / "epochs.csv"),
        ("injections.csv", root / "tables" / "injections.csv"), ("provenance.json", root / "tables" / "provenance.json"),
        ("survey.log", root / "logs" / "survey.log")) if path.is_file()}
    calibration = survey.calibration.manifest
    result.update(configured=True, config=survey.config, references=references, epochs=_csv_rows(root / "tables" / "epochs.csv"),
                  archive=[{k: e.get(k) for k in ("id", "night", "frame_count", "visit_count", "original_bytes", "archive_bytes")}
                           for e in load_index(root).get("epochs", [])],
                  candidates=candidates[:300], alerts=_csv_rows(root / "candidates" / "alerts.csv", 40), tables=tables,
                  calibration={"darks": [{k: d.get(k) for k in ("file", "exposure", "gain", "offset", "count")} for d in calibration.get("darks", [])],
                               "flats": [{k: f.get(k) for k in ("file", "filter", "count", "nights")} for f in calibration.get("flats", [])],
                               "rejected_darks": calibration.get("rejected_darks", []),
                               "bad_pixels": (calibration.get("bad_pixels") or {}).get("count")},
                  watch=watch)
    return result


def _epoch_survey_archive(config, log, progress):
    from .epoch_survey import load_config, native_path
    from .survey_archive import archive_epochs
    settings = load_config(config["root"])
    return dict(archive_epochs([native_path(s) for s in settings["sources"]], native_path(config["root"]), settings["objects"],
                               exclude=settings["exclude"], survey=settings["name"], gap_minutes=settings["visit_gap_minutes"],
                               write=bool(config.get("write")), log=log), kind="epoch_survey_archive")


def _epoch_survey_run(config, log, progress):
    from .epoch_search import run_survey
    return dict(run_survey(Path(config["root"]), epochs=config.get("epochs") or None,
                           rebuild_reference=bool(config.get("rebuild_reference")), reprocess=bool(config.get("reprocess")),
                           pack=bool(config.get("pack")), injections=config.get("inject"), verbose=bool(config.get("verbose")),
                           log=log, progress=progress), kind="epoch_survey")


def _saved_photometry(output_dir: Path) -> dict[str, Any] | None:
    """Reopen local light curves for analysis without rerunning photometry.

    A single-target run writes its light curve at the top of the output folder;
    a run with several targets writes one per target under targets/. A folder
    can hold both, from different runs, so each light curve is labelled with
    its star and run, and the most recent run comes first."""
    runs = []
    for paths in ([output_dir / 'photometry.json'], sorted((output_dir / 'targets').glob('*/photometry.json'))):
        products = []
        for path in paths:
            csv_path = path.with_suffix('.csv')
            if not path.is_file() or not csv_path.is_file():
                continue
            try:
                measurements = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(measurements, list) or not measurements:
                    continue
                filters = sorted({str(row.get('filter_name', '')) for row in measurements})
                noise_path = path.parent / 'noise_diagnostics.json'
                noise = json.loads(noise_path.read_text(encoding='utf-8')) if noise_path.exists() else None
                modified = path.stat().st_mtime
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            summary = path.parent / 'light_curve_summary.png'
            finder_png, finder_json = path.parent / 'finder_chart.png', path.parent / 'finder_chart.json'
            try:
                finder = json.loads(finder_json.read_text(encoding='utf-8')) if finder_json.exists() else None
            except (OSError, ValueError):
                finder = None
            star = (finder or {}).get('label') if isinstance(finder, dict) else None
            products.append(dict(csv=str(csv_path.resolve()), measurements=measurements,
                target={'label': (star or 'Saved light curve') if path.parent == output_dir else path.parent.name},
                filter_names=filters, noise_diagnostics=noise,
                summary_plot=str(summary.resolve()) if summary.exists() else None,
                finder_chart=str(finder_png.resolve()) if finder_png.exists() else None, finder=finder,
                diagnostic_images=[str(p.resolve()) for p in sorted((path.parent/'diagnostics').glob('*.png'))],
                _modified=modified))
        if products:
            runs.append(products)
    runs.sort(key=lambda products: max(p['_modified'] for p in products), reverse=True)
    for products in runs:
        when = datetime.fromtimestamp(max(p.pop('_modified') for p in products)).strftime('%Y-%m-%d %H:%M')
        kind = 'single-target run' if len(products) == 1 and Path(products[0]['csv']).parent.parent.name != 'targets' \
            else f'{len(products)}-target run'
        for product in products:
            product['target']['label'] += f' · {kind}, {when}'
    products = [product for products in runs for product in products]
    return {'target_results': products} if products else None


def _json_safe(value):
    # FITS coverage gaps / rejected PSF fits are represented as NaN internally.
    # JSON has no NaN: browsers need null to retain the rest of the light curve.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


# Folder-name markers of desktop sync clients. Full runs write tens of GB of
# intermediates; syncing them competes for disk and network for hours.
_CLOUD_MARKERS = (
    ("onedrive", "OneDrive"),
    ("dropbox", "Dropbox"),
    ("icloud", "iCloud Drive"),
    ("mobile documents", "iCloud Drive"),
    ("google drive", "Google Drive"),
    ("googledrive", "Google Drive"),
    ("my drive", "Google Drive"),
)


def cloud_sync_provider(path: str | Path) -> str | None:
    """Name of the sync client whose folder contains ``path``, if any."""
    text = str(path or "").strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    # Only resolve native absolute paths: resolving "C:\..." under Linux (or
    # "/Users/..." under Windows) would prepend the working directory.
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve()
        except OSError:
            pass
        text = str(candidate)
        for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            root = os.environ.get(variable)
            if root:
                try:
                    if candidate.is_relative_to(Path(root).expanduser().resolve()):
                        return "OneDrive"
                except (OSError, ValueError):
                    continue
    # Split on both separators so C:\Users\x\OneDrive\... and
    # /mnt/c/Users/x/OneDrive/... are recognized on every platform.
    for part in (item.casefold() for item in re.split(r"[\\/]+", text) if item):
        for marker, provider in _CLOUD_MARKERS:
            if part.startswith(marker):
                return provider
    return None


def path_report(path: str) -> dict[str, Any]:
    """Cloud-sync and free-space facts about an output folder."""
    text = str(path or "").strip()
    report: dict[str, Any] = {"path": text, "cloud_provider": cloud_sync_provider(text), "free_gb": None}
    if text:
        probe = Path(text).expanduser()
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            report["free_gb"] = round(shutil.disk_usage(probe).free / 1e9, 1)
        except OSError:
            pass
    return report


_DIAGNOSTIC_CACHE: dict[str, Any] = {}


def _astap_database(executable: str) -> dict[str, Any]:
    # On Linux /usr/bin/astap links to /opt/astap, where the .deb star databases install.
    folders = [Path(executable).resolve().parent]
    if platform.system() == "Linux" and LINUX_ASTAP_HOME not in folders:
        folders.append(LINUX_ASTAP_HOME)
    folder, files = folders[0], []
    for candidate in folders:
        try:
            found = [item.name for pattern in ("*.1476", "*.290") for item in candidate.glob(pattern)]
        except OSError:
            found = []
        if found:
            folder, files = candidate, found
            break
    families = sorted({name.split("_")[0].lower() for name in files})
    return {"folder": str(folder), "files": len(files), "families": families, "found": bool(files)}


def runtime_diagnostics(refresh: bool = False) -> dict[str, Any]:
    """Interpreter, dependency, accelerator and plate-solver facts for the UI."""
    if _DIAGNOSTIC_CACHE and not refresh:
        return dict(_DIAGNOSTIC_CACHE)
    packages: dict[str, str | None] = {}
    for module_name, label in (("numpy", "numpy"), ("scipy", "scipy"), ("astropy", "astropy"),
                               ("matplotlib", "matplotlib"), ("PIL", "Pillow")):
        try:
            module = importlib.import_module(module_name)
            packages[label] = str(getattr(module, "__version__", "installed"))
        except Exception:
            packages[label] = None
    solver_notes: list[str] = []
    try:
        found = find_plate_solver("auto", detail=solver_notes.append)
    except Exception as exc:  # A broken WSL install must not hide the rest.
        found = None
        solver_notes.append(f"plate solver detection failed: {exc}")
    solver: dict[str, Any] = {"found": bool(found), "kind": found[0] if found else None,
                              "executable": found[1] if found else None, "notes": solver_notes}
    if found and found[0] == "astap":
        solver["astap_database"] = _astap_database(found[1])
    _DIAGNOSTIC_CACHE.clear()
    _DIAGNOSTIC_CACHE.update(
        version=__version__,
        python={"executable": sys.executable, "version": platform.python_version(),
                "implementation": platform.python_implementation()},
        platform={"system": platform.system(), "release": platform.release(), "wsl": running_under_wsl()},
        packages=packages,
        native={"accelerated": bool(native_core.accelerated)},
        plate_solver=solver,
    )
    return dict(_DIAGNOSTIC_CACHE)


# (path, mtime_ns, size) -> header facts; aligned FITS are rewritten on recalibration.
_HEADER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _header_number(header: fits.Header, key: str) -> float | None:
    try:
        value = float(header[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def aligned_header_facts(path: str | Path) -> dict[str, Any]:
    """Registration quality and timing recorded in one aligned FITS header."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return {"missing": True}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _HEADER_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        header = fits.getheader(path)
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    matches = _header_number(header, "ALNNMAT")
    facts = {
        "matches": int(matches) if matches is not None else None,
        "residual_px": _header_number(header, "ALNRESID"),
        "score": _header_number(header, "ALNSCORE"),
        "reliable": bool(header.get("ALNOK", True)),
        "rotation_deg": _header_number(header, "ALNROT"),
        "meridian_flipped": bool(header.get("MERFLIP", False)),
        "alignment_version": header.get("ALNVER"),
        "jd": observation_jd(header),
        "date_obs": str(header.get("DATE-OBS", "")) or None,
        "flat_night": str(header.get("FLATNITE", "")) or None,
    }
    if len(_HEADER_CACHE) > 20000:
        _HEADER_CACHE.clear()
    _HEADER_CACHE[key] = facts
    return facts


def reference_aligned_path(manifest: dict[str, Any]) -> str | None:
    """Aligned FITS of the alignment reference light (the registration target)."""
    reference = str(manifest.get("alignment_reference") or "")
    frames = manifest.get("frames", []) or []
    if reference:
        for frame in frames:
            if frame.get("source") and Path(frame["source"]) == Path(reference):
                return frame.get("aligned")
        name = Path(reference).name
        for frame in frames:
            if frame.get("aligned") and Path(frame["aligned"]).name == name:
                return frame.get("aligned")
    return frames[0].get("aligned") if frames else None


def frame_header_report(output_dir: Path) -> dict[str, Any]:
    manifest = _load_calibration_manifest(output_dir)
    if manifest is None:
        raise ValueError(f"No calibration manifest found under {output_dir}")
    frames = {
        frame["aligned"]: aligned_header_facts(frame["aligned"])
        for frame in manifest.get("frames", []) if frame.get("aligned")
    }
    return {"frames": frames, "reference": reference_aligned_path(manifest)}


def apply_frame_review_batch(output_dir: Path, decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply many keep/exclude decisions in one manifest update; refusals are reported, not fatal."""
    pairs = [(str(decision.get("aligned", "")), bool(decision.get("included"))) for decision in decisions]
    manifest, skipped = apply_frame_reviews(output_dir, pairs)
    return dict(manifest, batch={"applied": len(pairs) - len(skipped), "skipped": skipped})


def recent_log_files(output_dir: Path, limit: int = 5) -> list[str]:
    folder = output_dir / "logs"
    try:
        files = sorted(folder.glob("*.log"), key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return []
    return [str(item.resolve()) for item in files[:limit]]


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "NeonAstroConsole"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _job_response(self, accepted: bool) -> None:
        if accepted:
            self._send_json({"accepted": True}, HTTPStatus.ACCEPTED)
        else:
            job = APP.snapshot()
            self._send_json({"accepted": False, "code": "job_busy", "job_label": job['label'],
                             "error": f"{job['label']} is still running. Your star selections are retained; wait for it to finish before starting another operation."},
                            HTTPStatus.CONFLICT)

    def _send_json(self, value: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(_json_safe(value), allow_nan=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

    def _serve_static(self, filename: str, content_type: str) -> None:
        path = WEB_ROOT / filename
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND.value)
            return
        payload = path.read_bytes()
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_artifact(self) -> None:
        query = parse_qs(urlparse(self.path).query)
        path = Path(query.get("path", [""])[0])
        if not path.exists() or path.suffix.lower() not in {".png", ".jpg", ".csv", ".json", ".fits", ".txt", ".md", ".zip",
                                                            ".log"}:
            self.send_error(HTTPStatus.NOT_FOUND.value)
            return
        content_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".csv": "text/csv; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".fits": "application/fits",
            ".txt": "text/plain; charset=utf-8",
            ".md": "text/plain; charset=utf-8",
            ".zip": "application/zip",
            ".log": "text/plain; charset=utf-8",
        }[path.suffix.lower()]
        payload = path.read_bytes()
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if query.get("download", ["0"])[0] == "1":
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        self.wfile.write(payload)

    def _send_text_download(self, text: str, filename: str) -> None:
        payload = text.encode("utf-8")
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        query = parse_qs(urlparse(self.path).query)
        if route in STATIC_FILES:
            self._serve_static(*STATIC_FILES[route])
        elif route == "/api/diagnostics":
            report = runtime_diagnostics(refresh=query.get("refresh", ["0"])[0] == "1")
            report["output"] = path_report(query.get("output_dir", [""])[0])
            self._send_json(report)
        elif route == "/api/path-check":
            self._send_json(path_report(query.get("path", [""])[0]))
        elif route == "/api/frame-headers":
            try:
                self._send_json(frame_header_report(Path(query.get("output_dir", [""])[0])))
            except (OSError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == "/api/frame-crop":
            try:
                output_dir = Path(query.get("output_dir", [""])[0])
                manifest = _load_calibration_manifest(output_dir)
                if manifest is None:
                    raise ValueError(f"No calibration manifest found under {output_dir}")
                aligned = query.get("aligned", [""])[0]
                known = {path_key(frame["aligned"]) for frame in manifest.get("frames", []) if frame.get("aligned")}
                if path_key(aligned) not in known:
                    raise ValueError("Choose an aligned frame from this run's manifest")
                reference = reference_aligned_path(manifest)
                if not reference:
                    raise ValueError("The manifest does not record an alignment reference")
                self._send_json(registration_crops(
                    Path(aligned), Path(reference),
                    float(query.get("cx", ["nan"])[0]), float(query.get("cy", ["nan"])[0]),
                    int(float(query.get("size", ["384"])[0])),
                    locator=query.get("locator", ["0"])[0] == "1",
                ))
            except (OSError, ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == "/api/job/log":
            label, text = APP.log_text()
            slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower() or "job"
            self._send_text_download(text, f"neon_{slug}.log")
        elif route == '/api/survey/status':
            self._send_json(SURVEY.snapshot())
        elif route == "/api/exoplanet-lookup":
            try:  # only the planet name is sent, to the NASA Exoplanet Archive
                self._send_json(lookup_planet(query.get("name", [""])[0]))
            except (OSError, ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == "/api/zoom-crop":
            try:
                self._send_json(zoom_crop(query.get("path", [""])[0], float(query.get("x", ["nan"])[0]),
                                          float(query.get("y", ["nan"])[0]), int(float(query.get("size", ["96"])[0])),
                                          query.get("contrast", ["auto"])[0]))
            except (OSError, ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == '/api/epoch-survey/status':
            try:
                self._send_json(epoch_survey_snapshot(query.get("root", [""])[0]))
            except (OSError, ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == "/api/stretch":
            query = parse_qs(urlparse(self.path).query)
            try:
                self._send_json(preview_payload(query.get("path", [""])[0],
                                                query.get("version", [""])[0]))
            except (OSError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        elif route == "/api/status":
            self._send_json(
                {
                    "version": __version__,
                    "native_acceleration": native_core.accelerated,
                    "job": APP.snapshot(),
                }
            )
        elif route == "/api/job":
            if "since" in query:
                try:
                    since = max(0, int(query["since"][0]))
                    job_id = int(query["job"][0]) if query.get("job", [""])[0] != "" else None
                except ValueError:
                    self._send_json({"error": "since and job must be integers"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(APP.log_slice(since, job_id))
            else:
                self._send_json(APP.snapshot())
        elif route == "/api/artifact":
            self._serve_artifact()
        elif route == "/api/calibration-inspect":
            output_dir = query.get("output_dir", [""])[0].strip()
            self._send_json({"report": load_calibration_inspection(Path(output_dir)) if output_dir else None})
        elif route == "/api/live-products":
            query = parse_qs(urlparse(self.path).query)
            output_dir = Path(query.get("output_dir", [""])[0])
            include_manifest = query.get("include_manifest", ["0"])[0] == "1"
            master_dark = output_dir / "masters" / "master_dark.fits"
            master_flat = output_dir / "masters" / "master_flat.fits"
            calibrated_dir = output_dir / "calibrated"
            aligned_dir = output_dir / "aligned"
            manifest_path = output_dir / "calibration_manifest.json"
            # scandir's entry types avoid a stat per file, which is slow on
            # Windows drives mounted in WSL.
            def files_in(folder: Path) -> list[Path]:
                if not folder.exists():
                    return []
                with os.scandir(folder) as entries:
                    return sorted(folder / entry.name for entry in entries if entry.is_file())
            calibrated_paths = files_in(calibrated_dir)
            aligned_paths = files_in(aligned_dir)
            try:
                aligned_has_wcs = bool(
                    aligned_paths and header_has_wcs_hint(fits.getheader(aligned_paths[0]))
                )
            except OSError:
                aligned_has_wcs = False
            aligned_stack_preview = output_dir / "aligned_stack_preview.png"
            rms_preview = output_dir / "variability_rms_preview.png"
            manifest = _load_calibration_manifest(output_dir) or {}
            quality_review_dir = output_dir / "quality_review"
            review_root = quality_review_dir.resolve() if quality_review_dir.exists() else None
            quality_review_images = [
                str(review_root / path.name) for path in files_in(quality_review_dir) if path.suffix.lower() == ".png"
            ] if review_root else []
            self._send_json(
                {
                    "master_dark": str(master_dark.resolve()) if master_dark.exists() else None,
                    "master_flat": str(master_flat.resolve()) if master_flat.exists() else None,
                    "calibrated_dir": str(calibrated_dir.resolve()) if calibrated_dir.exists() else None,
                    "aligned_dir": str(aligned_dir.resolve()) if aligned_dir.exists() else None,
                    "calibrated_count": len(calibrated_paths),
                    "aligned_count": len(aligned_paths),
                    "wcs_ready_count": len(aligned_paths) if aligned_has_wcs else 0,
                    "aligned_stack_preview": manifest.get("aligned_stack_preview"),
                    "variability_rms_preview": manifest.get("variability_rms_preview"),
                    "variability_noise_preview": manifest.get("variability_noise_preview"),
                    "scout_status": _load_scout_status(output_dir),
                    "quality_review_images": quality_review_images,
                    "photometry": _saved_photometry(output_dir) if include_manifest else None,
                    "integration": integration_summary(manifest.get('frames', []), reviewed=True),
                    "log_files": recent_log_files(output_dir),
                    "manifest": (
                        manifest
                        if include_manifest and manifest
                        else None
                    ),
                }
            )
        else:
            self.send_error(HTTPStatus.NOT_FOUND.value)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            body = self._read_json()
            if route.startswith('/api/epoch-survey/'):
                from .epoch_survey import init_survey, native_path
                root = str(body.get("root", "")).strip()
                if not root:
                    raise ValueError("Choose the survey folder first.")
                busy_here = EPOCH_SURVEY.watching() and native_path(EPOCH_SURVEY.root or "") == native_path(root)
                if route == '/api/epoch-survey/config':
                    if busy_here:
                        raise ValueError("Stop the live watch before changing its settings.")
                    init_survey(root, **{key: body[key] for key in EPOCH_SURVEY_SETTINGS if key in body})
                    self._send_json(epoch_survey_snapshot(root))
                elif route == '/api/epoch-survey/archive':
                    self._job_response(APP.start({"root": root, "write": bool(body.get("write"))}, _epoch_survey_archive,
                                                 "Epoch archive" + (" (write)" if body.get("write") else " plan")))
                elif route == '/api/epoch-survey/run':
                    if busy_here:
                        raise ValueError("The live watch is processing this survey; stop it before a full run.")
                    self._job_response(APP.start(dict(body, root=root), _epoch_survey_run, "Epoch survey run"))
                elif route == '/api/epoch-survey/watch':
                    if body.get("action") == "stop":
                        EPOCH_SURVEY.stop()
                    else:
                        if APP.snapshot()["status"] == "running" and APP.snapshot()["label"].startswith("Epoch survey"):
                            raise ValueError("An epoch survey run is in progress; wait for it before watching.")
                        EPOCH_SURVEY.start(root, float(body.get("poll", 30)), float(body.get("quiet_minutes", 4)))
                    self._send_json(EPOCH_SURVEY.snapshot())
                else:
                    self.send_error(HTTPStatus.NOT_FOUND.value)
            elif route == '/api/survey/config':
                SURVEY.configure(body)
                self._send_json(SURVEY.snapshot())
            elif route in ('/api/survey/start', '/api/survey/process'):
                if body:
                    SURVEY.configure(body)
                self._send_json(SURVEY.start(once=route.endswith('/process')))
            elif route == '/api/survey/stop':
                self._send_json(SURVEY.stop())
            elif route == '/api/survey/scan':
                if body:
                    SURVEY.configure(body)
                with SURVEY.lock:
                    if SURVEY.running_job or SURVEY.enabled:
                        raise ValueError('The survey watcher already scans automatically. Stop it before changing or rescanning settings.')
                    SURVEY.scan()
                self._send_json(SURVEY.snapshot())
            elif route == '/api/survey/reference':
                if SURVEY.snapshot()['enabled'] or SURVEY.snapshot()['running_job']:
                    raise ValueError('Stop the survey watcher and wait for its science job before rebuilding a reference.')
                config = watch_config(body)
                reviewed = [str(Path(p).resolve()) for p in body.get('reviewed_paths', [])]
                if not reviewed or not body.get('reference_reviewed'):
                    raise ValueError('Select previously acquired reference exposures and confirm you reviewed them for artifacts and existing candidates.')
                config.update(reviewed_paths=reviewed)
                self._job_response(APP.start(config, _survey_reference, 'Build reviewed survey reference'))
            elif route == '/api/survey/catalog-check':
                from .survey_catalogs import refresh_packet_catalogs
                config = dict(SURVEY.config)
                if not config.get('catalog_checks'):
                    raise ValueError('Enable named astronomy catalog checks in the survey settings first.')
                self._send_json(refresh_packet_catalogs(Path(body['packet_path']), config))
            elif route == "/api/scan":
                records = discover_fits(Path(body["root"]), exclude_roots=[body.get('output_dir')], exclude_generated=True)
                staged = [record.to_dict() for record in records]
                self._send_json({"frames": staged, "integration": integration_summary(staged)})
            elif route == "/api/demo":
                demo_root = PROJECT_ROOT / "demo_observing_run"
                self._send_json(create_demo_dataset(demo_root))
            elif route == "/api/sample":
                preset = str(body.get("preset", "")).strip()
                sample_root = PROJECT_ROOT / "sample_observing_runs" / preset
                self._send_json(create_sample_dataset(sample_root, preset))
            elif route == "/api/run":
                accepted = APP.start(PipelineConfig.from_dict(body))
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/calibration-inspect":
                if not str(body.get("output_dir", "") or "").strip():
                    raise ValueError("Choose the output folder first.")
                self._job_response(APP.start(body, run_calibration_inspection, "Calibration inspection"))
            elif route == "/api/calibrate":
                accepted = APP.start(
                    CalibrationConfig.from_dict(body),
                    runner=run_calibration_pipeline,
                    label="Calibration",
                )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/resume":
                output_dir = Path(body["output_dir"])
                if isinstance(body.get("lights"), list) and len(body["lights"]):
                    config = CalibrationConfig(
                        darks=[Path(path) for path in body.get("darks", [])],
                        flats=[Path(path) for path in body.get("flats", [])],
                        dark_flats=[Path(path) for path in body.get("dark_flats", [])],
                        biases=[Path(path) for path in body.get("biases", [])],
                        lights=[Path(path) for path in body.get("lights", [])],
                        output_dir=output_dir,
                        align_frames=bool(body.get("align_frames", True)),
                        solve_wcs=bool(body.get("solve_wcs", True)),
                        solve_field_executable=str(body.get("solve_field_executable", "auto")),
                        workflow_mode=str(body.get("workflow_mode", "science")),
                        staging_root=Path(body["staging_root"]) if body.get("staging_root") else None,
                        archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else None,
                        archive_on_complete=bool(body.get("archive_on_complete", False)),
                        verbose=bool(body.get("verbose", False)),
                        dark_offset_shift=bool(body.get("dark_offset_shift", False)),
                        dark_optimization=bool(body.get("dark_optimization", False)),
                        dark_scaling=bool(body.get("dark_scaling", False)),
                        cosmetic_correction=None if body.get("cosmetic_correction") is None else bool(body.get("cosmetic_correction")), **_flat_map_options(body),
                    )
                    accepted = APP.start(config, runner=run_calibration_pipeline, label="Resume calibration")
                else:
                    manifest = _load_calibration_manifest(output_dir)
                    if manifest is not None and isinstance(manifest.get("lights"), list):
                        config = CalibrationConfig(
                            darks=[Path(path) for path in manifest["darks"]],
                            flats=[Path(path) for path in manifest["flats"]],
                            dark_flats=[Path(path) for path in manifest.get("dark_flats", [])],
                            biases=[Path(path) for path in manifest.get("biases", [])],
                            lights=[Path(path) for path in manifest["lights"]],
                            output_dir=output_dir,
                            align_frames=bool(manifest.get("align_frames", True)),
                            solve_wcs=bool(manifest.get("solve_wcs", True)),
                            solve_field_executable=str(manifest.get("solve_field_executable", "auto")),
                            workflow_mode=str(body.get("workflow_mode", manifest.get("workflow_mode", "science"))),
                            staging_root=Path(body["staging_root"]) if body.get("staging_root") else (Path(manifest["staging_root"]) if manifest.get("staging_root") else None),
                            archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else (Path(manifest["archive_dir"]) if manifest.get("archive_dir") else None),
                            archive_on_complete=bool(body.get("archive_on_complete", manifest.get("archive_on_complete", False))),
                            verbose=bool(body.get("verbose", False)),
                            dark_offset_shift=bool(body.get("dark_offset_shift", False)),
                            dark_optimization=bool(body.get("dark_optimization", False)),
                            dark_scaling=bool(body.get("dark_scaling", False)),
                            cosmetic_correction=None if body.get("cosmetic_correction") is None else bool(body.get("cosmetic_correction")), **_flat_map_options(body),
                        )
                        accepted = APP.start(config, runner=run_calibration_pipeline, label="Resume calibration")
                    elif isinstance(body.get("root_path"), str) and body["root_path"].strip():
                        raw_root = Path(body["root_path"])
                        frames = discover_fits(raw_root)
                        excluded_root = output_dir.resolve()
                        lighting = [Path(frame.path) for frame in frames if frame.frame_type == "light" and not Path(frame.path).resolve().is_relative_to(excluded_root)]
                        dark_frames = [Path(frame.path) for frame in frames if frame.frame_type == "dark" and not Path(frame.path).resolve().is_relative_to(excluded_root)]
                        flat_frames = [Path(frame.path) for frame in frames if frame.frame_type == "flat" and not Path(frame.path).resolve().is_relative_to(excluded_root)]
                        if lighting:
                            config = CalibrationConfig(
                                darks=dark_frames,
                                flats=flat_frames,
                                dark_flats=[Path(f.path) for f in frames if f.frame_type == 'dark_flat' and not Path(f.path).resolve().is_relative_to(excluded_root)],
                                biases=[Path(f.path) for f in frames if f.frame_type == 'bias' and not Path(f.path).resolve().is_relative_to(excluded_root)],
                                lights=lighting,
                                output_dir=output_dir,
                                align_frames=bool(body.get("align_frames", True)),
                                solve_wcs=bool(body.get("solve_wcs", True)),
                                solve_field_executable=str(body.get("solve_field_executable", "auto")),
                                workflow_mode=str(body.get("workflow_mode", "science")),
                                staging_root=Path(body["staging_root"]) if body.get("staging_root") else None,
                                archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else None,
                                archive_on_complete=bool(body.get("archive_on_complete", False)),
                                verbose=bool(body.get("verbose", False)),
                                dark_offset_shift=bool(body.get("dark_offset_shift", False)),
                                dark_optimization=bool(body.get("dark_optimization", False)),
                                dark_scaling=bool(body.get("dark_scaling", False)),
                                cosmetic_correction=None if body.get("cosmetic_correction") is None else bool(body.get("cosmetic_correction")), **_flat_map_options(body),
                            )
                            accepted = APP.start(config, runner=run_calibration_pipeline, label="Resume calibration")
                        else:
                            accepted = APP.start(
                                output_dir,
                                runner=resume_calibration_products,
                                label="Recovery",
                            )
                    else:
                        accepted = APP.start(
                            output_dir,
                            runner=resume_calibration_products,
                            label="Recovery",
                        )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/stop":
                accepted = APP.stop()
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/archive":
                source_dir = Path(body["source_dir"])
                archive_dir = Path(body["archive_dir"])
                accepted = APP.start(
                    source_dir,
                    runner=lambda source, log, progress: sync_tree_to_archive(
                        source,
                        archive_dir,
                        log,
                        progress,
                    ),
                    label="Archive sync",
                )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/frame-review":
                if APP.snapshot()["status"] == "running":
                    raise ValueError(
                        "Wait for preprocessing to finish before reviewing frames"
                    )
                self._send_json(
                    apply_frame_review(
                        Path(body["output_dir"]),
                        Path(body["aligned"]),
                        bool(body["included"]),
                    )
                )
            elif route == "/api/frame-review/batch":
                if APP.snapshot()["status"] == "running":
                    raise ValueError("Wait for preprocessing to finish before reviewing frames")
                decisions = body.get("decisions")
                if decisions is None:
                    decisions = [{"aligned": path, "included": bool(body.get("included"))}
                                 for path in body.get("aligned", [])]
                if not isinstance(decisions, list) or not decisions:
                    raise ValueError("Choose at least one frame to review")
                self._send_json(apply_frame_review_batch(Path(body["output_dir"]), decisions))
            elif route == "/api/review/finalize":
                if APP.snapshot()["status"] == "running":
                    self._job_response(False)
                    return
                stack_method = body.get("stack_method", "median")
                stack_options = body.get("stack_options") if isinstance(body.get("stack_options"), dict) else None
                accepted = APP.start(
                    Path(body["output_dir"]),
                    runner=lambda output_dir, log, progress: rebuild_reviewed_calibration_products(
                        output_dir,
                        log,
                        progress,
                        stack_method=stack_method,
                        background_scout=True,
                        stack_options=stack_options,
                    ),
                    label="Reference preparation",
                )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/photometry":
                if APP.snapshot()["status"] == "running":
                    self._job_response(False)
                    return
                manifest = _load_calibration_manifest(Path(body['output_dir'])) or {}
                if not manifest.get('aligned_stack'):
                    raise ValueError('Prepare the reference field after reviewing exposures before measuring light curves')
                if not body.get('targets') or not body.get('comparisons'):
                    raise ValueError('Select at least one science target and one comparison star')
                # Use the saved review, not a potentially stale browser frame list.
                body['lights'] = [f['aligned'] for f in manifest.get('frames', []) if f.get('included', True)]
                if not body['lights']:
                    raise ValueError('No accepted exposures remain for photometry')
                accepted = APP.start(
                    PipelineConfig.from_dict(body),
                    runner=run_aligned_photometry,
                    label="Photometry",
                )
                self._job_response(accepted)
            elif route == "/api/variability-map":
                self._job_response(APP.start(Path(body['output_dir']), runner=refresh_noise_products,
                                             label="Variability map update"))
            elif route == "/api/quality/train":
                self._job_response(APP.start(Path(body['output_dir']), runner=train_reviewed_quality,
                                             label="Local quality model training"))
            elif route == "/api/scout":
                if APP.snapshot()['status'] == 'running':
                    self._job_response(False)
                    return
                self._send_json(start_existing_background_rms_scout(Path(body['output_dir']), lambda _: None))
            elif route == "/api/aavso":
                accepted = APP.start(body, runner=export_aavso, label="AAVSO export")
                self._send_json({"accepted": accepted}, HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT)
            elif route == "/api/star-position":
                self._send_json(star_position(body))
            elif route == "/api/sky-position":
                self._send_json(sky_position(body))
            elif route == "/api/render-image":
                self._send_json(render_artistic(body))
            elif route == "/api/watermark":
                self._send_json(watermark_preview(body))
            elif route == "/api/dso-process":
                if APP.snapshot()["status"] == "running":
                    self._send_json({"error": "Another job is running; process the image when it finishes."},
                                    HTTPStatus.CONFLICT)
                    return
                lines: list[str] = []
                summary = process_reviewed_image(Path(body["output_dir"]), body.get("options") or {}, log=lines.append)
                self._send_json({**summary, "log": lines})
            elif route == "/api/periodogram":
                csv_path = Path(body["csv"])
                method = str(body.get("method", "lomb_scargle"))
                output_dir = Path(body["output_dir"]) if body.get("output_dir") else None
                if method == "period_search":
                    self._send_json(write_period_search_product(csv_path, output_dir, **period_search_options(body)))
                elif method == "transit_fit":
                    self._send_json(write_transit_product(csv_path, output_dir, **transit_options(body)))
                else:
                    self._send_json(write_periodogram_product(csv_path, method, output_dir, str(body.get("flux_method", "auto")), body.get("filter_name"), str(body.get('time_axis', 'elapsed'))))
            elif route == "/api/submission-package":
                # A database submission package from a saved light curve: the transit fit and the files the
                # upload form asks for, without measuring the images again.
                from .submission_package import write_submission_package
                self._send_json(write_submission_package(Path(body["csv"]), database=body.get("database") or "aavso",
                                                         comparisons=body.get("comparisons"), **transit_options(body)))
            elif route == "/api/aas-plot":
                csv_path = Path(body["csv"])
                output_dir = Path(body["output_dir"]) if body.get("output_dir") else None
                self._send_json(write_aas_light_curve_plot(csv_path, output_dir, str(body.get("flux_method", "auto")), body.get("filter_name"), str(body.get('time_axis', 'elapsed'))))
            elif route == '/api/plot-view':
                self._send_json(render_saved_plot(Path(body['csv']), str(body.get('kind', 'summary')), body.get('source'), str(body.get('time_axis', 'elapsed')), str(body.get('workflow_mode', 'variable_star'))))
            elif route == "/api/batch/export":
                config = PipelineConfig.from_dict(body["config"])
                self._send_json(prepare_slurm_job(config, body.get("slurm", {})))
            elif route == "/api/batch/submit":
                config = PipelineConfig.from_dict(body["config"])
                self._send_json(submit_slurm_job(config, body.get("slurm", {})))
            else:
                self.send_error(HTTPStatus.NOT_FOUND.value)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def _open_browser(address: str) -> bool:
    """Open the workstation in the desktop's default browser.

    On a Linux desktop the browser is started through GIO or xdg-open with its
    output discarded: xdg-open's fallbacks and the browser's GPU drivers
    otherwise print errors into the server's terminal.
    """
    if platform.system() == "Linux" and not running_under_wsl():
        if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
            return False
        quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if shutil.which("gio"):
            try:
                if subprocess.run(["gio", "open", address], timeout=15, check=False, **quiet).returncode == 0:
                    return True
            except (OSError, subprocess.TimeoutExpired):
                pass
        if shutil.which("xdg-open"):
            try:
                subprocess.Popen(["xdg-open", address], start_new_session=True, **quiet)
                return True
            except OSError:
                pass
        return False
    try:
        return webbrowser.open(address)
    except webbrowser.Error:
        return False


def _open_browser_or_hint(address: str) -> None:
    if not _open_browser(address):
        print(f"Open {address} in your browser")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    address = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"NEON Astro Console listening on {address}")
    if open_browser:
        threading.Timer(0.6, _open_browser_or_hint, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NEON Astro Console")
    finally:
        SURVEY.stop()
        server.server_close()
