from __future__ import annotations

import json
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.parse import parse_qs

from astropy.io import fits

from . import __version__
from .archive import sync_tree_to_archive
from .analysis import write_aas_light_curve_plot, write_periodogram_product
from .batch import prepare_slurm_job, submit_slurm_job
from .demo import create_demo_dataset, create_sample_dataset
from .fitsio import discover_fits, header_has_wcs_hint
from .models import CalibrationConfig, PipelineConfig
from .native import native_core
from .pipeline import run_aligned_photometry, run_pipeline
from .preprocessing import (
    _load_calibration_manifest,
    apply_frame_review,
    rebuild_reviewed_calibration_products,
    resume_calibration_products,
    run_calibration_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PROJECT_ROOT / "web"


class PipelineStopped(RuntimeError):
    pass


@dataclass
class JobState:
    status: str = "idle"
    progress: float = 0.0
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None


class Application:
    def __init__(self) -> None:
        self.job = JobState()
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.job.status,
                "progress": self.job.progress,
                "logs": list(self.job.logs),
                "result": self.job.result,
                "error": self.job.error,
            }

    def update_live(self, **values: Any) -> None:
        with self.lock:
            if self.job.result is None:
                self.job.result = {}
            self.job.result.update(values)

    def _append_log(self, message: str) -> None:
        with self.lock:
            self.job.logs.append(message)
            self.job.logs = self.job.logs[-180:]

    def _set_progress(self, value: float) -> None:
        if self.cancel_event.is_set():
            raise PipelineStopped("Stop requested")
        with self.lock:
            self.job.progress = max(0.0, min(1.0, float(value)))

    def start(
        self,
        config: CalibrationConfig | PipelineConfig | Path,
        runner: Any = run_pipeline,
        label: str = "Pipeline",
    ) -> bool:
        with self.lock:
            if self.job.status == "running":
                return False
            self.cancel_event.clear()
            self.job = JobState(status="running", logs=[f"{label} job queued"])

        def worker() -> None:
            try:
                result = runner(config, self._append_log, self._set_progress)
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
            self.job.logs.append(
                "Stop requested; current atomic step will finish before pausing"
            )
            self.job.logs = self.job.logs[-180:]
            return True


APP = Application()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "NeonAstroConsole"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, value: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(value).encode("utf-8")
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
        if not path.exists() or path.suffix.lower() not in {".png", ".csv", ".json", ".fits"}:
            self.send_error(HTTPStatus.NOT_FOUND.value)
            return
        content_type = {
            ".png": "image/png",
            ".csv": "text/csv; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".fits": "application/fits",
        }[path.suffix.lower()]
        payload = path.read_bytes()
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/":
            self._serve_static("index.html", "text/html; charset=utf-8")
        elif route == "/styles.css":
            self._serve_static("styles.css", "text/css; charset=utf-8")
        elif route == "/app.js":
            self._serve_static("app.js", "text/javascript; charset=utf-8")
        elif route == "/api/status":
            self._send_json(
                {
                    "version": __version__,
                    "native_acceleration": native_core.accelerated,
                    "job": APP.snapshot(),
                }
            )
        elif route == "/api/job":
            self._send_json(APP.snapshot())
        elif route == "/api/artifact":
            self._serve_artifact()
        elif route == "/api/live-products":
            query = parse_qs(urlparse(self.path).query)
            output_dir = Path(query.get("output_dir", [""])[0])
            include_manifest = query.get("include_manifest", ["0"])[0] == "1"
            master_dark = output_dir / "masters" / "master_dark.fits"
            master_flat = output_dir / "masters" / "master_flat.fits"
            calibrated_dir = output_dir / "calibrated"
            aligned_dir = output_dir / "aligned"
            manifest_path = output_dir / "calibration_manifest.json"
            calibrated_paths = (
                [path for path in calibrated_dir.iterdir() if path.is_file()]
                if calibrated_dir.exists()
                else []
            )
            aligned_paths = (
                [path for path in aligned_dir.iterdir() if path.is_file()]
                if aligned_dir.exists()
                else []
            )
            try:
                aligned_has_wcs = bool(
                    aligned_paths and header_has_wcs_hint(fits.getheader(aligned_paths[0]))
                )
            except OSError:
                aligned_has_wcs = False
            aligned_stack_preview = output_dir / "aligned_stack_preview.png"
            rms_preview = output_dir / "variability_rms_preview.png"
            quality_review_dir = output_dir / "quality_review"
            quality_review_images = [
                str(path.resolve())
                for path in sorted(quality_review_dir.glob("*.png"))
                if quality_review_dir.exists() and path.is_file()
            ]
            self._send_json(
                {
                    "master_dark": str(master_dark.resolve()) if master_dark.exists() else None,
                    "master_flat": str(master_flat.resolve()) if master_flat.exists() else None,
                    "calibrated_dir": str(calibrated_dir.resolve()) if calibrated_dir.exists() else None,
                    "aligned_dir": str(aligned_dir.resolve()) if aligned_dir.exists() else None,
                    "calibrated_count": len(calibrated_paths),
                    "aligned_count": len(aligned_paths),
                    "wcs_ready_count": len(aligned_paths) if aligned_has_wcs else 0,
                    "aligned_stack_preview": str(aligned_stack_preview.resolve()) if aligned_stack_preview.exists() else None,
                    "variability_rms_preview": str(rms_preview.resolve()) if rms_preview.exists() else None,
                    "quality_review_images": quality_review_images,
                    "manifest": (
                        json.loads(manifest_path.read_text(encoding="utf-8"))
                        if include_manifest and manifest_path.exists()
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
            if route == "/api/scan":
                records = discover_fits(Path(body["root"]))
                self._send_json({"frames": [record.to_dict() for record in records]})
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
                        lights=[Path(path) for path in body.get("lights", [])],
                        output_dir=output_dir,
                        align_frames=bool(body.get("align_frames", True)),
                        solve_wcs=bool(body.get("solve_wcs", True)),
                        solve_field_executable=str(body.get("solve_field_executable", "auto")),
                        workflow_mode=str(body.get("workflow_mode", "science")),
                        staging_root=Path(body["staging_root"]) if body.get("staging_root") else None,
                        archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else None,
                        archive_on_complete=bool(body.get("archive_on_complete", False)),
                    )
                    accepted = APP.start(config, runner=run_calibration_pipeline, label="Resume calibration")
                else:
                    manifest = _load_calibration_manifest(output_dir)
                    if manifest is not None and isinstance(manifest.get("lights"), list):
                        config = CalibrationConfig(
                            darks=[Path(path) for path in manifest["darks"]],
                            flats=[Path(path) for path in manifest["flats"]],
                            lights=[Path(path) for path in manifest["lights"]],
                            output_dir=output_dir,
                            align_frames=bool(manifest.get("align_frames", True)),
                            solve_wcs=bool(manifest.get("solve_wcs", True)),
                            solve_field_executable=str(manifest.get("solve_field_executable", "auto")),
                            workflow_mode=str(body.get("workflow_mode", manifest.get("workflow_mode", "science"))),
                            staging_root=Path(body["staging_root"]) if body.get("staging_root") else (Path(manifest["staging_root"]) if manifest.get("staging_root") else None),
                            archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else (Path(manifest["archive_dir"]) if manifest.get("archive_dir") else None),
                            archive_on_complete=bool(body.get("archive_on_complete", manifest.get("archive_on_complete", False))),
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
                                lights=lighting,
                                output_dir=output_dir,
                                align_frames=bool(body.get("align_frames", True)),
                                solve_wcs=bool(body.get("solve_wcs", True)),
                                solve_field_executable=str(body.get("solve_field_executable", "auto")),
                                workflow_mode=str(body.get("workflow_mode", "science")),
                                staging_root=Path(body["staging_root"]) if body.get("staging_root") else None,
                                archive_dir=Path(body["archive_dir"]) if body.get("archive_dir") else None,
                                archive_on_complete=bool(body.get("archive_on_complete", False)),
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
            elif route == "/api/review/finalize":
                if APP.snapshot()["status"] == "running":
                    raise ValueError(
                        "Wait for preprocessing to finish before rebuilding the reviewed stack"
                    )
                stack_method = body.get("stack_method", "median")
                accepted = APP.start(
                    Path(body["output_dir"]),
                    runner=lambda output_dir, log, progress: rebuild_reviewed_calibration_products(
                        output_dir,
                        log,
                        progress,
                        stack_method=stack_method,
                    ),
                    label="Review rebuild",
                )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/photometry":
                accepted = APP.start(
                    PipelineConfig.from_dict(body),
                    runner=run_aligned_photometry,
                    label="Photometry",
                )
                self._send_json(
                    {"accepted": accepted},
                    HTTPStatus.ACCEPTED if accepted else HTTPStatus.CONFLICT,
                )
            elif route == "/api/periodogram":
                csv_path = Path(body["csv"])
                method = str(body.get("method", "lomb_scargle"))
                output_dir = Path(body["output_dir"]) if body.get("output_dir") else None
                self._send_json(write_periodogram_product(csv_path, method, output_dir))
            elif route == "/api/aas-plot":
                csv_path = Path(body["csv"])
                output_dir = Path(body["output_dir"]) if body.get("output_dir") else None
                self._send_json(write_aas_light_curve_plot(csv_path, output_dir))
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


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    address = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"NEON Astro Console listening on {address}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NEON Astro Console")
    finally:
        server.server_close()
