from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import PipelineConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.:/-]+$")


def _validated(value: str, label: str) -> str:
    if not value or not SAFE_VALUE.fullmatch(value):
        raise ValueError(f"Invalid Slurm {label}: {value!r}")
    return value


def _wsl_path(path: Path) -> str:
    resolved = str(path.resolve())
    if platform.system() != "Windows":
        return resolved
    if len(resolved) >= 3 and resolved[1:3] == ":\\":
        drive = resolved[0].lower()
        remainder = resolved[3:].replace("\\", "/")
        return f"/mnt/{drive}/{remainder}"
    executable = shutil.which("wsl.exe") or shutil.which("wsl")
    if not executable:
        raise RuntimeError("WSL is not available on this Windows installation")
    completed = subprocess.run(
        [executable, "-e", "wslpath", "-a", "-u", resolved],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or f"Could not translate WSL path: {resolved}")
    return completed.stdout.strip()


def _config_for_linux(config: PipelineConfig) -> dict[str, Any]:
    return {
        "darks": [_wsl_path(path) for path in config.darks],
        "flats": [_wsl_path(path) for path in config.flats],
        "dark_flats": [_wsl_path(path) for path in config.dark_flats],
        "lights": [_wsl_path(path) for path in config.lights],
        "output_dir": _wsl_path(config.output_dir),
        "target": asdict(config.target),
        "targets": [asdict(star) for star in (config.targets or [config.target])],
        "comparisons": [asdict(star) for star in config.comparisons],
        "aperture_radius": config.aperture_radius,
        "annulus_inner": config.annulus_inner,
        "annulus_outer": config.annulus_outer,
        "align_frames": config.align_frames,
        "solve_wcs": config.solve_wcs,
        "solve_field_executable": config.solve_field_executable,
        "save_intermediates": config.save_intermediates,
        "generate_diagnostics": config.generate_diagnostics,
        "workflow_mode": config.workflow_mode,
        "detrend_method": config.detrend_method,
        "detrend_polynomial_degree": config.detrend_polynomial_degree,
    }


def prepare_slurm_job(config: PipelineConfig, options: dict[str, Any]) -> dict[str, str]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    job_name = _validated(str(options.get("job_name", "neon-photometry")), "job name")
    time_limit = _validated(str(options.get("time_limit", "02:00:00")), "time limit")
    memory = _validated(str(options.get("memory", "8G")), "memory")
    cpus = int(options.get("cpus", 4))
    if cpus < 1 or cpus > 256:
        raise ValueError("Slurm CPU count must be between 1 and 256")
    partition = str(options.get("partition", "")).strip()
    if partition:
        partition = _validated(partition, "partition")

    config_path = config.output_dir / "neon_pipeline.slurm.json"
    script_path = config.output_dir / "neon_pipeline.sbatch"
    linux_config_path = _wsl_path(config_path)
    linux_project_root = _wsl_path(PROJECT_ROOT)
    linux_output_dir = _wsl_path(config.output_dir)
    config_path.write_text(json.dumps(_config_for_linux(config), indent=2), encoding="utf-8")

    directives = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={shlex.quote(linux_output_dir + '/neon-photometry-%j.out')}",
        f"#SBATCH --error={shlex.quote(linux_output_dir + '/neon-photometry-%j.err')}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={memory}",
    ]
    if partition:
        directives.append(f"#SBATCH --partition={partition}")
    directives.extend(
        [
            "",
            "set -euo pipefail",
            f"export PYTHONPATH={shlex.quote(linux_project_root + '/src')}${{PYTHONPATH:+:$PYTHONPATH}}",
            'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            "",
            f"python -m neon_photometry run {shlex.quote(linux_config_path)}",
            "",
        ]
    )
    script_path.write_text("\n".join(directives), encoding="utf-8", newline="\n")
    return {
        "config_path": str(config_path.resolve()),
        "script_path": str(script_path.resolve()),
        "linux_config_path": linux_config_path,
        "linux_script_path": _wsl_path(script_path),
        "script": script_path.read_text(encoding="utf-8"),
    }


def submit_slurm_job(config: PipelineConfig, options: dict[str, Any]) -> dict[str, str]:
    prepared = prepare_slurm_job(config, options)
    if platform.system() == "Windows":
        executable = shutil.which("wsl.exe") or shutil.which("wsl")
        if not executable:
            raise RuntimeError("WSL is not available on this Windows installation")
        command = [executable, "-e", "sbatch", prepared["linux_script_path"]]
    else:
        executable = shutil.which("sbatch")
        if not executable:
            raise RuntimeError("sbatch is not installed or is not available on PATH")
        command = [executable, prepared["script_path"]]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "Slurm submission failed")
    prepared["submission"] = completed.stdout.strip()
    return prepared
