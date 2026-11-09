from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path


Log = Callable[[str], None]
Progress = Callable[[float], None]


def _copy_file(source: Path, destination: Path) -> None:
    """Copy contents and timestamps, tolerating mounts that refuse chmod.

    shutil.copy2 also copies permission bits; Windows drives mounted in WSL
    reject that with "Operation not permitted". The modification time is what
    incremental sync compares, so keep it even when the mode cannot be set.
    """
    shutil.copyfile(source, destination)
    try:
        shutil.copystat(source, destination)
    except PermissionError:
        stat = source.stat()
        os.utime(destination, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def _copy_required(source: Path, destination: Path) -> bool:
    if not destination.exists():
        return True
    source_stat = source.stat()
    destination_stat = destination.stat()
    return (
        source_stat.st_size != destination_stat.st_size
        or destination_stat.st_mtime_ns < source_stat.st_mtime_ns
    )


def sync_tree_to_archive(
    source_dir: Path,
    archive_dir: Path,
    log: Log = print,
    progress: Progress = lambda _: None,
) -> dict[str, object]:
    """Incrementally copy a completed staging tree while retaining its checkpoint."""
    source_dir = Path(source_dir).resolve()
    archive_dir = Path(archive_dir).resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise ValueError(f"Archive source directory does not exist: {source_dir}")
    if source_dir == archive_dir:
        raise ValueError("Archive destination must differ from the staging directory")
    if archive_dir.is_relative_to(source_dir):
        raise ValueError("Archive destination cannot live inside the staging directory")

    files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.name != ".neon_archive_manifest.json"
    )
    archive_dir.mkdir(parents=True, exist_ok=True)
    log(f"Archive sync started: {source_dir} -> {archive_dir}")
    copied_files = 0
    skipped_files = 0
    copied_bytes = 0
    for index, source in enumerate(files, start=1):
        destination = archive_dir / source.relative_to(source_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if _copy_required(source, destination):
            _copy_file(source, destination)
            copied_files += 1
            copied_bytes += source.stat().st_size
        else:
            skipped_files += 1
        progress(index / max(len(files), 1))

    result = {
        "source_dir": str(source_dir),
        "archive_dir": str(archive_dir),
        "total_files": len(files),
        "copied_files": copied_files,
        "skipped_files": skipped_files,
        "copied_bytes": copied_bytes,
        "completed_at": datetime.now(UTC).isoformat(),
        "staging_retained": True,
    }
    (archive_dir / ".neon_archive_manifest.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    log(
        "Archive sync complete: "
        f"{copied_files} copied, {skipped_files} already current; "
        "C: staging checkpoint retained"
    )
    progress(1.0)
    return result
