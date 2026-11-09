"""Organize survey exposures into per-night epochs stored as lossless tarballs.

Layout under the archive root::

    epochs/e001_2026-09-18.tar   epoch.json + lights/<original name>.fz
    epochs/index.json            every epoch, its frames and their SHA-256

Each frame is tile-compressed losslessly (HCOMPRESS with scale 0, the fpack
standard; ~2x on 16-bit camera frames) and stored in an uncompressed tar, so a
single frame can be read straight from the archive without extracting the
rest. Every archive is verified pixel-for-pixel against the originals before
it is finalized. Original files are never modified or deleted.

A frame inside an archive is addressed as ``<archive.tar>::<member>``.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning

from .calibration import observing_night
from .fitsio import FITS_SUFFIXES, infer_frame_type, observation_jd

FORMAT_VERSION = 1
MEMBER_SEPARATOR = "::"
COMPRESSION = {"compression_type": "HCOMPRESS_1", "hcomp_scale": 0}
Log = Callable[[str], None]


def is_archive_member(path: object) -> bool:
    return MEMBER_SEPARATOR in str(path) and str(path).split(MEMBER_SEPARATOR, 1)[0].lower().endswith(".tar")


def split_member(path: object) -> tuple[Path, str]:
    archive, member = str(path).split(MEMBER_SEPARATOR, 1)
    # Path() on Windows turns the member's "/" into "\"; tar names always use "/".
    return Path(archive), member.replace("\\", "/")


def member_path(archive: Path, member: str) -> str:
    return f"{archive}{MEMBER_SEPARATOR}{member}"


_MEMBER_TABLES: dict[tuple[str, int, int], dict[str, tuple[int, int]]] = {}


def _member_table(archive: Path) -> dict[str, tuple[int, int]]:
    """Data offset and size of every member; cached until the archive changes."""
    stat = archive.stat()
    key = (os.path.abspath(archive), stat.st_size, stat.st_mtime_ns)
    table = _MEMBER_TABLES.get(key)
    if table is None:
        with tarfile.open(archive, "r:") as tar:
            table = {info.name: (info.offset_data, info.size) for info in tar if info.isfile()}
        if len(_MEMBER_TABLES) > 64:
            _MEMBER_TABLES.clear()
        _MEMBER_TABLES[key] = table
    return table


def read_member_bytes(path: object) -> bytes:
    archive, member = split_member(path)
    location = _member_table(archive).get(member)
    if location is None:
        raise FileNotFoundError(f"{member} is not a file in {archive}")
    offset, size = location
    with archive.open("rb") as stream:
        stream.seek(offset)
        return stream.read(size)


def read_archive_json(archive: Path, member: str = "epoch.json") -> dict:
    return json.loads(read_member_bytes(member_path(Path(archive), member)).decode("utf-8"))


def open_member(path: object) -> fits.HDUList:
    """HDUList for a frame stored in an epoch archive (data loaded in memory)."""
    return fits.open(io.BytesIO(read_member_bytes(path)), memmap=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized(name: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


@dataclass
class SurveyFrame:
    source: str
    name: str
    sha256: str
    size: int
    night: str | None
    jd: float | None
    object: str
    frame_type: str
    filter: str
    exposure: float | None
    gain: object
    offset: object
    binning: object
    shape: list[int]
    ra_hint: str | None
    dec_hint: str | None


def _frame_record(path: Path, header: fits.Header, digest: str, size: int) -> SurveyFrame:
    exposure = header.get("EXPTIME", header.get("EXPOSURE"))
    return SurveyFrame(
        source=str(path), name=path.name, sha256=digest, size=size,
        night=observing_night(header), jd=observation_jd(header), object=str(header.get("OBJECT", "")),
        frame_type="light", filter=str(header.get("FILTER", "")), exposure=float(exposure) if exposure is not None else None,
        gain=header.get("GAIN"), offset=header.get("OFFSET"), binning=header.get("XBINNING"),
        shape=[int(header.get("NAXIS2", 0)), int(header.get("NAXIS1", 0))],
        ra_hint=str(header["OBJCTRA"]) if "OBJCTRA" in header else None,
        dec_hint=str(header["OBJCTDEC"]) if "OBJCTDEC" in header else None)


def scan_sources(roots: Iterable[Path], objects: Iterable[str], *, exclude: Iterable[str] = (),
                 log: Log = lambda _: None, cache: dict | None = None,
                 settle_seconds: float = 0.0) -> tuple[list[SurveyFrame], list[str]]:
    """Find light frames of the named objects; skip duplicate copies by content hash.

    ``cache`` (path -> size, mtime and the record or a skip marker) avoids
    re-reading and re-hashing unchanged files; it is updated in place. Files
    modified within ``settle_seconds`` are left for a later scan, since the
    camera may still be writing them.
    """
    wanted = {_normalized(name) for name in objects}
    patterns = [re.compile(pattern, re.IGNORECASE) for pattern in exclude]
    frames: dict[str, SurveyFrame] = {}
    notes: list[str] = []
    now = time.time()
    for root in roots:
        root = Path(root)
        if not root.exists():
            notes.append(f"source does not exist: {root}")
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in FITS_SUFFIXES or any(p.search(str(path)) for p in patterns):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if settle_seconds and now - stat.st_mtime < settle_seconds:
                continue
            key = os.path.abspath(path)
            cached = cache.get(key) if cache is not None else None
            if cached and cached.get("size") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
                if cached.get("frame"):
                    record = SurveyFrame(**cached["frame"])
                    record.source = str(path)
                    frames.setdefault(record.sha256, record)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", VerifyWarning)
                    header = fits.getheader(path)
            except Exception as exc:  # unreadable files are reported, never archived
                notes.append(f"unreadable {path}: {exc}")
                continue
            entry = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "frame": None}
            target = _normalized(header.get("OBJECT"))
            if infer_frame_type(path, header) == "light" and (
                    target in wanted or any(_normalized(part) in wanted for part in path.parts)):
                record = _frame_record(path, header, _sha256_file(path), stat.st_size)
                entry["frame"] = asdict(record)
                frames.setdefault(record.sha256, record)  # identical copies (e.g. the cloud-upload mirror) are skipped
            if cache is not None:
                cache[key] = entry
    names = defaultdict(list)
    for frame in frames.values():
        names[frame.name].append(frame)
    for name, same in names.items():
        if len(same) > 1:
            notes.append(f"{len(same)} different files share the name {name}; all are kept, with suffixes")
    log(f"Survey archive scan: {len(frames)} unique light frame(s)")
    return sorted(frames.values(), key=lambda f: (f.jd or 0, f.name)), notes


def pointing_hint(frame: SurveyFrame) -> tuple[float, float] | None:
    """Mount-reported (RA, Dec) in degrees from OBJCTRA/OBJCTDEC, if parseable."""
    try:
        ra = [float(part) for part in str(frame.ra_hint).replace(":", " ").split()]
        dec_text = str(frame.dec_hint).replace(":", " ").strip()
        sign = -1.0 if dec_text.startswith("-") else 1.0
        dec = [abs(float(part)) for part in dec_text.lstrip("+-").split()]
        ra_deg = 15.0 * (ra[0] + (ra[1] if len(ra) > 1 else 0) / 60 + (ra[2] if len(ra) > 2 else 0) / 3600)
        dec_deg = sign * (dec[0] + (dec[1] if len(dec) > 1 else 0) / 60 + (dec[2] if len(dec) > 2 else 0) / 3600)
        return ra_deg, dec_deg
    except (TypeError, ValueError, IndexError):
        return None


def separation_arcmin(first: tuple[float, float] | None, second: tuple[float, float] | None) -> float:
    if first is None or second is None:
        return 0.0
    ra1, dec1, ra2, dec2 = map(np.radians, (*first, *second))
    value = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return float(np.degrees(2 * np.arcsin(np.sqrt(min(1.0, value)))) * 60)


def group_visits(frames: list[SurveyFrame], gap_minutes: float = 20.0,
                 pointing_jump_arcmin: float = 8.0) -> list[list[SurveyFrame]]:
    """Consecutive exposures with the same settings and pointing, no gap over gap_minutes.

    Alternating fields observed back to back become separate visits because
    the mount position jumps between them.
    """
    visits, current = [], []
    for frame in sorted(frames, key=lambda f: f.jd or 0):
        settings = (frame.filter, frame.exposure, frame.gain, frame.offset, frame.binning)
        if current and ((frame.jd - current[-1].jd) * 1440 > gap_minutes
                        or settings != (current[-1].filter, current[-1].exposure, current[-1].gain,
                                        current[-1].offset, current[-1].binning)
                        or separation_arcmin(pointing_hint(frame), pointing_hint(current[-1])) > pointing_jump_arcmin):
            visits.append(current)
            current = []
        current.append(frame)
    if current:
        visits.append(current)
    return visits


def _index_path(archive_root: Path) -> Path:
    return Path(archive_root) / "epochs" / "index.json"


def epoch_archive(archive_root: Path, entry: dict) -> Path:
    """Index entries store archive names relative to epochs/, so the index works
    from Windows and WSL alike."""
    return Path(archive_root) / "epochs" / Path(str(entry["archive"]).replace("\\", "/")).name


def load_index(archive_root: Path) -> dict:
    path = _index_path(archive_root)
    if not path.exists():
        return {"format_version": FORMAT_VERSION, "epochs": []}
    return json.loads(path.read_text(encoding="utf-8"))


FRAME_FIELDS = tuple(SurveyFrame.__dataclass_fields__)


def archived_frames(archive: Path) -> list[SurveyFrame]:
    """Frames already stored in an epoch archive, addressed inside it."""
    frames = []
    for entry in read_archive_json(archive).get("frames", []):
        values = {key: entry.get(key) for key in FRAME_FIELDS}
        values["source"] = member_path(Path(archive), entry["member"])
        frames.append(SurveyFrame(**values))
    return frames


def plan_epochs(frames: list[SurveyFrame], archive_root: Path, gap_minutes: float = 20.0) -> list[dict]:
    """Assign each observing night an epoch id; existing ids are kept stable.

    When a night gains frames, frames already archived for it are carried over
    from the existing tarball, so rebuilding never depends on originals that
    may have been deleted since.
    """
    existing = {epoch["night"]: epoch for epoch in load_index(archive_root).get("epochs", [])}
    by_night: dict[str, list[SurveyFrame]] = defaultdict(list)
    for frame in frames:
        by_night[frame.night or "unknown"].append(frame)
    for night, epoch in existing.items():
        archive = epoch_archive(archive_root, epoch)
        if night not in by_night or not archive.exists():
            continue
        scanned = {frame.sha256 for frame in by_night[night]}
        if any(item["sha256"] not in scanned for item in epoch.get("frames", [])):
            by_night[night].extend(f for f in archived_frames(archive) if f.sha256 not in scanned)
    next_number = max((int(epoch["id"][1:]) for epoch in existing.values()), default=0) + 1
    plan = []
    for night in sorted(by_night):
        if night in existing:
            epoch_id = existing[night]["id"]
        else:
            epoch_id = f"e{next_number:03d}"
            next_number += 1
        visits = group_visits(by_night[night], gap_minutes)
        archived = {item["sha256"] for item in existing.get(night, {}).get("frames", [])}
        new = [f for f in by_night[night] if f.sha256 not in archived]
        plan.append({"id": epoch_id, "night": night, "frames": sorted(by_night[night], key=lambda f: f.jd or 0),
                     "visits": visits, "new_frames": len(new),
                     "archive": str(Path(archive_root) / "epochs" / f"{epoch_id}_{night}.tar")})
    return sorted(plan, key=lambda item: item["id"])


def _compressed_frame(path: Path) -> bytes:
    """Lossless tile compression that preserves the stored integers and header."""
    if is_archive_member(path):
        return read_member_bytes(path)  # already compressed in an earlier archive
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, memmap=False) as hdul:
            image = next(h for h in hdul if h.data is not None and np.asarray(h.data).ndim == 2)
            # Physical values: 16-bit cameras store unsigned data as int16 +
            # BZERO 32768. Compressing the unsigned array lets astropy write
            # its own scaling, so the stored integers survive exactly.
            data = np.asarray(image.data)
            header = image.header.copy()
    kwargs = dict(COMPRESSION) if np.issubdtype(data.dtype, np.integer) else {"compression_type": "RICE_1", "quantize_level": 0}
    for key in ("SIMPLE", "EXTEND", "XTENSION", "PCOUNT", "GCOUNT", "BZERO", "BSCALE", "BITPIX"):
        header.remove(key, ignore_missing=True)
    compressed = fits.CompImageHDU(data, header, **kwargs)
    buffer = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), compressed]).writeto(buffer, output_verify="silentfix")
    return buffer.getvalue()


def _physical(path_or_bytes) -> np.ndarray:
    if not isinstance(path_or_bytes, bytes) and is_archive_member(path_or_bytes):
        path_or_bytes = read_member_bytes(path_or_bytes)
    source = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(source, memmap=False) as hdul:
            image = next(h for h in hdul if h.data is not None and np.asarray(h.data).ndim == 2)
            return np.asarray(image.data, dtype=np.float64)


def _member_names(frames: list[SurveyFrame]) -> dict[str, str]:
    used, names = set(), {}
    for frame in frames:
        stem = Path(frame.name).stem
        name = f"lights/{stem}.fits.fz"
        if name in used:
            name = f"lights/{stem}_{frame.sha256[:8]}.fits.fz"
        used.add(name)
        names[frame.sha256] = name
    return names


def write_epoch(epoch: dict, survey: str, log: Log = lambda _: None) -> dict:
    """Write and verify one epoch tarball; returns its index entry."""
    archive = Path(epoch["archive"])
    archive.parent.mkdir(parents=True, exist_ok=True)
    frames: list[SurveyFrame] = epoch["frames"]
    members = _member_names(frames)
    visit_of = {f.sha256: index + 1 for index, visit in enumerate(epoch["visits"]) for f in visit}
    entries = [dict(asdict(f), member=members[f.sha256], visit=f"v{visit_of[f.sha256]:02d}") for f in frames]
    manifest = {"format_version": FORMAT_VERSION, "survey": survey, "epoch": epoch["id"], "night": epoch["night"],
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "compression": "HCOMPRESS_1 lossless (hcomp_scale=0), tile-compressed FITS (.fits.fz)",
                "visits": [{"id": f"v{index + 1:02d}", "frames": [members[f.sha256] for f in visit],
                            "start_jd": visit[0].jd, "exposure": visit[0].exposure, "filter": visit[0].filter,
                            "ra_hint": visit[0].ra_hint, "dec_hint": visit[0].dec_hint}
                           for index, visit in enumerate(epoch["visits"])],
                "frames": entries}
    partial = archive.with_name(archive.name + ".partial")
    original_bytes = compressed_bytes = 0
    with tarfile.open(partial, "w:", format=tarfile.PAX_FORMAT) as tar:
        def add(name: str, payload: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(payload), int(time.time())
            tar.addfile(info, io.BytesIO(payload))

        add("epoch.json", json.dumps(manifest, indent=2).encode("utf-8"))
        for index, frame in enumerate(frames, start=1):
            payload = _compressed_frame(frame.source)
            add(members[frame.sha256], payload)
            original_bytes += frame.size
            compressed_bytes += len(payload)
            if index % 10 == 0 or index == len(frames):
                log(f"{epoch['id']}: compressed {index}/{len(frames)} frame(s)")
    # Verify every member against its original before the archive becomes visible.
    failed = None
    with tarfile.open(partial, "r:") as tar:
        for frame in frames:
            stored = tar.extractfile(members[frame.sha256]).read()
            if not np.array_equal(_physical(stored), _physical(frame.source), equal_nan=True):
                failed = frame.name
                break
    if failed:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Verification failed for {failed}; {archive.name} was not written")
    os.replace(partial, archive)
    log(f"{epoch['id']} ({epoch['night']}): {len(frames)} frame(s), {original_bytes / 1e9:.2f} GB -> "
        f"{archive.stat().st_size / 1e9:.2f} GB ({original_bytes / max(compressed_bytes, 1):.2f}x), verified")
    return {"id": epoch["id"], "night": epoch["night"], "archive": archive.name, "frame_count": len(frames),
            "visit_count": len(epoch["visits"]), "original_bytes": original_bytes, "archive_bytes": archive.stat().st_size,
            "frames": [{"name": e["name"], "member": e["member"], "sha256": e["sha256"], "source": e["source"],
                        "visit": e["visit"], "jd": e["jd"], "exposure": e["exposure"], "filter": e["filter"]}
                       for e in entries]}


def archive_epochs(sources: Iterable[Path], archive_root: Path, objects: Iterable[str], *, exclude: Iterable[str] = (),
                   survey: str = "survey", gap_minutes: float = 20.0, write: bool = False,
                   log: Log = print) -> dict:
    """Plan (and with write=True, build) the epoch archives. Originals are never touched."""
    archive_root = Path(archive_root)
    frames, notes = scan_sources(sources, objects, exclude=exclude, log=log)
    plan = plan_epochs(frames, archive_root, gap_minutes)
    for note in notes:
        log(f"note: {note}")
    for epoch in plan:
        settings = sorted({(f.filter, f.exposure, f.gain, f.offset) for f in epoch["frames"]}, key=str)
        log(f"{epoch['id']} night {epoch['night']}: {len(epoch['frames'])} frame(s) in {len(epoch['visits'])} visit(s), "
            f"{sum(f.size for f in epoch['frames']) / 1e9:.2f} GB; settings {settings}; "
            f"{'up to date' if not epoch['new_frames'] else str(epoch['new_frames']) + ' new'}")
    if not write:
        log("Dry run: nothing written. Add --write to build the archives.")
        return {"written": False, "epochs": [{k: v for k, v in e.items() if k not in ("frames", "visits")} for e in plan]}
    index = load_index(archive_root)
    entries = {epoch["night"]: epoch for epoch in index.get("epochs", [])}
    for epoch in plan:
        if not epoch["new_frames"] and Path(epoch["archive"]).exists():
            continue
        if epoch["id"] in {entry["id"] for night, entry in entries.items() if night != epoch["night"]}:
            raise ValueError(f"epoch id {epoch['id']} is already used by another night in {_index_path(archive_root)}")
        entries[epoch["night"]] = write_epoch(epoch, survey, log)
        index = {"format_version": FORMAT_VERSION, "survey": survey,
                 "epochs": sorted(entries.values(), key=lambda item: item["id"])}
        path = _index_path(archive_root)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(index, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    total_in = sum(e["original_bytes"] for e in entries.values())
    total_out = sum(e["archive_bytes"] for e in entries.values())
    log(f"Archive complete: {len(entries)} epoch(s), {total_in / 1e9:.2f} GB of originals in {total_out / 1e9:.2f} GB. "
        "Originals were not modified or deleted; remove them yourself once you are satisfied.")
    return {"written": True, "index": str(_index_path(archive_root)), "epochs": list(entries.values())}


def archive_frames(archive_root: Path) -> list[str]:
    """All frame addresses (``archive::member``) recorded in the epoch index."""
    paths = []
    for epoch in load_index(archive_root).get("epochs", []):
        archive = epoch_archive(archive_root, epoch)
        paths.extend(member_path(archive, frame["member"]) for frame in epoch["frames"])
    return paths
