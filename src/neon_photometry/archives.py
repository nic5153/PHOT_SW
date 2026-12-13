"""Tarballs of raw frames: create them, read their headers, and extract frames for processing.

Raw lights (or darks, flats...) can be kept as one compressed tarball per
folder to save disk space. The workstation reads the FITS headers straight
from the tarball when it scans an input folder, extracts the frames a run
needs into the output folder, and deletes those copies when the run ends. The
tarball itself is never modified, so nothing needs re-tarring.

A frame inside a tarball is addressed as ``<archive>::<member>``. A frame in
an uncompressed tarball (.tar) can also be read in place, without extracting
it (calibration inspection does this).

Compression ("zst" is the default when available): on 16-bit camera frames
zstd level 10 gave 1.74x at ~100 MB/s, gzip 1.60x at 8 MB/s and xz 1.90x at
2 MB/s. Zstandard support comes from Python 3.14's compression.zstd, the
``zstandard`` package, or the ``zstd`` command-line tool, in that order.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import json
import lzma
import os
import shutil
import subprocess
import tarfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

# Standard library only at import time (astropy is loaded to parse headers), so
# scripts/tar_lights.py runs on a plain Python.
FITS_SUFFIXES = {".fits", ".fit", ".fts"}
MEMBER_SEPARATOR = "::"
MANIFEST_NAME = "NEON_ARCHIVE.json"
# Longest suffixes first, so ".tar.zst" is not taken for ".tar".
ARCHIVE_SUFFIXES = ((".tar.zst", "zst"), (".tzst", "zst"), (".tar.gz", "gz"), (".tgz", "gz"),
                    (".tar.xz", "xz"), (".txz", "xz"), (".tar.bz2", "bz2"), (".tbz2", "bz2"), (".tar", "none"))
COMPRESSIONS = {"zst": ".tar.zst", "gz": ".tar.gz", "xz": ".tar.xz", "none": ".tar"}
DEFAULT_LEVELS = {"zst": 10, "gz": 6, "xz": 6}
RAW_EXTRACTION_DIR = "raw_extracted"
ZSTD_HELP = ("Zstandard (.tar.zst) support is missing in this Python. Install it with "
             "\"python -m pip install zstandard\" in the environment that runs the workstation "
             "(or install the zstd command-line tool), or use --compression gz.")
Log = Callable[[str], None]


def archive_compression(path: object) -> str | None:
    """Compression of a tarball from its name ("zst", "gz", "xz", "bz2", "none"), or None if not a tarball."""
    name = str(path).lower()
    for suffix, kind in ARCHIVE_SUFFIXES:
        if name.endswith(suffix):
            return kind
    return None


def is_archive(path: object) -> bool:
    return archive_compression(path) is not None and not str(path).endswith(".partial")


def is_member_path(path: object) -> bool:
    text = str(path)
    return MEMBER_SEPARATOR in text and is_archive(text.split(MEMBER_SEPARATOR, 1)[0])


def split_member(path: object) -> tuple[Path, str]:
    archive, member = str(path).split(MEMBER_SEPARATOR, 1)
    # Path() on Windows turns the member's "/" into "\"; tar names always use "/".
    return Path(archive), member.replace("\\", "/")


def member_path(archive: Path, member: str) -> str:
    return f"{archive}{MEMBER_SEPARATOR}{member}"


def normalized_member_path(path: object) -> str:
    archive, member = split_member(path)
    return member_path(Path(os.path.abspath(archive)), member)


# --- Zstandard -----------------------------------------------------------------

def zstd_backend() -> str | None:
    """Which Zstandard implementation is available: "stdlib", "zstandard", "cli" or None."""
    try:
        from compression import zstd  # noqa: F401  (Python 3.14+)
        return "stdlib"
    except ImportError:
        pass
    try:
        import zstandard  # noqa: F401
        return "zstandard"
    except ImportError:
        pass
    return "cli" if shutil.which("zstd") else None


def default_compression() -> str:
    return "zst" if zstd_backend() else "gz"


@contextmanager
def _read_stream(archive: Path, kind: str | None = None) -> Iterator[io.RawIOBase]:
    """Decompressed byte stream of a tarball (compression from its name unless given)."""
    kind = kind or archive_compression(archive)
    if kind == "none":
        with open(archive, "rb") as stream:
            yield stream
    elif kind == "gz":
        with gzip.open(archive, "rb") as stream:
            yield stream
    elif kind == "xz":
        with lzma.open(archive, "rb") as stream:
            yield stream
    elif kind == "bz2":
        with bz2.open(archive, "rb") as stream:
            yield stream
    elif kind == "zst":
        backend = zstd_backend()
        if backend == "stdlib":
            from compression import zstd
            with zstd.open(archive, "rb") as stream:
                yield stream
        elif backend == "zstandard":
            import zstandard
            with open(archive, "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                yield stream
        elif backend == "cli":
            process = subprocess.Popen([shutil.which("zstd"), "-dcq", str(archive)], stdout=subprocess.PIPE)
            try:
                yield process.stdout
            finally:
                process.stdout.close()
                process.wait()
        else:
            raise RuntimeError(ZSTD_HELP)
    else:
        raise ValueError(f"{archive} is not a tarball (.tar, .tar.zst, .tar.gz, .tar.xz or .tar.bz2)")


@contextmanager
def _write_stream(path: Path, kind: str, level: int | None) -> Iterator[io.RawIOBase]:
    level = DEFAULT_LEVELS.get(kind) if level is None else int(level)
    if kind == "none":
        with open(path, "wb") as stream:
            yield stream
    elif kind == "gz":
        with gzip.open(path, "wb", compresslevel=level) as stream:
            yield stream
    elif kind == "xz":
        with lzma.open(path, "wb", preset=level) as stream:
            yield stream
    elif kind == "zst":
        backend = zstd_backend()
        if backend == "stdlib":
            from compression import zstd
            with zstd.open(path, "wb", level=level) as stream:
                yield stream
        elif backend == "zstandard":
            import zstandard
            with open(path, "wb") as raw:
                compressor = zstandard.ZstdCompressor(level=level, threads=-1)
                with compressor.stream_writer(raw, closefd=False) as stream:
                    yield stream
        elif backend == "cli":
            process = subprocess.Popen([shutil.which("zstd"), f"-{level}", "-T0", "-q", "-f", "-o", str(path)],
                                       stdin=subprocess.PIPE)
            try:
                yield process.stdin
            finally:
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f"zstd exited with code {process.returncode} writing {path}")
        else:
            raise RuntimeError(ZSTD_HELP)
    else:
        raise ValueError(f"Unsupported compression: {kind} (use zst, gz, xz or none)")


def iter_members(archive: Path, kind: str | None = None) -> Iterator[tuple[tarfile.TarFile, tarfile.TarInfo]]:
    """Members of a tarball in one sequential pass (works for every compression, including zstd streams)."""
    with _read_stream(Path(archive), kind) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        for info in tar:
            yield tar, info


def _safe_name(name: str) -> PurePosixPath | None:
    """A member name that stays inside the extraction folder, or None."""
    path = PurePosixPath(name.replace("\\", "/"))
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
        return None
    return path


def _is_fits(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in FITS_SUFFIXES


# --- creating ------------------------------------------------------------------

class _HashingReader:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def _fits_files(directory: Path) -> list[Path]:
    return sorted((path for path in directory.rglob("*")
                   if path.is_file() and not path.is_symlink() and path.suffix.lower() in FITS_SUFFIXES),
                  key=lambda path: path.relative_to(directory).as_posix().casefold())


def create_archive(
    directory: Path,
    output: Path | None = None,
    compression: str = "auto",
    level: int | None = None,
    verify: bool = True,
    overwrite: bool = False,
    log: Log = print,
) -> dict[str, object]:
    """Pack every FITS file under ``directory`` into one tarball, verified, without touching the originals.

    Members keep their paths below the folder's own name ("Lights/L/x.fits"),
    so folder names still classify the frames. A manifest member records each
    file's size and SHA-256; with ``verify`` the finished tarball is read back
    and every file's checksum compared before it is given its final name.
    """
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a folder: {directory}")
    kind = default_compression() if compression == "auto" else compression
    if kind not in COMPRESSIONS:
        raise ValueError(f"Unsupported compression: {compression} (use zst, gz, xz, none or auto)")
    if kind == "zst" and not zstd_backend():
        raise RuntimeError(ZSTD_HELP)
    files = _fits_files(directory)
    if not files:
        raise ValueError(f"No FITS files (.fits, .fit, .fts) under {directory}")
    output = Path(output) if output else directory.parent / f"{directory.name}{COMPRESSIONS[kind]}"
    if archive_compression(output) != kind:
        raise ValueError(f"{output.name} does not end in {COMPRESSIONS[kind]} for {kind} compression")
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; choose another name or pass overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    entries, original = [], 0
    started = time.monotonic()
    log(f"Packing {len(files)} FITS file(s) from {directory} into {output.name} ({kind})")
    try:
        with _write_stream(partial, kind, level) as stream, \
                tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for index, path in enumerate(files, start=1):
                name = f"{directory.name}/{path.relative_to(directory).as_posix()}"
                info = tar.gettarinfo(str(path), arcname=name)
                with open(path, "rb") as source:
                    reader = _HashingReader(source)
                    tar.addfile(info, reader)
                entries.append({"name": name, "size": info.size, "sha256": reader.digest.hexdigest()})
                original += info.size
                if index % 25 == 0 or index == len(files):
                    log(f"  {index}/{len(files)} file(s), {original / 1e9:.2f} GB read")
            manifest = {"format": "neon raw-frame tarball", "version": 1, "source": str(directory),
                        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "compression": kind, "level": DEFAULT_LEVELS.get(kind) if level is None else level,
                        "files": entries}
            payload = json.dumps(manifest, indent=1).encode("utf-8")
            info = tarfile.TarInfo(MANIFEST_NAME)
            info.size, info.mtime = len(payload), int(time.time())
            tar.addfile(info, io.BytesIO(payload))
        if verify:
            verify_archive(partial, entries, log, kind=kind)
        os.replace(partial, output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    size = output.stat().st_size
    seconds = time.monotonic() - started
    log(f"Wrote {output} : {original / 1e9:.2f} GB -> {size / 1e9:.2f} GB ({original / max(size, 1):.2f}x) "
        f"in {seconds:.0f} s{', verified' if verify else ''}. The original files were not changed or deleted.")
    return {"archive": str(output), "files": len(entries), "original_bytes": original, "archive_bytes": size,
            "ratio": original / max(size, 1), "compression": kind, "verified": bool(verify), "seconds": seconds}


def verify_archive(archive: Path, expected: list[dict] | None = None, log: Log = print,
                   kind: str | None = None) -> dict[str, object]:
    """Read a tarball back and compare every file's SHA-256 with the manifest (or ``expected``)."""
    found: dict[str, str] = {}
    manifest = None
    for tar, info in iter_members(Path(archive), kind):
        if not info.isfile():
            continue
        stream = tar.extractfile(info)
        if info.name == MANIFEST_NAME:
            manifest = json.loads(stream.read().decode("utf-8"))
            continue
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        found[info.name] = digest.hexdigest()
    entries = expected if expected is not None else (manifest or {}).get("files")
    if entries is None:
        raise ValueError(f"{Path(archive).name} has no {MANIFEST_NAME}; it was not made by this tool")
    bad = [entry["name"] for entry in entries if found.get(entry["name"]) != entry["sha256"]]
    if bad:
        raise ValueError(f"Verification failed for {len(bad)} file(s), e.g. {bad[0]}")
    log(f"Verified {len(entries)} file(s) in {Path(archive).name.removesuffix('.partial')}")
    return {"files": len(entries), "verified": True}


# --- reading -------------------------------------------------------------------

def _read_header(stream):
    """FITS header of the first image HDU from the start of a stream (reads only header blocks)."""
    from astropy.io import fits

    def one_header() -> fits.Header | None:
        blocks = []
        while True:
            block = stream.read(2880)
            if len(block) < 2880:
                return None
            blocks.append(block)
            cards = [block[index:index + 80] for index in range(0, 2880, 80)]
            if any(card[:8] == b"END     " for card in cards):
                return fits.Header.fromstring(b"".join(blocks).decode("ascii", errors="replace"))
            if len(blocks) > 200:
                return None

    primary = one_header()
    if primary is None:
        return None
    if int(primary.get("NAXIS", 0)) == 2:
        return primary
    if int(primary.get("NAXIS", 0)) == 0 and primary.get("EXTEND"):
        extension = one_header()
        if extension is not None:
            merged = primary.copy()
            merged.extend(extension, update=True)
            return merged
    return primary


def archive_frame_headers(archive: Path) -> list[tuple[str, object]]:
    """(member name, FITS header) of every FITS member, in one pass without extracting any pixels to disk."""
    headers = []
    for tar, info in iter_members(Path(archive)):
        if info.isfile() and _is_fits(info.name) and _safe_name(info.name) is not None:
            try:
                headers.append((info.name, _read_header(tar.extractfile(info))))
            except (OSError, ValueError):
                headers.append((info.name, None))
    return headers


def extract_members(archive: Path, members: Iterable[str] | None, destination: Path,
                    log: Log = lambda _: None) -> dict[str, Path]:
    """Extract members (all FITS members when None) below ``destination``; returns member -> file.

    Names that would leave the folder, links and devices are refused. A file
    already extracted with the right size is reused. The pass stops as soon as
    every requested member has been written.
    """
    archive, destination = Path(archive), Path(destination)
    wanted = None if members is None else {member.replace("\\", "/") for member in members}
    destination.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    for tar, info in iter_members(archive):
        if wanted is not None and info.name not in wanted:
            continue
        if wanted is None and not _is_fits(info.name):
            continue
        safe = _safe_name(info.name)
        if safe is None or not info.isfile():
            log(f"Skipping unsafe or non-file tar member {info.name!r} in {archive.name}")
            continue
        target = destination.joinpath(*safe.parts)
        if not (target.exists() and target.stat().st_size == info.size):
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            with open(partial, "wb") as handle:
                shutil.copyfileobj(tar.extractfile(info), handle, 1 << 20)
            os.replace(partial, target)
        extracted[info.name] = target
        if wanted is not None and len(extracted) == len(wanted):
            break
    if wanted is not None and len(extracted) < len(wanted):
        missing = sorted(wanted - set(extracted))
        raise FileNotFoundError(f"{len(missing)} frame(s) not found in {archive.name}, e.g. {missing[0]}")
    return extracted


def _extraction_folder(root: Path, archive: Path) -> Path:
    tag = hashlib.sha1(os.path.abspath(archive).encode("utf-8")).hexdigest()[:8]
    stem = archive.name
    for suffix, _ in ARCHIVE_SUFFIXES:
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return Path(root) / f"{stem}_{tag}"


@contextmanager
def extracted_inputs(paths: Iterable[object], root: Path, log: Log = print) -> Iterator[dict[str, Path]]:
    """Extract the tarball members among ``paths`` below ``root``; yields normalized member path -> file.

    Everything below ``root`` is deleted afterwards, also after an error, so
    the extracted copies use disk space only while a run needs them; the
    tarballs are never changed.
    """
    groups: dict[Path, set[str]] = defaultdict(set)
    for path in paths:
        if is_member_path(path):
            archive, member = split_member(path)
            groups[Path(os.path.abspath(archive))].add(member)
    root = Path(root)
    mapping: dict[str, Path] = {}
    try:
        for archive, members in sorted(groups.items()):
            started = time.monotonic()
            log(f"Extracting {len(members)} frame(s) from {archive.name} for this run")
            for member, file in extract_members(archive, members, _extraction_folder(root, archive), log).items():
                mapping[member_path(archive, member)] = file
            size = sum(file.stat().st_size for member, file in mapping.items() if member.startswith(str(archive)))
            log(f"Extracted {archive.name}: {size / 1e9:.2f} GB in {time.monotonic() - started:.0f} s")
        yield mapping
    finally:
        if groups and root.exists():
            freed = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
            shutil.rmtree(root, ignore_errors=True)
            log(f"Removed the extracted copies ({freed / 1e9:.2f} GB); the tarball(s) are unchanged")


def resolve(path: object, mapping: dict[str, Path]) -> Path:
    """The extracted file for a tarball member path, or the path itself."""
    if is_member_path(path):
        key = normalized_member_path(path)
        if key in mapping:
            return mapping[key]
    return Path(path)


# --- reading a member in place (uncompressed tarballs) ---------------------------

def is_seekable_member(path: object) -> bool:
    """A member of an uncompressed tarball (``x.tar::member``), which can be read without extracting it."""
    text = str(path)
    return MEMBER_SEPARATOR in text and archive_compression(text.split(MEMBER_SEPARATOR, 1)[0]) == "none"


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
    """The bytes of one member of an uncompressed tarball, read straight from its offset."""
    archive, member = split_member(path)
    location = _member_table(archive).get(member)
    if location is None:
        raise FileNotFoundError(f"{member} is not a file in {archive}")
    offset, size = location
    with archive.open("rb") as stream:
        stream.seek(offset)
        return stream.read(size)


def open_member(path: object):
    """HDUList for a FITS frame in an uncompressed tarball (data loaded in memory)."""
    from astropy.io import fits
    return fits.open(io.BytesIO(read_member_bytes(path)), memmap=False)
