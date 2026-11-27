#!/usr/bin/env python3
"""Pack a folder of raw FITS frames (lights, darks, flats...) into one verified tarball.

    python scripts/tar_lights.py "D:\\ASTRO\\Astrophotography\\MGAB-V233\\Lights"
    python scripts/tar_lights.py Lights --compression gz --out E:\\archive\\MGAB_lights.tar.gz
    python scripts/tar_lights.py Lights_night1 Lights_night2        (one tarball per folder)
    python scripts/tar_lights.py --verify Lights.tar.zst            (check an existing tarball)

Default: Zstandard (.tar.zst, level 10) when available, else gzip. Every FITS
file under the folder is stored with its path below the folder's name, a
manifest with each file's SHA-256 is added, and the finished tarball is read
back and checked before it gets its final name. The original files are never
changed or deleted: delete them yourself once you are happy with the tarball.

The workstation reads these tarballs directly: point "FITS root directory" at
the folder that holds them.

Zstandard needs Python 3.14+, the "zstandard" package (python -m pip install
zstandard) or the zstd command-line tool. Only the standard library is needed
otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neon_photometry.archives import COMPRESSIONS, create_archive, verify_archive, zstd_backend  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="folder(s) of FITS frames, or tarball(s) with --verify")
    parser.add_argument("--out", type=Path, help="tarball path (one folder only); default: next to the folder")
    parser.add_argument("--compression", choices=["auto", *COMPRESSIONS], default="auto",
                        help="zst (fast, ~1.7x on 16-bit frames), gz, xz (smallest, very slow) or none; "
                             "auto = zst when available")
    parser.add_argument("--level", type=int, help="compression level (zst 1-22, default 10; gz/xz 1-9, default 6)")
    parser.add_argument("--no-verify", action="store_true", help="skip reading the tarball back to check it")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing tarball")
    parser.add_argument("--verify", action="store_true", help="only verify existing tarball(s) against their manifest")
    args = parser.parse_args(argv)
    if args.verify:
        for path in args.paths:
            verify_archive(path)
        return 0
    if args.out and len(args.paths) > 1:
        parser.error("--out works with a single folder")
    if args.compression == "auto" and not zstd_backend():
        print("Zstandard is not available in this Python; using gzip (python -m pip install zstandard for .tar.zst).")
    total_in = total_out = 0
    for folder in args.paths:
        result = create_archive(folder, args.out, args.compression, args.level, verify=not args.no_verify,
                                overwrite=args.overwrite)
        total_in += result["original_bytes"]
        total_out += result["archive_bytes"]
    if len(args.paths) > 1:
        print(f"All folders: {total_in / 1e9:.2f} GB -> {total_out / 1e9:.2f} GB "
              f"({total_in / max(total_out, 1):.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
