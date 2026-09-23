from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo import SAMPLE_PRESETS, create_demo_dataset, create_sample_dataset, create_sample_suite
from .fitsio import discover_fits
from .models import PipelineConfig
from .pipeline import run_pipeline
from .server import serve


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neon-astro")
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Start the local workstation")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--no-browser", action="store_true")

    scan_parser = subparsers.add_parser("scan", help="List FITS files under a directory")
    scan_parser.add_argument("root", type=Path)

    run_parser = subparsers.add_parser("run", help="Run a JSON-configured pipeline")
    run_parser.add_argument("config", type=Path)

    demo_parser = subparsers.add_parser("demo", help="Create a synthetic FITS observing run")
    demo_parser.add_argument("--root", type=Path, default=Path("demo_observing_run"))

    sample_parser = subparsers.add_parser("sample", help="Create preset-specific sample FITS runs")
    sample_parser.add_argument("--root", type=Path, default=Path("sample_observing_runs"))
    sample_parser.add_argument(
        "--preset",
        choices=["all", *sorted(SAMPLE_PRESETS)],
        default="all",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command in (None, "serve"):
        serve(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8765),
            open_browser=not getattr(args, "no_browser", False),
        )
    elif args.command == "scan":
        print(json.dumps([item.to_dict() for item in discover_fits(args.root)], indent=2))
    elif args.command == "run":
        value = json.loads(args.config.read_text(encoding="utf-8"))
        print(json.dumps(run_pipeline(PipelineConfig.from_dict(value)), indent=2))
    elif args.command == "demo":
        print(json.dumps(create_demo_dataset(args.root), indent=2))
    elif args.command == "sample":
        if args.preset == "all":
            print(json.dumps(create_sample_suite(args.root), indent=2))
        else:
            print(json.dumps(create_sample_dataset(args.root, args.preset), indent=2))


if __name__ == "__main__":
    main()
