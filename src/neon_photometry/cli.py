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
    run_parser.add_argument("--verbose", action="store_true", help="Log per-frame calibration, alignment and plate-solver detail")

    survey_parser = subparsers.add_parser('survey', help='Process closed survey visits or monitor a local FITS directory')
    survey_parser.add_argument('config', type=Path, help='Survey settings JSON with explicit prior reference paths')
    survey_parser.add_argument('--watch', action='store_true', help='Keep monitoring until Ctrl+C; leave this process running overnight')

    init_parser = subparsers.add_parser("survey-init", help="Create or update an epoch survey (survey.json)")
    init_parser.add_argument("root", type=Path, help="Survey directory (archive, products, tables)")
    init_parser.add_argument("--name")
    init_parser.add_argument("--object", action="append", dest="objects", help="OBJECT name to collect (repeatable)")
    init_parser.add_argument("--source", action="append", dest="sources", help="Folder searched for frames (repeatable)")
    init_parser.add_argument("--exclude", action="append", help="Regex of paths to skip (repeatable)")
    init_parser.add_argument("--darks", action="append", help="Dark frame folder or file (repeatable)")
    init_parser.add_argument("--flats", action="append", help="Flat frame folder or file (repeatable)")
    init_parser.add_argument("--dark-flats", action="append", help="Dark-flat folder or file (repeatable)")

    archive_parser = subparsers.add_parser("survey-archive", help="Pack survey frames into per-night epoch tarballs (lossless)")
    archive_parser.add_argument("root", type=Path)
    archive_parser.add_argument("--write", action="store_true", help="Build the archives; without it, only report the plan")

    survey_run_parser = subparsers.add_parser("survey-run", help="Calibrate, subtract and search every unprocessed visit")
    survey_run_parser.add_argument("root", type=Path)
    survey_run_parser.add_argument("--epochs", help="Comma-separated epoch ids (default: all)")
    survey_run_parser.add_argument("--rebuild-reference", action="store_true")
    survey_run_parser.add_argument("--reprocess", action="store_true", help="Redo visits that are already processed")
    survey_run_parser.add_argument("--pack", action="store_true", help="Pack finished epochs' products into images.tar")
    survey_run_parser.add_argument("--inject", type=int, help="Fake sources per visit for completeness tests")
    survey_run_parser.add_argument("--verbose", action="store_true")

    watch_parser = subparsers.add_parser("survey-watch", help="Process each visit as it closes and alert on candidates")
    watch_parser.add_argument("root", type=Path)
    watch_parser.add_argument("--poll", type=float, default=30.0, help="Seconds between scans")
    watch_parser.add_argument("--quiet-minutes", type=float, default=4.0, help="Close a short visit after this long without frames")
    watch_parser.add_argument("--verbose", action="store_true")

    status_parser = subparsers.add_parser("survey-status", help="Summarise an epoch survey")
    status_parser.add_argument("root", type=Path)

    period_parser = subparsers.add_parser(
        "period", help="Period search on a photometry CSV (superhumps: night trends fitted, errors, aliases, maxima)")
    period_parser.add_argument("csv", type=Path, help="A target's photometry.csv")
    period_parser.add_argument("--check", action="append", type=Path, dest="check_csvs",
                               help="Check-star photometry.csv (repeatable; default: the run's other targets)")
    period_parser.add_argument("--flux", default="auto", choices=["auto", "psf", "aperture"])
    period_parser.add_argument("--filter", dest="filter_name")
    period_parser.add_argument("--fmin", type=float, help="Minimum frequency [cycles/day] (default 2)")
    period_parser.add_argument("--fmax", type=float, help="Maximum frequency [cycles/day] (default 40)")
    period_parser.add_argument("--harmonics", type=int, help="Fourier harmonics of the profile (default 2)")
    period_parser.add_argument("--detrend", choices=["nightly", "nightly_linear", "nightly_offset", "none"])
    period_parser.add_argument("--all-nights", action="store_true", help="Keep nights too noisy to detect the signal")
    period_parser.add_argument("--decorrelate", action="store_true",
                               help="Fit seeing, sky and detector position alongside the trend")
    period_parser.add_argument("--keep-flagged", action="store_true",
                               help="Keep frames flagged cloud / patchy cloud / low altitude by the photometry")
    period_parser.add_argument("--max-airmass", type=float, help="Leave out frames above this airmass")

    transit_parser = subparsers.add_parser(
        "transit", help="Fit an exoplanet transit: depth, Rp/R*, mid-transit time and duration with errors")
    transit_parser.add_argument("csv", type=Path, help="The target's photometry.csv")
    transit_parser.add_argument("--planet", help="Look the ephemeris up in the NASA Exoplanet Archive (e.g. 'HAT-P-32 b')")
    transit_parser.add_argument("--period", type=float, help="Orbital period [days]")
    transit_parser.add_argument("--t0", type=float, help="Reference mid-transit time [BJD_TDB]")
    transit_parser.add_argument("--t14", type=float, dest="t14_hours", help="Transit duration [hours] (start value)")
    transit_parser.add_argument("--depth", type=float, dest="expected_depth_ppt", help="Expected depth [ppt]")
    transit_parser.add_argument("--a-rs", type=float, dest="a_rs", help="a/R*; with --b the shape is fixed")
    transit_parser.add_argument("--b", type=float, dest="impact", help="Impact parameter")
    transit_parser.add_argument("--rstar", type=float, dest="stellar_radius", help="Stellar radius [R_sun], for Rp")
    transit_parser.add_argument("--u1", type=float, help="Quadratic limb darkening u1 (default by filter)")
    transit_parser.add_argument("--u2", type=float, help="Quadratic limb darkening u2")
    transit_parser.add_argument("--baseline", default="auto", choices=["auto", "0", "1", "2"])
    transit_parser.add_argument("--airmass", default="auto", choices=["auto", "on", "off"])
    transit_parser.add_argument("--flux", default="auto", choices=["auto", "psf", "aperture"])
    transit_parser.add_argument("--filter", dest="filter_name")
    transit_parser.add_argument("--check", action="append", type=Path, dest="check_csvs",
                                help="Check-star photometry.csv (repeatable; default: the run's other targets)")
    transit_parser.add_argument("--decorrelate", action="store_true", help="Fit seeing, sky and position too")
    transit_parser.add_argument("--keep-flagged", action="store_true", help="Keep cloudy / low-altitude frames")
    transit_parser.add_argument("--obscode", help="AAVSO observer code for the AAVSO submission file")
    transit_parser.add_argument("--aavso-filter", dest="aavso_filter",
                                help="AAVSO filter code (default: TR/TG/TB for RGB imaging filters, CV for L)")
    transit_parser.add_argument("--ccd", action="store_true",
                                help="The camera is a CCD (default CMOS: noted in the AAVSO file as the AAVSO guide asks)")
    transit_parser.add_argument("--package", choices=["aavso", "varastro", "both"],
                                help="Also write a submission package folder: the files and form values a database's "
                                     "upload form asks for (AAVSO: report, field image, light curve)")
    transit_parser.add_argument("--comparison", action="append", dest="comparisons", metavar="LABEL,X,Y",
                                help="Comparison star to mark on the package's field image (repeatable; default: the "
                                     "positions the photometry run saved)")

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
        value["verbose"] = bool(value.get("verbose") or args.verbose)
        print(json.dumps(run_pipeline(PipelineConfig.from_dict(value)), indent=2))
    elif args.command == 'survey':
        from .survey import run_survey
        from .survey_watch import SurveyWatcher
        def submit(config, runner, label):
            print(label, flush=True)
            result = runner(config, lambda message: print(message, flush=True), lambda _: None)
            print(json.dumps(result, indent=2), flush=True)
            return True
        watcher = SurveyWatcher(submit, run_survey, config_path=args.config.with_name(args.config.stem + '.watch.json'))
        watcher.configure(json.loads(args.config.read_text(encoding='utf-8')))
        watcher.start(once=not args.watch)
        try:
            while watcher.thread is not None and watcher.thread.is_alive():
                watcher.thread.join(timeout=1)
        except KeyboardInterrupt:
            watcher.stop()
        print(watcher.snapshot()['message'], flush=True)
    elif args.command == "survey-init":
        from .epoch_survey import init_survey
        calibration = None
        if args.darks or args.flats or args.dark_flats:
            calibration = {"darks": args.darks or [], "flats": args.flats or [], "dark_flats": args.dark_flats or []}
        print(json.dumps(init_survey(args.root, name=args.name, objects=args.objects, sources=args.sources,
                                     exclude=args.exclude, calibration=calibration), indent=2))
    elif args.command == "survey-archive":
        from .epoch_survey import load_config, native_path
        from .survey_archive import archive_epochs
        config = load_config(args.root)
        archive_epochs([native_path(s) for s in config["sources"]], native_path(args.root), config["objects"],
                       exclude=config["exclude"], survey=config["name"], gap_minutes=config["visit_gap_minutes"],
                       write=args.write)
    elif args.command == "survey-run":
        from .epoch_search import run_survey
        epochs = [e.strip() for e in args.epochs.split(",")] if args.epochs else None
        result = run_survey(args.root, epochs=epochs, rebuild_reference=args.rebuild_reference, reprocess=args.reprocess,
                            pack=args.pack, injections=args.inject, verbose=args.verbose,
                            log=lambda message: print(message, flush=True))
        print(json.dumps(result, indent=2, default=str))
    elif args.command == "survey-watch":
        from .epoch_search import watch_survey
        try:
            watch_survey(args.root, poll_seconds=args.poll, quiet_minutes=args.quiet_minutes, verbose=args.verbose,
                         log=lambda message: print(message, flush=True))
        except KeyboardInterrupt:
            print("Survey watch stopped.", flush=True)
    elif args.command == "survey-status":
        from .epoch_search import status
        from .epoch_survey import Survey
        print(json.dumps(status(Survey(args.root)), indent=2, default=str))
    elif args.command == "period":
        from .periods import period_search_options, write_period_search_product
        options = period_search_options({
            "csv": str(args.csv), "check_csvs": [str(p) for p in args.check_csvs] if args.check_csvs else None,
            "flux_method": args.flux, "filter_name": args.filter_name, "f_min": args.fmin, "f_max": args.fmax,
            "harmonics": args.harmonics, "detrend": args.detrend,
            "night_selection": "all" if args.all_nights else "auto",
            "decorrelate": ["fwhm", "sky", "shift_x", "shift_y"] if args.decorrelate else [],
            "exclude_flags": [] if args.keep_flagged else None, "max_airmass": args.max_airmass,
        })
        result = write_period_search_product(args.csv, **options)
        best = result["best"]
        print(f"P = {best['period_d']:.5f} ± {best['period_err_d']:.5f} d ({best['period_min']:.2f} ± "
              f"{best['period_err_min']:.2f} min), f = {best['frequency_c_per_d']:.4f} ± {best['frequency_err']:.4f} c/d, "
              f"full amplitude {best['full_amplitude_mag']:.3f} ± {best['full_amplitude_err']:.3f} mag")
        for line in result["verdict"]:
            print(f"  - {line}")
        print(f"Figure: {result['plot']}\nSummary: {result['json']}")
    elif args.command == "transit":
        from .transits import lookup_planet, transit_options, write_transit_product
        body = {key: getattr(args, key) for key in ("period", "t0", "t14_hours", "expected_depth_ppt", "a_rs", "impact",
                                                     "stellar_radius", "u1", "u2", "baseline", "airmass", "filter_name")}
        if args.planet:
            catalogue = lookup_planet(args.planet)
            print(f"{catalogue['planet']}: P {catalogue['period']} d, T0 {catalogue['t0']}, T14 {catalogue['t14_hours']} h "
                  f"({catalogue['source']})")
            for key in ("period", "t0", "t14_hours", "expected_depth_ppt", "a_rs", "impact", "stellar_radius",
                        "period_err", "t0_err"):
                if body.get(key) is None:
                    body[key] = catalogue.get(key)
            body["planet"] = catalogue["planet"]
        body.update({"csv": str(args.csv), "flux_method": args.flux,
                     "check_csvs": [str(p) for p in args.check_csvs] if args.check_csvs else None,
                     "decorrelate": ["fwhm", "sky", "shift_x", "shift_y"] if args.decorrelate else [],
                     "exclude_flags": [] if args.keep_flagged else None,
                     "obscode": args.obscode, "aavso_filter": args.aavso_filter, "cmos": not args.ccd})
        packages = []
        if args.package:
            from .submission_package import write_submission_package
            built = write_submission_package(args.csv, database=args.package, comparisons="\n".join(args.comparisons or []),
                                             **transit_options(body))
            result, packages = built["fit"], built["packages"]
        else:
            result = write_transit_product(args.csv, **transit_options(body))
        for line in result["verdict"]:
            print(f"  - {line}")
        print(f"Figure: {result['plot']}\nSummary: {result['json']}")
        submission = result["submission"]
        print(f"\nSubmission: {submission['status_text']}")
        for label, items in (("Fix", submission["blockers"]), ("Review", submission["review"]),
                             ("Check yourself", submission["manual"])):
            for item in items:
                print(f"  {label}: {item}")
        for name, path in submission["files"].items():
            print(f"  {name} file: {path}")
        print(f"  Report: {submission['report']} (nothing has been uploaded)")
        for package in packages:
            print(f"\n{package['title']} package: {package['folder']}")
            for problem in package["problems"]:
                print(f"  Fix: {problem}")
            for item in package["files"]:
                print(f"  {item['role']}: {item['name']} ({item['bytes'] / 1e6:.2f} MB)")
    elif args.command == "demo":
        print(json.dumps(create_demo_dataset(args.root), indent=2))
    elif args.command == "sample":
        if args.preset == "all":
            print(json.dumps(create_sample_suite(args.root), indent=2))
        else:
            print(json.dumps(create_sample_dataset(args.root, args.preset), indent=2))


if __name__ == "__main__":
    main()
