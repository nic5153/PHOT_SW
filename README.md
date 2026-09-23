# NEON Astro Console

NEON Astro Console is a local FITS photometry workstation for dark and flat
calibration, WCS handling, frame alignment, differential aperture photometry,
Gaussian PSF photometry, and diagnostic report generation.

The supported default runtime is pure Python. An optional C++ library can
accelerate calibration and aperture summing later, but it is not required.

## Quick Start

From PowerShell or Command Prompt:

```bat
.\scripts\start.cmd
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) if a browser does not open
automatically. Use **Load Demo Run**, then **Execute Calibration** to exercise the
complete workflow with generated FITS files.

For large observing runs, use a fast local `C:` staging directory while
processing. Set the optional archive destination to the matching run directory
on `D:`. **Sync Output to Archive** incrementally copies changed files back to
`D:` while retaining the local checkpoint; enable automatic sync to run the
same copy after final reviewed stacks or photometry products are written.
Keeping the active checkpoint on `C:` avoids repeatedly reading and writing
large intermediate FITS products through the external drive.

## FITS Workflow

1. Place darks, flats, and lights under one observing-run directory. Nested
   directories such as `Flats/L/` are supported.
2. Open the workstation and enter that directory as the FITS root.
3. Select **Stage & Read FITS**. The application recursively reads FITS files,
   checks common headers, and uses full path hints to classify frames.
4. Choose a science preset: **Exoplanet Transit**, **DSO**, or **Variable Star**.
5. Select **Execute Calibration**. The workstation builds master dark and flat
   frames, calibrates and aligns the lights, locks WCS from a trusted clean
   aligned frame when needed, and writes a median aligned stack.
6. Inspect the aligned-stack preview immediately. The optional RMS scout runs
   in the background and reports progress in the pipeline log. Shift+left-click
   either preview to append science targets and use ordinary left-clicks to
   append comparison stars. Ranked RMS candidates show larger interactive
   rings with hover coordinates after the scout completes.
7. Select **Run Photometry Analysis** to perform aperture and PSF photometry on
   the aligned FITS sequence. Each selected science target receives its own
   differential light curve against the shared comparison ensemble. Exoplanet
   transit and variable-star presets support multi-filter photometry; the
   exported CSV/JSON rows retain each frame's filter name.
   Exoplanet photometry also samples the reviewed RMS image at the locked
   target and comparison-star positions, reporting an RMS evidence level for
   whether the transit target shows excess scatter in the RMS map.

For a deep-sky target, choose the **DSO** preset before calibration. The
calibration pass builds filter-specific master flats when filter flats are
available, retains channel identities through alignment, and uses the same
frame-quality review controls. **Apply Review & Build Color** then writes
reviewed per-channel stacks and an LRGB preview without running the science RMS
scout or any photometry analysis.

Products are written to your selected output directory:

- `master_dark.fits` and `master_flat.fits`
- `calibrated/` and `aligned/` FITS sequences
- `aligned_stack.fits`
- `variability_rms.fits` and annotated preview PNGs for exoplanet and
  variable-star presets
- `photometry.csv` and `photometry.json`
- `light_curve_summary.png`
- `diagnostics/*_diagnostic.png`
- `targets/*/` per-target products when multiple science targets are selected
- `imaging/*_stack.fits` and `imaging/lrgb_preview.png` in DSO mode

Each diagnostic report includes the aligned science frame, aperture overlays,
the target cutout, background model, background-subtracted source, Gaussian PSF
model, residual image, radial profile, and rotated elliptical Gaussian fit
values. The session plot follows the same quality-control style as the earlier
TESS plotting workflow: relative flux, local background, running RMS, relative
magnitude, FWHM, and alignment translation are shown together.

The RMS scout is a conservative candidate finder rather than an automatic
scientific classification. It first detects real stellar sources in the aligned
stack, measures their light curves, normalizes them against the field ensemble,
estimates per-frame FWHM, and checks whether apparent variability correlates
with focus changes. Strong residual peaks can still indicate registration
issues, saturation, or detector artifacts, so ambiguous sources remain visible
as **REVIEW** items with quality flags instead of being labeled clean
variables.

When the aligned stack has celestial WCS, vetted candidates receive RA and DEC
identities. The interface displays those sky coordinates alongside each
candidate while retaining manual pixel selection as a fallback.

The process monitor updates master-frame paths, calibrated and aligned light
counts, WCS lock state, the active pipeline stage, and progress while a job is
running. If a run is interrupted, **Execute Calibration** automatically reuses
checkpointed masters and intermediate lights. When alignment is already
complete, **Resume Products** skips directly to the stack, RMS, preview, and
candidate-vetting stages. **Stop Active Job** requests a graceful stop at the
next checkpoint so the existing products remain available for recovery.
Checkpoint recovery reports quality-scan progress while two bounded workers
measure missing frame metrics. The median stack also chooses a conservative
in-memory row-block size from currently available RAM, capped at 512 MB.

## WCS Solving

Existing celestial WCS headers are preserved automatically. For FITS files
without WCS, the Python workflow invokes a local
[astrometry.net](https://astrometry.net/) `solve-field` executable when one is
available on `PATH`. On Windows it also auto-detects `solve-field` under Debian
WSL. If it is unavailable, processing continues with pixel coordinates and
records that choice in the pipeline log. The staged workflow measures the
initial aligned frames first, rejects flagged WCS candidates, solves a trusted
stellar frame, and propagates only celestial WCS cards across the common
aligned pixel grid. Frame timestamps and exposure metadata are preserved.

## Command Line

```powershell
$env:PYTHONPATH = ".\src"
python -m neon_photometry demo
python -m neon_photometry sample --preset all --root .\sample_observing_runs
python -m neon_photometry scan .\demo_observing_run
python -m neon_photometry serve --no-browser
```

The `sample` command writes preset-specific FITS runs for testing the full
science flows:

- `exoplanet_transit`: 50 R-band lights with a shallow transit plus a curved
  baseline trend for polynomial or SVG/Savitzky-Golay detrended photometry,
  RMS confirmation, DRW overlays, and transit-summary plots.
- `variable_star`: 50 alternating V/R lights with sinusoidal target
  variability for multi-filter differential light curves.
- `dso`: LRGB lights, filter-specific flats, stars, and nebulosity for reviewed
  color stacks and LRGB preview generation.

The UI can run FFT, DFT, or Lomb-Scargle periodograms against the selected
photometry CSV, and can export American Astronomical Society style light-curve
figures as PNG/PDF products with a damped-random-walk model overlay.

Run the baseline integration test:

```bat
.\scripts\run_tests.cmd
```

## WSL And Slurm

For WSL, use the shell launchers:

```bash
./scripts/start_wsl.sh
./scripts/run_tests.sh
```

For batch execution, copy `config/example.pipeline.json`, update the FITS paths
and source positions, then submit the JSON-configured pipeline:

```bash
sbatch scripts/run_pipeline.sbatch /absolute/path/to/pipeline.json
```

The workstation UI also includes a **WSL / Slurm Control Deck**. After scanning
the FITS run and setting the source positions, use **Export Slurm Job** to
generate a WSL-compatible JSON manifest and `sbatch` file in the output
directory. **Submit via WSL** performs the same export and invokes `wsl sbatch`
explicitly from the UI.

## Optional C++ Acceleration

The Python implementation runs independently. The optional native library
accelerates light calibration, cropped aperture-plus-annulus photometry, and
the repeated local FWHM measurements used by frame-quality review and the RMS
scout.

On Windows with Visual Studio C++ Build Tools and a Windows SDK installed:

```bat
.\scripts\build_native.cmd
```

The script uses CMake when it is available and falls back to the Visual Studio
compiler directly. It copies the resulting DLL into `native/`, where the
workstation loads it automatically on the next launch.

To build manually with CMake and any C++17 toolchain:

```powershell
cmake -S .\cpp -B .\build
cmake --build .\build --config Release
```

Copy the resulting shared library to `native/neon_photometry_core.dll` on
Windows, `native/libneon_photometry_core.so` on Linux, or set the
`NEON_ASTRO_NATIVE` environment variable to its full path.
