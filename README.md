# NEON Astro Console

NEON Astro Console is a local FITS photometry workstation for dark and flat
calibration, WCS handling, frame alignment, differential aperture photometry,
Gaussian PSF photometry, and diagnostic report generation.

The supported default runtime is pure Python. An optional C++ library can
accelerate calibration and aperture summing later, but it is not required.

## Quick Start

On Linux (Pop!_OS, Ubuntu and similar), from a terminal in the project folder:

```bash
conda env create -f environment.yml   # once; or reuse any Python with numpy, scipy and astropy
./scripts/start.sh
```

`start.sh` picks the first Python that can import numpy, scipy and astropy
(the active conda environment, `neon-astro`, `dsp`, the base Anaconda or
Miniconda install, then the system `python3`); set `NEON_PYTHON` to choose one.
It opens the desktop's default browser; add `--no-browser` to skip that, or
`--port 8766` to use another port. Stop the server with Ctrl+C.

On Windows, from PowerShell or Command Prompt:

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
- `finder_chart.png` (when the stack has a WCS)
- `targets/*/` per-target products when multiple science targets are selected
- `imaging/*_stack.fits` and `imaging/lrgb_preview.png` in DSO mode

Each frame report shows the field with the measured stars (true aspect, north
from the WCS), the target region with aperture, annulus and the neighbours that
were fitted with it, data / PSF model / residual stamps on square pixels, the
target's radial profile with the neighbours removed, the exposure's conditions
and fluxes, and the light curve and cloud history with that frame marked. The
run summary shows differential flux, magnitude, sky, cloud loss, seeing and
alignment shift night by night; frames flagged for cloud or low altitude are
drawn hollow.

### Crowded fields: deblended PSF photometry

Before measuring, the pipeline checks every target and comparison star on the
stack for neighbours whose light overlaps it (detections plus a search of the
PSF-fit residual, so a companion merged with the star is still found) and logs
them, e.g. `target MGAB-V233 has 3 neighbour(s): 6.7 px (64% of its flux) ...`.
In each frame the PSF is built from about 25 isolated stars near the target: a
Moffat plus an empirical correction table that captures coma, tracking or
collimation asymmetry. Every star is then fitted together with its neighbours
using that one shared PSF, so target and comparisons are on the same flux scale
and the neighbours' light is not counted as the target's. The PSF columns
(`relative_psf_flux`, `relative_psf_flux_err`, `psf_method`, `target_neighbours`)
carry the result; the aperture columns are unchanged. Set `"psf_deblend": false`
to use the earlier single-star Moffat fits.

### Sky conditions

After measuring, each frame is compared with a clear-sky extinction line fitted
to the brightest frames of the comparison ensemble. The CSV gains
`transparency_loss_mag` (light lost beyond extinction), `comparison_dispersion_mag`
(scatter between the comparison stars) and `sky_flag`: `cloud` (more than
0.10 mag lost), `patchy cloud` (the comparison stars dimmed unevenly),
`low altitude` (airmass above 2.5) or `clear`. Frames are flagged, never removed.

### Finder chart

`finder_chart.png` confirms which star was measured: the stack with Gaia DR3
sources (G magnitudes) and the VSX position, north up and east left, the
offsets between them and the measured position, the same field averaged over
each night's clearest frames, and the difference between nights with the
target's change relative to field stars. Only coordinates are sent to VizieR;
offline the chart is drawn without catalogues.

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
without WCS, the workflow invokes ASTAP or a local
[astrometry.net](https://astrometry.net/) `solve-field`. ASTAP is found on
`PATH` (`astap`, `astap_cli` or `astap.exe`) or in its default install: the
Linux `.deb` packages put the program and the star databases in `/opt/astap`,
and on Windows it is `C:\Program Files\astap` (also used when the workstation
runs under WSL). On Linux, `sudo apt install astrometry.net` provides
`solve-field` (it also needs index files). On Windows the workstation also
detects `solve-field` in the default WSL distribution; set
`NEON_ASTRO_WSL_DISTRO` to use another. If no solver is found, processing
continues with pixel coordinates and the log says so; enable **Verbose log** to
see each solver command, its exit code and output. The staged workflow measures the
initial aligned frames first, rejects flagged WCS candidates, solves a trusted
stellar frame, and propagates only celestial WCS cards across the common
aligned pixel grid. Frame timestamps and exposure metadata are preserved.

## Verbose Log

Tick **Verbose log** next to the calibration toggles to add per-frame detail to
the Pipeline Log: statistics for every dark, flat and light, which correction
and which night's master flat each frame used, star-matching results for each
alignment (stars matched, fit residual, runner-up ratio), quality metrics,
plate-solver commands and output, and timings. The full log is also saved to
`output/logs/calibration_<timestamp>.log`. For the command line, pass
`--verbose` to `run` (or set `"verbose": true` in the JSON config).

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

### Period search (superhumps)

**Period search** in the light-curve analysis panel, or on the command line:

```powershell
python -m neon_photometry period .\output\targets\01_MGAB-V233\photometry.csv --fmin 2 --fmax 40
```

Each night's trend (an outburst decline) is fitted together with the periodic
signal, so the trend cannot leak into the periodogram. The period and its error
come from a least-squares Fourier fit (two harmonics by default, for the
superhump shape) with the error scaled by the reduced chi-square. Cloudy, patchy
and low-altitude frames are left out (`--keep-flagged` keeps them), as are
nights too noisy to detect the signal (the star faded, cloud) because they only
add noise and false aliases. When several nights remain, every alias is refitted
and compared; long nights are also fitted alone. Times of individual maxima
give an O − C diagram and, over enough cycles, the period derivative. The other
targets of the run serve as check stars at the same frequency, and every search
is repeated with seeing, sky and detector position decorrelated and with the
other flux measurement. Products: `analysis/period_search.png`,
`period_search.json` (with a plain-language verdict),
`period_search_detrended.csv` and `period_search_maxima.csv`. For a blended
target the automatic flux choice is the deblended PSF flux.

### Transit fit (exoplanet depth analysis)

**Transit fit** in the same panel, or on the command line:

```powershell
python -m neon_photometry transit .\output\targets\01_HAT-P-32\photometry.csv --planet "HAT-P-32 b"
```

A limb-darkened transit (quadratic law, averaged over each exposure) is fitted
together with the baseline rather than after detrending, so the baseline cannot
eat into the depth. The baseline is a polynomial per night with an optional
airmass term, chosen by BIC, plus separate offsets either side of a meridian
flip and, if asked, seeing / sky / position terms. Results: the observed depth
(ppt and mmag), Rp/R*, mid-transit time (BJD_TDB) and its O − C against the
ephemeris, T14, impact parameter, and Rp when R* is known. **Look up** fills the
period, T0, duration, expected depth, a/R*, b and R* from the NASA Exoplanet
Archive (only the planet name is sent); with a/R* and b given the transit shape
is fixed and only depth and mid-time are fitted, as most ground-based analyses
do. Errors are the formal ones inflated by the red-noise factor beta, checked by
a residual-permutation ("prayer bead") test, plus the spread between
nearly-as-good baselines; on simulated transits they match the real scatter
with white noise, and the verdict warns when strong correlated noise makes them
optimistic. The other targets of the run are fitted with the same transit shape
as check stars (their depth should be zero), and the depth is re-measured with
systematics decorrelated and with the other flux measurement: a shallower
aperture depth means neighbours' light dilutes the transit. Partial transits and
short baselines are flagged, and a depth far from the catalogue value is called
out. Products: `analysis/transit_fit.png`, `transit_fit.json` and
`transit_fit_detrended.csv`.

Run the test suite (`./scripts/run_tests.sh` on Linux, which uses the same
Python as `start.sh`):

```bat
.\scripts\run_tests.cmd
```

## Epoch transient survey (M31)

A nightly survey of one or more fields, organised like the TESS blind search
(`tess_blind`): one observing night is one epoch (`e001`, `e002`, ...), each
visit is normally three back-to-back exposures repeated about hourly, and the
goal is to find and confirm new point sources (M31 novae) as early as possible.

```powershell
$env:PYTHONPATH = ".\src"
# 1. Describe the survey once (written to <root>\survey.json)
python -m neon_photometry survey-init D:\ASTRO\Astrophotography\M31_Survey --name M31 --object M31 `
  --source D:\ASTRO\Astrophotography\CameraCCD_1 --source D:\ASTRO\APT_R2_UPLOAD\CameraCCD_1 `
  --exclude Bulb_Shoot --darks "D:\ASTRO\Astrophotography\Calibration Things\IC5146_Darks\120s" `
  --flats "D:\ASTRO\Astrophotography\Calibration Things\Flats\Lum" `
  --dark-flats "D:\ASTRO\Astrophotography\Calibration Things\Dark Flats\Lum"
# 2. Pack the raw frames into per-night tarballs (lossless; --write to build, originals untouched)
python -m neon_photometry survey-archive D:\ASTRO\Astrophotography\M31_Survey --write
# 3. Calibrate, build references, subtract and search every new visit
python -m neon_photometry survey-run D:\ASTRO\Astrophotography\M31_Survey
# 4. During the night: process each visit as it closes and raise alerts
python -m neon_photometry survey-watch D:\ASTRO\Astrophotography\M31_Survey
```

The same steps are in the **Survey / transient watch** panel of the
workstation.

**What happens to a visit.** Frames are dark-subtracted (a master dark is
interpolated or scaled to each exposure), flat-fielded and plate-solved with
ASTAP (about 0.3 s per frame). Each frame is mapped onto the field's sky grid
by a polynomial fitted on reference stars, scaled to the reference flux, and
the visit is stacked with per-pixel rejection of cosmic rays and satellites.
The sharper of the stack and reference is convolved with an Alard-Lupton
kernel fitted per tile, and peaks of the PSF matched-filter score image at or
above `detection_sigma` are vetted. A candidate must persist in at least
`min_frames` single exposures at `frame_sigma` with consistent flux, must not
move during the visit (minor planets), must look like the PSF rather than a
subtraction dipole or a bright-star residual, and must avoid saturation, bad
pixels and the detector edge. Every peak is kept in `detections.csv` with the
reasons it passed or failed.

**Fields are a position and a camera angle.** The camera turns 180 degrees at
the meridian flip, so each pier side gets its own reference (PSF asymmetry,
flat-field errors and detector defects then cancel). A night at an unusual
angle is subtracted against the overlapping reference until its own exists.
References use the sharpest visits, at most five per night, from at least two
nights, combined with clipping, and are calibrated against Gaia DR3 (a TAN-SIP
astrometric solution and a G-band zero point; one cached VizieR query per field).

**Candidates.** Detections are associated on the sky across visits, nights
and fields. Every candidate gets forced photometry on every visit that covers
it (`candidates/lc/lc_<object>.csv`, with JD, MJD and BJD_TDB, flux, error,
S/N, magnitude and 5-sigma limit), which gives the last non-detection and any
pre-discovery signal from the same data. A candidate detected in two visits at
least 20 minutes apart on one night is `confirmed`; the alert, stamps, light
curve and a TNS/CBAT-style report draft (`candidates/<object>/report.txt`) are
written at once. Nothing is submitted anywhere.

**Layout under the survey root:**

| Path | Contents |
| --- | --- |
| `epochs/eNNN_<night>.tar`, `epochs/index.json` | raw frames, HCOMPRESS lossless `.fits.fz`, verified pixel-for-pixel |
| `calibration/` | master darks, flat, bad-pixel mask, `calibration.json` |
| `fields/fNN/ref/` | `ref.fits`, variance, mask, coverage, `ref_stars.csv`, `gaia.csv`, `ref.json` |
| `fields/fNN/eNNN/` | per-visit `sci/diff/var/mask.fits.fz` (or `images.tar` once packed), `dates.csv`, night stack `epoch_diff`, `rms_epoch_eNNN`, `chi2_epoch_eNNN` |
| `candidates/` | `candidates_all.csv`, `detections.csv`, `alerts.csv`, `lc/`, one folder per candidate, `index.html` |
| `tables/` | `frames.csv`, `visits.csv`, `epochs.csv`, `injections.csv`, `provenance.json` |

Derived images can be regenerated, so they use RICE quantisation q=4 (about
0.04 sigma of added noise); set `derived_quantize` to 0 for lossless. Raw
frames are always lossless. `survey-run --inject 50` adds fake sources to
every visit and writes recovery to `tables/injections.csv` for completeness
(nova-rate) estimates. `provenance.json` records the software commit, package
versions, configuration, calibration inputs, references and methods.

## Linux, WSL And Slurm

The shell launchers run the workstation natively on Linux and also under WSL
(`start_wsl.sh` remains as an alias of `start.sh`):

```bash
./scripts/start.sh
./scripts/run_tests.sh
./scripts/build_native.sh   # optional C++ accelerator
```

For batch execution, copy `config/example.pipeline.json`, update the FITS paths
and source positions, then submit the JSON-configured pipeline:

```bash
sbatch scripts/run_pipeline.sbatch /absolute/path/to/pipeline.json
```

The workstation UI also includes a **Slurm Control Deck**. After scanning
the FITS run and setting the source positions, use **Export Slurm Job** to
generate a JSON manifest and `sbatch` file in the output directory.
**Submit to Slurm** performs the same export and runs `sbatch`; on Linux it is
called directly, and on Windows through `wsl sbatch` with the paths translated
to `/mnt/<drive>/...`.

## Optional C++ Acceleration

The Python implementation runs independently. The optional native library
accelerates light calibration, cropped aperture-plus-annulus photometry, and
the repeated local FWHM measurements used by frame-quality review and the RMS
scout.

On Linux (`sudo apt install build-essential cmake` first):

```bash
./scripts/build_native.sh
```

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


## Preview stretching and optional calibration

The aligned-stack and RMS panels now read floating-point FITS thumbnails for
independent Auto stretch, black/white levels, gamma, and logarithmic histograms.
Linear reset shows the full thumbnail range. These are display controls only;
FITS pixels and photometry are unchanged. Auto stretch does not remove gradients.

In Preprocessing Output Bay, **Use darks when available** and **Use flats when
available** can be unchecked independently. Missing frame lists also skip that
correction. Lights remain required. Neutral masters carry NEONSKIP=True, and the
log/manifest records skipped corrections. Dedicated **dark flats** can correct
flats even when light darks are skipped. Put them under `DarkFlats/` or
`FlatDarks/` in the input directory and enable **Use dark flats when available**.
**Flat exposures do not need to match lights.** Dark-flat exposures must match
their flats, along with recorded camera settings (including gain, offset,
binning, readout mode and temperature). Multiple flat exposures are matched to
separate dark-flat groups. An explicitly supplied set with no match stops
calibration instead of silently using a different correction.
Known exposure/gain/offset/binning mismatches are rejected between lights and
light darks. The light master dark is reused for flats only when flat exposure
and recorded camera settings match all its inputs. Otherwise a **master bias**
with the flat's gain, offset and binning removes the pedestal (FLATDSRC=BIAS);
with none of these, flat normalization continues without dark/bias subtraction,
with an explicit warning. Each flat is normalized before combining, supporting
varying flat brightness/exposure within a filter. Master-flat headers record
FLATDCOR (MATCHED/PARTIAL/NONE), FLATDSRC, FLATBIAS, DFCOUNT, FLATNORM and FLATVER.
Darks are not scaled unless **dark scaling** is enabled (off by default; needs
biases): each light then uses bias + (dark - bias) x exposure ratio x
2^(temperature difference / 6 C), recorded as DARKSCAL.

Masters (darks, flats, dark flats, bias) are a **winsorized sigma-clipped mean**
(5 sigma), streamed in row blocks so memory stays near 256 MB whatever the
frame count. A median posterizes data quantized in coarse ADU steps: on 21 real
IC5146 darks the median master's noise was about 35% higher than the clipped
mean's. Masters carry MASTVER; masters from older versions (median) are refused
and need a fresh output directory, so mismatched or noisier corrections cannot
silently persist.

`masters/bad_pixel_mask.fits` flags hot pixels from the master dark (bit 1) and
dead/low (bit 2) or high (bit 4) response from the master flats, judged against
the local level so vignetting and dust shadows are not flagged. For DSO imaging,
cosmetic correction replaces masked pixels in calibrated lights by the median of
good neighbours (NEONCOSM records the count); photometry presets leave pixels
unchanged and can flag apertures with `calibration.bad_pixels_in_aperture`.

**Mismatch corrections (off by default).** Darks must match the lights'
exposure, gain, offset and binning, or calibration stops. Under **Mismatch
corrections** you can instead opt in to:

- **Shift darks to the light offset**: darks taken at another offset are
  shifted to the base level measured from bias frames or short dark flats at
  the lights' offset. Hot pixels and the dark-current pattern are kept.
- **Optimize dark scale per light**: the dark-current scale is fitted on each
  light's hot pixels and saved as DARKSCAL/DARKOPT. On the IC5146 and
  MGAB-V233 data the darks over-subtracted hot pixels by about 11%, with a
  best-fit scale of 0.87–0.91.
- **Scale darks for exposure / temperature** (needs bias frames at the
  darks' settings).
- **Cosmetic correction**: on, off, or the preset default.

These corrections apply to lights only. Flats and the bad-pixel mask always
use the unmodified master dark. Gain and binning mismatches cannot be
corrected.

**Flats are matched by observing night.** Dust shadows ("donuts") and
vignetting only divide out when the flats were taken without the camera having
been rotated, refocused or removed since. When flats for one filter come from
several nights, each light uses the flats from its own night (or the nearest
one), and every light whose night has no flats triggers a warning in the log.
Nights run noon to noon in local time (from SITELONG when present). Take flats
for each session, or after any change to the imaging train. A light frame
taken more than 1 C from the darks' temperature is also reported, since
hot pixels may then not subtract cleanly.

Hot-pixel clusters in a stretched master dark can look like faint stars. They
are fixed on the sensor (unlike real starlight, which drifts between darks
when the mount is not tracking) and are exactly what dark subtraction removes.

Use a new output directory when changing calibration inputs. Existing checkpoints
are protected against silently reusing a different correction. Raw images are
never overwritten. A grossly overbright master dark now stops calibration with
an actionable error. An output directory inside OneDrive, Dropbox, iCloud or
Google Drive logs a warning with the expected size: a multi-night run writes
tens of GB of calibrated and aligned frames, which sync services slow down and
can lock mid-write.

**Stacking.** Before combining, each aligned light is normalized to the best
frame of its filter: scale = median matched-star flux ratio (transparency,
airmass), plus an additive background offset (a plane for DSO) fitted to
reference minus scaled frame, so nebulosity cancels. Frames are weighted by
1 / (scale x sky noise)^2, optionally times FWHM^-2; sky noise is measured on
8x8-pixel block means so the sub-pixel phase of resampling cannot bias it. The
DSO default combine is a **weighted winsorized sigma-clipped mean** (4/3 sigma
low/high, so satellite trails are rejected); median, mean and sigma clip remain
selectable. The RMS/variability map is built from the normalized frames, so
transparency and sky changes do not look like variability. Each manifest frame
records `stack_weight` (best frame = 1), `scale` and `background_offset`.
DSO frames are aligned with a clamped cubic kernel (sharper); science presets
keep bilinear, which the RMS noise model assumes (ALNINTP records the choice).
Set `parallel_workers` (or `NEON_CALIBRATION_WORKERS`) to 2-4 or `auto` to
calibrate and align several lights at once; frames are still checkpointed and
reviewed in acquisition order, and the worker count is capped by free memory.

Quality review includes **cloud_suspected**, a heuristic for substantial loss of
stellar flux or detected stars relative to the clearer portion of the sequence.
Final comparisons use the same filter and exposure. Gradients are suppressed for
star detection only. Old quality metrics are recomputed on recovery. Cloud flags
are review aids: focus, pointing changes, and extinction can also reduce stars,
and uniformly cloudy sequences may not provide a clear reference. Manual KEEP
and REJECT decisions remain authoritative.

Publication plotting requires matplotlib and python-dateutil (both included in
requirements.txt). Install dependencies in the environment running the server;
restart that server after repairing dependencies. Existing photometry CSVs can
be plotted without repeating measurements.

All time-series views offer **Time since start [days]** or **Julian Date [UTC
days]**. The setting is shared across quicklook, session and frame diagnostics,
periodogram light curves, and publication plots. Frequency and radial-profile
axes retain their appropriate units. Missing timestamps use an explicitly
labeled frame-index axis. Changing display coordinates does not alter the
measurements or period search. Plot titles and labels are larger, report panels
span the available width, and clicking a report opens a zoomable view.

**Total integration time** appears above the FITS manifest after scanning.
It sums each light's exposure from its header, grouped by filter, so mixed
exposure durations are handled correctly. After review it also shows accepted
light counts and integration per filter. Missing exposures are reported as
unknown; gaps, readout time and generated calibration copies are not counted.

## WCS, artistic imaging, and science analysis

Alignment searches every camera rotation, so meridian flips and the few-degree
camera-angle changes that come from re-mounting the camera between nights are
both registered. When at least 12 stars match, an affine fit also absorbs the
small scale and shear changes between nights (focus, temperature); on a
seven-night run this cut the median registration residual from about 0.41 to
0.25 px. Each aligned header records the model (ALNMODEL, with ALNM11..ALNM22
for affine), the matched-star count (ALNNMAT) and the fit residual (ALNRESID).
Saturated stars are kept for matching but left out of the final fit. Science
presets resample with bilinear interpolation (the variability noise model is
calibrated for it); the DSO preset can use a sharper, clamped cubic
interpolation (ALNINTP). A frame that cannot be registered reliably is always
excluded from stacks, even if it was marked Keep, because its stars would land
in the wrong place.

Set `NEON_REAL_DATA_DIR` to a real observing run (with a `Lights/` folder) to
run the optional multi-night registration regression test.
The preview pipeline chooses the earliest frame in the dominant matching field
among the first five exposures, avoiding an initial acquisition frame pointed elsewhere.
Darks/flats are applied in detector coordinates before rotation. Weak or ambiguous
star matches are excluded for review; a successful flip is not itself a bad-frame
flag. Frame review shows orientation, and FITS/CSV/JSON products retain the transform
and orientation segments. Precision remeasurement maps source positions back to
the unresampled detector image using the complete inverse transform.

Choose **Prepare exposures** with the same inputs/output folder to upgrade older
alignment products: calibrated frames are reused and old alignment is rebuilt.
**Resume Products** cannot upgrade old geometry by itself. After rebuilding,
review frames and prepare the reference field before selecting sources again.

A flip can introduce a photometric step from flat-field residuals. Inspect independent
check stars on both sides. The software does not normalize the two sides to hide a
step; generic exoplanet detrending is skipped across flips so an astrophysical model
with separate instrument baselines can be fitted later. AAVSO products are never
automatically generated or submitted.

Main FITS previews require celestial WCS before display and selection. Solved
pixel selections provide Aladin, VSX, APASS and VSP links for manual catalog
verification. A non-detection in VSX or a quiet RMS image does not prove stability.

DSO controls support mono/RGB stretches, RGB gains, saturation, luminance mix,
and full-resolution artistic PNG export. `rgb_linear.fits` preserves the linear
channel cube; `lrgb_stack.fits` is an artistic display product. Scientific FITS
are not changed by display controls.

RMS scouting is an excess-scatter diagnostic, not difference-image photometry
or transit confirmation. Analysis can select aperture or Moffat PSF flux and
requires a single filter. The descriptive exponential smoother is not a fitted
DRW physical model. Transit UI defaults to no detrending. Times use UTC exposure
midpoints (DATE-AVG/JD-AVG/MJD-AVG preferred; DATE-OBS/MJD-OBS/JD assumed start);
BJD is never silently interpreted as UTC JD. Verify header time conventions.

The optional AAVSO preparation panel creates local, untransformed Extended
reports only when explicitly invoked with verified metadata. It uses calibrated,
unresampled aperture measurements, an independent check, and estimated magnitude
errors. It does not upload or guarantee acceptance. Luminance is never silently
assigned Johnson V. No real observing-run submission was created during this
change. Scientific validation on actual observations remains necessary.

## Reference images, local learning and precision checks

For variable stars, follow Prepare exposures → review Keep/Reject decisions →
Prepare reference field → select target/comparisons → Measure light curves.
The reference image locates stars only. Each accepted exposure is measured
individually on calibrated detector pixels when available; inverse alignment
maps the selected positions, including meridian flips. Missing/off-frame apertures
produce missing measurements instead of zero flux. Optional candidate searches
run separately and do not keep the photometry job busy.

The default RMS preview divides raw RMS by an empirical, star-masked local sky
noise model that accounts for the bilinear resampling phase pattern and excludes
low-coverage edges. Raw RMS remains available and unchanged. This ratio is a
diagnostic, not statistical significance: stellar shot noise, seeing and extinction
can also increase it. Update variability map upgrades existing products without
recalibrating the exposures.

The frame-quality model is a local regularized logistic classifier. Training and
prediction use NumPy/SciPy, with no network, telemetry, downloaded models or cloud
services. It learns only explicit Keep/Reject labels from focus, background,
source-count, stellar-flux and alignment metrics. It requires at least 10 labels
in each class and 30 total; chronological held-out blocks test this sequence only.
JSON model and training labels stay under `%LOCALAPPDATA%\NEON\quality_ai`,
separately for each observing run, outside the OneDrive observing directory.
Plate solving and catalog/Aladin tools are separate from the classifier.

AI scores are advisory and never reject exposures or adjust flux automatically.
Light-curve precision diagnostics use leave-one-out comparison-star scatter,
separately by filter and meridian segment, with at least three comparison stars
and twelve valid exposures. Brightness matching and time-bin noise ratios help
assess the approximate precision floor. They do not fit away target variability,
replace measurement uncertainties, or establish a calibrated magnitude scale.
