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

### Hα (HaRGB / HaLRGB)

Hα frames are a channel of their own. The FILTER keyword or folder name may read
`Ha`, `H-alpha`, `Halpha`, `Hα` or carry a bandwidth such as `Ha 7nm`; all map
to `HA`, and Hα lights are calibrated with Hα flats. Frame-quality review compares
Hα frames only with other Hα frames of the same exposure.

The colour combine adds Hα to red (and to luminance when there is an L stack):

1. The Hα filter also passes a thin slice of continuum. Stars are almost pure
   continuum, so the median Hα / R star-flux ratio k (L when there is no R)
   scales the broadband image to the continuum the Hα filter sees, and
   `line = Hα − k·R` after each image's sky gradient is removed. R itself
   contains the line, so the result is divided by `1 − k·t_R/t_Hα`.
2. The line is converted to red-channel ADU by the exposure ratio `t_R / t_Hα`
   (one camera, same gain; the log warns if the gains differ) and saved as
   `imaging/ha_line.fits`.
3. Stars are masked out of the line: where the Hα and R stacks' seeing
   differs, subtracting a star leaves a ring or hole that would otherwise show
   as a red or cyan halo. Only sources whose Hα / R ratio is that of the stars
   are masked, so knots and filaments of real emission stay. The mask grows
   with the star's brightness.
4. The preview adds `strength × line` to red and luminance, stretched with
   the plain channels' levels so the sky stays neutral, and the Hβ that
   accompanies Hα to blue: 0.26 Hβ photons per Hα photon (case B Balmer
   ratio, stack option `ha_balmer`; 0 boosts red only). That keeps HII regions
   their natural pink-red instead of a flat pure red. Strength 1 (default)
   adds the line once more to red, which already contains it; 0 is plain RGB.
   The **Hα strength** slider in the colour viewer changes it live, and the
   full-resolution PNG export uses the slider value.

Any Hα bandwidth works (3, 7, 12 nm): the continuum ratio is measured from the
stars, not taken from the filter's specification. A wider filter passes more
continuum, which the subtraction removes, and the [N II] lines at 654.8 and
658.4 nm, which stay in the line image.

### Short exposures for star cores (HDR)

Bright star cores, globular cluster centres and galaxy nuclei saturate in long
exposures. Take a set of short exposures in the same filters beside the long
ones:

- **Darks:** select darks for every exposure length. One master dark is built
  per exposure (`masters/master_dark.fits` for the longest,
  `master_dark_<s>s.fits` for the others), and each light is calibrated with
  the dark of its own exposure. A light whose exposure has no darks stops
  calibration unless dark scaling is on. Lights in several camera modes (HCG
  and LCG, say) get master darks per mode as well: see **Camera modes** under
  "Preview stretching and optional calibration".
- **Darks that saw light:** with bias frames and darks at two or more
  exposures, calibration checks each dark group, comparing its signal above
  bias with the cleanest group's.
  - **Why it matters:** thermal dark current builds at one rate whatever the
    exposure and is nearly uniform across the sensor. Light reaching the sensor
    while darks are taken (a cap that is not light-tight, a lit room, a gap at
    the filter wheel) builds at its own rate in a lumpy pattern. Subtracting
    such a dark prints a negative copy of that pattern on every light, as
    coloured sky blotches no background extraction removes.
  - **The test:** a group whose rate is at least 4× (and 1 ADU/s more than)
    the cleanest group's, at nearly the same sensor temperature, and whose
    signal has a large-scale pattern (at least 5 ADU), saw light.
  - **What happens:** its smooth light is taken out (64-px block medians
    above bias, replaced by the clean group's thermal level), keeping its hot
    pixels and pixel pattern. The original is kept as
    `masters/<name>_light_leaked.fits` and the log says so.
  - **Recalibration:** calibrated lights record the dark they used (`DARKSRC`).
    Running Prepare exposures again recalibrates lights made with a dark that
    has since been cleaned, and reuses the rest.
  - **Example:** on the NGC 884 run the 10 s and 2 s darks gained about
    10 ADU/s with a 90 ADU pattern, against 1 ADU/s in the clean 1 s darks.
- **Frames taken with the previous settings:** some cameras and filter wheels
  deliver the first frame after a change with the previous filter or
  exposure. When the colour stacks are built, each frame's stars are compared
  with the rest of its filter and exposure group.
  - **Another filter:** the stars' brightness ratios scatter by each star's
    colour.
  - **A longer exposure:** the frame is more than 1.6× brighter than the
    group.
  - Such frames are left out of their stack with a warning and listed in
    `left_out_frames`. A filter-wheel settle delay, or discarding the first
    frame after each change, in the capture software prevents them.
- **Review:** frame quality is compared only among frames of the same filter,
  exposure and camera mode, and the integration table lists each filter's
  exposure groups.
- **Stacking:** exposures more than 1.5× apart are stacked separately
  (`<filter>_<s>s_stack.fits`) and merged into `<filter>_stack.fits`, in the
  longest exposure's units. The short stack is scaled by the flux ratio of
  stars unsaturated in both (the exposure ratio when too few match) and its
  sky matched. Pixels switch smoothly to it where the long stack approaches
  its brightest level, or where a bright core falls more than 10–25% short of
  the scaled short stack (flat-field division lowers the saturation level in
  vignetted corners). Everywhere else the long stack is kept unchanged. The
  log reports the scale, how it was measured and how many pixels were
  replaced. Stack option `hdr: "off"` stacks all exposures together instead.
- **Cores clipped even in the shortest exposure:** a star still saturated in
  one channel's shortest frames keeps a wrong hue. For example, a red star
  clipped in R while G and B were rescued turns green. The colour products
  (`rgb_linear.fits`, preview, viewer) restore those cores from the star's own
  unsaturated wings: the wing colour times the core brightness the unclipped
  channels show, never lowering a value. The per-filter stacks keep the merged
  values, `SATREPR` in the cube header counts the repaired cores, and the log
  suggests shorter frames in that filter.

Red stars that are green in their wings as well as their cores are not a
saturation problem. Check the channel order first. If the filter wheel's slot
names do not match the filters in it, the frames recorded as "Red" were taken
through the green filter. M-type red supergiants (for example FZ Per, AD Per
and RS Per in the Double Cluster) then turn green, and hot blue stars purple.
Image processing's Gaia colour calibration detects this (see below). The
**Channels** option beside Drizzle (stack option `channel_map`: `labelled`,
`swap_rg`, `swap_gb` or `swap_rb`) rebuilds the stacks with the frames in the
right channels. The frames' own headers are never changed. Each stack's
`FILTER` card then names its channel, with `FILTREC` holding the name the frames
were recorded under. Fix the slot names in the capture software for future
nights. A genuine near-infrared leak in a G or B filter also greens these
stars, but only slightly; **Green removal (SCNR)** covers it.

If a swap leaves one colour without frames (L, B and frames recorded as "G"
that were really red), the missing channel is synthesized from luminance as a
progress preview: here G = L − R − B. The same goes for any one missing colour
with L present. It is labelled `SYNTHETIC` (`COLORMOD` in the cube header) and
written only to `rgb_linear_synthetic.fits`, never to `rgb_linear.fits`.

### Calibration frame inspection

**Calibration frame inspection** in Step 2 checks the master darks, flats,
dark flats and biases. It also compares every raw calibration frame with the
rest of its group. Press **Inspect calibration frames**: it runs as a job (the
log shows progress) and writes `calibration_qc/report.json` with preview PNGs
in the output folder. It only reads the masters and raw frames. It uses the
run's own calibration frames from `calibration_manifest.json`; before the first
run, it uses the selected ones. Each raw frame is read once. Its measurements
are cached in `calibration_qc/cache/` by path, size and time, so a re-run takes
seconds.

- **Master darks and dark flats:** for each, a stretched preview and a map of
  the large-scale signal above bias.
  - **Light leaks:** an interior that varies by at least 5 ADU and 20× its
    noise, the same test calibration uses.
  - **Amp glow:** at an edge or corner.
  - **Hot pixels:** counted as the bad-pixel mask counts them; warned above
    0.1%.
  - **Dark current:** in ADU/s above bias, with the noise the master adds to
    each light (single-frame noise / √N).
  - **Too few frames:** warned below 10. A master cleaned of leaked light says
    so, and its `_light_leaked` original is labelled as such.
- **Master bias:** level, pixel spread, row/column pattern and any
  large-scale structure.
- **Master flats:** whether the pedestal was removed (dark flats, matching
  darks or bias; a warning if not), and vignetting (corner response). Also the
  illumination peak (a warning when it sits more than 20% of the way to a
  corner, or when there is a gradient without a peak: an uneven panel or sky),
  and low/high-response pixels.
  - **Dust map:** the flat divided by its smooth illumination (a robust
    polynomial for the vignetting, times a running median about 576 px
    across). Dust donuts show in blue, even shallow ones of 0.5%. Shadows
    deeper than 1.5% are counted and circled.
- **Raw frames:** frames are grouped as the masters are: darks by exposure,
  flats by filter (and night), biases by gain and offset. A chart shows each
  frame's level in time order, and a table highlights flagged frames.
  - **Darks:** level off the group median (by 6× the scatter and at least
    3 ADU), a lumpy pattern the others lack (light), a sensor temperature more
    than 1 °C off, or another gain, offset, binning, read mode or size.
  - **Whole dark groups:** a group whose every frame saw light shows no
    outlier. Its median map is tested for structure, and its rate above bias
    (from biases with the same gain and offset) is compared with the cleanest
    group's, as calibration does. On the NGC 884 run this flags the 10 s and
    2 s darks: about 10 ADU/s, 9–10× the 1 s darks.
  - **Flats:** level under 10% (under 3%: far too faint) or over 80% of full
    scale, saturated pixels, a level more than 15% off the group, and an exposure
    different from the rest. Also a filter in the header that disagrees with the
    folder, and a shape that differs from the group's by over 1.5% after
    removing a gradient: a shadow, moved dust, a cloud or another filter. The
    estimated master-flat noise (per-flat noise / √N) is warned above 1%.
  - **First frame of a sequence:** when the flagged frame is the first one,
    the finding notes that some capture programs (SGPro among them) record
    the first frame after a filter or exposure change with the previous one.
  - **A lone frame** in its own exposure or filter group is warned for the
    same reason.

Levels of raw frames are interquartile means rather than medians: data from a
12-bit camera is stored in 16-ADU steps, and a median moves only in whole
steps. Remove flagged frames from the calibration folders (or retake them) and
calibrate again into a new output folder.

### Drizzle

For dithered DSO data, **Drizzle** (beside the stacking method in the review
step; stack option `drizzle`: 0 off, 1, 2 or 3) builds each channel stack by
drizzle integration (Fruchter & Hook 2002) instead of resampling and
averaging. Every calibrated pixel is shrunk to the **Drop size**
(`drizzle_pixfrac`, 0.1–1, default 0.7), mapped through its frame's
registration onto a grid 1, 2 or 3 times finer than the reference, and shared
among the output pixels it overlaps. Satellite trails and cosmic rays are
rejected against the ordinary stack first, output pixels no drop reached are
filled from it, and the WCS is scaled to the finer grid.

Drizzle improves the *sampling* of undersampled data, where stars are only a
pixel or two across: with enough dithered frames the finer grid recovers
detail a single pixel grid cannot hold, and stars lose their blocky look. It
does not make well-sampled stars smaller, since seeing and optics set their
size on the sky, and 2× makes images four times larger, with less signal per
pixel. Frames that were not dithered all land on the same sub-pixel positions
and cannot fill the finer grid. 1× is a sharper resampling than the ordinary
stack's interpolation. A smaller drop is sharper but needs more frames to
avoid gaps.

### Stretch functions

The viewers' **Stretch** menu offers linear, power (gamma), square root,
logarithmic, asinh (arcsinh), MTF (PixInsight-style screen stretch) and
histogram equalization. **Auto stretch** sets each function's black point at
the sky median − 2.8 σ and its parameter so the sky displays at 25%; the
functions that compress highlights (log, asinh, MTF, histogram) place white at
the 99.995th percentile so star cores are not clipped. The orange curve over
the histogram shows the current stretch. Full-resolution export uses exactly
the same function and parameters: **Save full-resolution PNG** (8 bits per
channel), **Save 16-bit TIFF** (uncompressed, 16 bits per channel, for
finishing in other editors without banding in smooth gradients) or **Save SVG
(sharp watermark)** (see below).

### Watermark and SVG export

Tick **Watermark** under the colour controls to sign your exports. The default
mark is an original line drawing of a coyote howling at a four-point star,
sitting on a faint desert horizon, beside a name in letter-spaced capitals with a
hairline rule and a smaller second line. Settings:

- **Name** and **Second line** (optional): your own text, up to 40 characters each.
- **Copyright ©** (beside the Watermark box): the copyright holder. Every saved
  file records it in its own details as author and "© <year> <holder>", dated the
  year you save. That is the PNG Author/Copyright text, the TIFF Artist/Copyright
  tags (plain ASCII, so © is spelled out) and the SVG Dublin Core metadata. It is
  recorded even with the watermark off. **Copyright line** also prints it small
  under the watermark.
- **Emblem**: the coyote, a single star, or none.
- **Typeface**: Perpetua Titling Light, Castellar, Copperplate Gothic Light or
  Garamond (installed with Windows/Office), or Classic serif (STIX, shipped with
  matplotlib). A missing typeface falls back to STIX, and the save message says so.
  On Linux, copy the Windows font files (`PERTILI.TTF`, `CASTELAR.TTF`,
  `COPRGTL.TTF`, `GARA.TTF`) into `~/.local/share/fonts` to use them.
- **Corner**, **Size** (the name's letter height as a percentage of the image's
  short side, so the mark looks the same at any resolution) and **Opacity**.

The viewer shows the mark where it will go, and the settings are remembered in
this browser. A soft dark halo keeps it readable over bright nebulosity as well
as dark sky. Only the exported PNG, TIFF or SVG carries it; the FITS data never do.

The coyote, star and lettering are vector artwork: the letters are the
typeface's own glyph outlines. PNG and TIFF exports draw that artwork at the
image's resolution, so it is sharp at 100% zoom. **Save SVG** embeds the
full-resolution photo losslessly and keeps the watermark as vector paths, so
the mark stays sharp at any zoom in a web browser, Inkscape or Illustrator. No
file format can add detail beyond the photo's own pixels: zoomed past 100%,
every viewer either smooths them or shows them as blocks. PNG, TIFF and the
SVG's embedded photo are lossless, so they never add the smearing or block
artefacts of JPEG. The SVG is about a third larger than the PNG, because the
photo inside it is stored as text.

**Neutral sky** (on by default for colour images) lines up the red, green and
blue sky levels before the stretch. Light pollution lifts each channel's sky by
a different amount, often most in red. With one black point for all channels
that offset becomes a magenta or orange cast, and the colour gains cannot remove
it, since they multiply after the stretch. Neutral sky removes a constant
offset only; gradients across the frame, and accurate star colours, come from
**Image processing** (background extraction and colour calibration). For an
unprocessed colour build, run Image processing before judging its colour.

### Image processing

**Image processing** (below the colour preview) turns the stacks into a
finished linear image in `imaging/processed/processed.fits`, with the settings
in `processing.json`. The stacks themselves are not changed. Steps, in order:

1. **Crop** to the area every filter covers. When the build wrote
   `imaging/coverage.fits` (the percentage of frames covering each pixel),
   the crop also leaves out edges covered by fewer than 97% of the frames.
   Drift, dithering and meridian flips leave such edges, and their different
   mix of flat-field leftovers shows as straight-edged steps in the sky. The
   build also matches every frame's sky to the reference with a quadratic
   surface rather than a plane (stack option `background`), for the same
   reason.
2. **Background extraction:** a polynomial surface (plane, order 2 or 3)
   fitted to sky blocks, with stars and nebulae rejected, is subtracted from
   each channel. This removes light-pollution gradients and leaves the sky
   neutral at zero.
   - **Patchy sky (mesh)** follows sky patches a few hundred pixels across,
     which a polynomial cannot bend to.
   - **How:** medians of the sky between stars (one mask for every channel)
     on a grid of about 10 blocks across the short side. Blocks that are
     mostly stars or brighter than their neighbourhood are filled from their
     neighbours, so cluster cores keep their glow. The grid is then smoothed
     and interpolated.
   - **When:** it also removes real diffuse light of that size, so use it for
     star fields and clusters, not nebulae or large galaxies. Coloured
     blotches that it cannot remove usually come from calibration (see
     *Darks that saw light*).
3. **Colour calibration:** *Gaia* measures the field's Gaia DR3 stars
   (G < 16) in R, G and B. A star counts only if it is isolated (no
   catalogued neighbour less than 2.5 mag fainter inside its sky annulus) and
   unsaturated in every channel.
   - **White point:** for each star, ln(R/G) and ln(B/G) less a reference
     colour for its BP−RP is fitted as a line in BP−RP, using stars within
     0.7 of solar colour. R and B are scaled so a solar-type star (BP−RP 0.82)
     is white. The reference is a blackbody of the same BP−RP seen through
     ideal 600–700, 500–600 and 400–500 nm filters.
   - **Channel check:** redder stars must have more R relative to G and less B.
     Swapped filters reverse a trend, which no scale can undo. When another
     channel order fits the stars' Gaia colours at least twice as well (with
     at least 30 stars spanning 0.5 in BP−RP), processing uses that order and
     warns. Rebuild with the matching **Channels** swap to fix the stacks (and
     the Hα blend). Option `channel_check: false` only warns.
   - **Plot:** `processed/star_colours.png` shows every star's calibrated
     colour against its BP−RP, beside the reference. The log gives the
     scatter.
   - **Requirements:** a plate solution, and the network once per field. The
     catalogue rows are kept in `processed/gaia_colour_stars.npz` and reused
     while the field stays inside the cached cone. Without them it falls back
     to *average star* (the median star made white).
4. **Hα** added as in the colour build, at the build strength unless set.
5. **Deconvolution** (off by default): Richardson-Lucy with a PSF measured
   from the image's own isolated stars (the median of their sub-pixel-centred
   cutouts), on L when it will be combined, otherwise on every channel.
   **Deconvolution iterations** (default 15) sets how far it goes and the
   slider how much of the result is used. A support mask applies it only where
   there is signal (fading in from 3 to 10 sky σ), so the sky is not sharpened
   into grain. Deringing keeps the brightest star cores out of it and stops any
   pixel from ending up more than 2 σ below the data's local lower envelope, so
   RL cannot dig dark rings beside stars on a bright nebula. Use it on
   well-sampled data with good signal; it cannot recover detail the noise has
   buried.
6. **LRGB:** detail and signal-to-noise from L (matched to the RGB brightness),
   colour from lightly smoothed RGB, faded to neutral in the noise-dominated sky.
7. **SCNR:** average-neutral green removal.
8. **Star separation** (with **Starless processing**, **Star halo reduction**
   or **Star colour**): the stars are separated into a star layer; see below.
9. **Colour noise reduction** (colour images; 0–1, default 0.5) splits the
   image into brightness (the channel mean, which carries the detail and is
   not touched) and colour.
   - **Sky:** colour is averaged over 1 + 5 × amount pixels from sky pixels
     only, and turned neutral where the light is within a few pixel-noise σ.
     The sky there is noise, or the faint unresolved stars of a Milky Way
     field, whose colour the stretch would otherwise show as olive and blue
     blotches. From 0.5 up such sky is fully neutral.
   - **Stars:** they keep their colour. A star's colour is averaged over its
     own pixels, flux-weighted for stars clearly above the noise, so faint
     stars lose their colour speckle and bright cores do not spread into
     their wings. Diffuse glow and nebulae well above the noise keep theirs.
   - **Option:** `colour_noise`.

   **Noise reduction and sharpening** in a four-scale à trous wavelet
   decomposition: each scale is soft-thresholded at a multiple of its own noise
   (measured on the image), and sharpening boosts the two finest scales. With
   a star layer both work on the starless image; otherwise stars are kept out
   by a star mask, so they do not ring.
10. **Star size reduction:** with a star layer, the layer is eroded (each
    star keeps its peak, so stars get smaller without dimming); otherwise the
    compact (morphological top-hat) part of each star is scaled down. Either
    way nebulae and galaxies stand out and extended structure is kept.

The result opens in the colour viewer ("Show: Processed image"), where it is
stretched, colour-balanced and exported like any stack.

#### Starless image and star tools

**Starless processing** splits the image into a starless image and a star
layer, with `processed = starless + stars` exactly. It is classical image
processing, not a neural network (no StarNet-style model is used). Stars are
detected, the field's PSF is measured from them, and each star, brightest
first, is fitted together with a smooth background surface under it, the way
PSF photometry fits crowded stars: stars not yet removed are predicted from
the PSF and taken out of each fit.

- A faint star's fitted PSF is subtracted, which keeps the sky noise and any
  nebula under it, so filaments are not cut where stars sit on them.
- A bright star's own measured light is subtracted, which also covers halos
  and the broad cores of HDR-merged stars. Only where it is far above the
  noise (bright cores) are pixels replaced by the fitted background plus real
  sky-noise texture copied from nearby.

The limits are those of classical methods:

- diffraction spikes and strongly trailed or asymmetric stars leave traces;
- a bright star's core on fine or sharply curved nebular structure is filled
  smoothly (a star sitting exactly on a nebula's peak looks like a halo, and
  part of the peak goes with it);
- faint stars on narrow filaments stay in the starless image, because they
  cannot be told apart from the filament;
- the bright rings that strong deconvolution leaves around stars on a bright
  nebula stay in it.

The layers are written beside the result in `imaging/processed/`:
`processed_starless.fits`, `processed_stars.fits` and `star_mask.fits` (the
fraction of each pixel attributed to stars, 0 to 1).

The star tools work on the star layer alone:

- **Star size reduction** shrinks the stars, as in step 10.
- **Star halo reduction** weakens star wings and halos: star light below a
  quarter of its star's peak is reduced, the more the fainter it is.
- **Star colour** raises the saturation of the stars only.

The layer's slightly negative pixels (sky noise left where a core was
replaced) are kept as they are, so these tools never darken the sky around a
star.

#### Viewing the stars separately

When the processed image has a star layer, the colour viewer shows a **Stars**
menu:

- **Together:** the processed image as it is.
- **Separate stretch (screen blend):** the starless image takes the main
  stretch, and the stars get their own gentle asinh stretch (**Star stretch**,
  0–4) and **Star brightness** (0–2) and are screen-blended on top. The
  nebula can then be stretched hard without bloating the stars.
- **Starless only:** the starless image alone.
- **Stars only:** the stretched star layer alone.

PNG and 16-bit TIFF exports use the chosen mode and settings.

Without an R stack, Hα is blended into the synthetic red (L − G − B), with L as
its continuum. With a real R and a synthetic G or B, R is the continuum. With
neither R nor L, Hα becomes the red channel, scaled so stars match their G flux
(false colour, labelled as such). `rgb_linear.fits` always stays pure R, G, B;
Hα is never mixed into a science product.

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
- `imaging/*_stack.fits` (including `ha_stack.fits`), `imaging/lrgb_preview.png`
  and, with Hα, `imaging/ha_line.fits` in DSO mode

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

Catalogue access: Gaia DR3 cone searches (finder chart, Gaia colour
calibration, the epoch survey's photometric calibration and vetting) go to
the ESA Gaia archive, with VizieR's column names, and are retried once when
the archive is briefly busy. When ESA fails, the same query goes to the
`gaiadr3.gaia_source` copy at the AIP Potsdam archive (gaia.aip.de), as an
asynchronous TAP job (submitted, polled, then read; up to 4 minutes), because
its synchronous mode stops field-wide cones after a few seconds. The CDS VizieR service has answered 404 since early
November 2026. VSX falls back to the CfA VizieR mirror, which serves VSX rows.
Catalogues the mirror holds no rows for (Gaia, Pan-STARRS) are never sent there,
so an empty mirror answer can never be read as "no source here".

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

## Raw frames in tarballs

To save disk space, pack each folder of raw frames into one compressed tarball:

```
python scripts/tar_lights.py "D:\ASTRO\Astrophotography\MGAB-V233\Lights"
python scripts/tar_lights.py Lights_night1 Lights_night2
python scripts/tar_lights.py --verify Lights.tar.zst
```

The tarball (`Lights.tar.zst` next to the folder, or `--out`) holds every FITS
file under the folder, with its path below the folder's name, plus a manifest
of each file's SHA-256. The script reads the finished tarball back and checks
every file before giving it its final name. It never changes or deletes the
originals; delete them yourself once you have checked the tarball.

Compression: `zst` (default when available) packed 16-bit camera frames 1.74x
at about 100 MB/s; `gz` 1.60x at 8 MB/s; `xz` 1.90x but at 2 MB/s (about 45
minutes for a 5 GB night). Zstandard needs Python 3.14+, the `zstandard`
package (`python -m pip install zstandard`) or the `zstd` command-line tool;
without one, `auto` uses gzip.

The workstation reads tarballs (`.tar.zst`, `.tar.gz`, `.tar.xz`, `.tar.bz2`,
`.tar`) wherever **Read input files** finds them. Each frame is listed as
`<tarball>::<member>` with its header read from the tarball; folder names
inside the tarball classify frames as on disk. **Prepare exposures** extracts
the frames it needs to `<output>/raw_extracted/`, calibrates them and deletes
that folder at the end, also when the run fails. The tarball is never
rewritten, so nothing needs re-tarring. The manifest records each light's
tarball address as its source, and **Measure light curves** extracts the raw
lights again for its raw-pixel saturation check, then deletes them. Extraction
temporarily needs the raw frames' full size on the output drive. Calibrated and
aligned frames (32-bit) stay in the output folder as before.

## WCS Solving

Existing celestial WCS headers are preserved automatically. A header counts as
solved only when it gives a pixel scale (a CD matrix or CDELT) below 0.5° per
pixel. Some capture programs write the mount's pointing as CTYPE/CRVAL/CRPIX
with no scale, which astropy would read as 1° per pixel; such frames are plate
solved like frames without WCS. For FITS files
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

#### Submitting a transit to a database

Every transit fit also writes `analysis/submission/`. Nothing is uploaded;
the files are for you to check and submit by hand.

- `<star>_<UTC date>_<filter>_varastro.txt` is for VarAstro / the Exoplanet
  Transit Database (var.astro.cz). It has three columns and no header: BJD_TDB,
  differential magnitude (0 at the out-of-transit level) and its error. On the
  upload form set **Time standard** to BJD (TDB), not the geocentric JD the form
  starts with, and **Brightness in** to Magnitudes.
- `<star>_<UTC date>_<filter>_aavso.txt` is for the AAVSO Exoplanet Database,
  using the header layout EXOTIC writes. Columns: `DATE,DIFF,ERR,DETREND_1,DETREND_2`
  (BJD_TDB, raw normalised flux, error, airmass, fitted baseline). Enter your
  **AAVSO observer code** in the transit options (`--obscode` on the command
  line). RGB imaging filters are written as TR/TG/TB and L as CV; set **AAVSO
  filter code** (`--aavso-filter`) for photometric filters.
- `readiness.txt` lists the values to type into the VarAstro form and the
  outcome of the checks.

Both files hold the frames the fit used and the raw (not detrended) flux.
The errors are the photometry's, scaled up until the fit's reduced χ² is 1, so
they are never smaller than the real scatter. Wrong camera gain in the FITS
header (`EGAIN`) is the usual reason for errors that are too small.

The readiness report has three levels:

- **Not ready** covers problems that would make a submission wrong:
  - times not in BJD_TDB;
  - no planet name;
  - a detection under 3σ;
  - a depth more than 3σ from the catalogue (wrong or blended star, variable comparison);
  - an O − C more than 3σ from the ephemeris, which is usually a clock or time-system error and not a real timing variation;
  - a check star that dips;
  - neither ingress nor egress observed.
- **Review** covers weaker points:
  - a partial transit;
  - a short baseline;
  - few in-transit points;
  - no check stars;
  - correlated noise;
  - a mid-time or depth that moves with the other flux measurement or with decorrelation;
  - error bars that needed more than 2× scaling.
- **Check yourself** lists what cannot be checked from the data:
  - the capture PC's clock was NTP- or GPS-synced (the time stamps come from it);
  - the star's identity;
  - the observer and filter codes.

  It also recommends reducing a first submission once with HOPS, EXOTIC or
  AstroImageJ, to confirm that the mid-time and depth agree.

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
Known exposure and camera-mode (gain, offset, binning, image size, readout
mode) mismatches are rejected between lights and light darks. The light master
dark is reused for flats only when flat exposure and recorded camera settings
match all its inputs. Otherwise a **master bias** with the flat's gain, offset,
binning and readout mode removes the pedestal (FLATDSRC=BIAS);
with none of these, flat normalization continues without dark/bias subtraction,
with an explicit warning. Each flat is normalized before combining, supporting
varying flat brightness/exposure within a filter. Master-flat headers record
FLATDCOR (MATCHED/PARTIAL/NONE), FLATDSRC, FLATBIAS, DFCOUNT, FLATNORM and FLATVER.
Darks are not scaled unless **dark scaling** is enabled (off by default; needs
biases): each light then uses bias + (dark - bias) x exposure ratio x
2^(temperature difference / 6 C), recorded as DARKSCAL.

**Camera modes (HCG / LCG / HDR) in one run.** Lights may be shot in several
camera modes, e.g. HCG and LCG on an IMX585 camera such as the ATR585M. A
frame's camera mode is its gain, offset, binning and image size, plus the
camera (INSTRUME), readout mode (READOUTM, READMODE) and conversion-gain mode
(HCG, HDR) where a card records them. Gain is compared as a number, so
`GAIN='100'` and `GAIN=100` are one gain.

- **Matching:** darks are grouped by camera mode and exposure, biases by camera
  mode. Each light uses a master dark of its own mode: its own exposure or,
  with dark scaling, the nearest exposure in its mode, scaled with that mode's
  bias. Modes are never mixed, even when HCG and LCG darks share a gain and
  exposure.
- **Missing darks:** a light whose mode has no darks, or none at its exposure,
  stops calibration. The message names the mode and the exposure.
- **Flats:** dark flats, a light dark reused for flats, and the flats' bias
  are matched within the flat's mode, including READOUTM and the mode folder.
- **Mode folders:** SGP with the ASCOM ToupTek driver writes
  READOUTM='Default' whichever conversion gain is set in the driver's own
  dialog, and the mode cannot go in SGP's file names. So put each mode's frames
  in a folder named `HCG`, `LCG` or `HDR` (any case, the whole folder name), at
  any depth:

  ```
  Lights/HCG/R/2s/...      Lights/LCG/R/10s/...     (or Lights/R/HCG/...)
  Darks/HCG/...            Darks/LCG/...
  Bias/HCG/...             Bias/LCG/...
  Flats/HCG/R/...          (a mode folder only when flats differ by mode)
  ```

  - **Where the label comes from:** the nearest mode folder on the path, else
    a header card naming the mode. That card is a READOUTM/READMODE value
    naming HCG, LCG, HDR or high/low conversion gain, an HCG card (false
    means LCG), or a true HDR card. 'Default' names nothing.
  - **Disagreement:** a folder that disagrees with such a card stops
    calibration.
  - **No label:** frames with neither keep matching on their other settings,
    as before.
  - **Other folder inference is unaffected:** frame type (Lights/, Darks/,
    Bias/, Flats/, DarkFlats/) and filter (R/, Ha/, or the FILTER card) still
    come from their own folders and cards. The `2s/`-style folders are not
    read; exposures come from the headers.
  - **Records:** calibrated lights and masters record the label as NEONMODE
    and its source (folder or header) as NEONMSRC. The log lists, for the
    lights and for each master dark and bias, where the labels came from.
  - **Frames outside a mode folder:** when a run has several modes, such a
    light or dark could belong to either mode and is refused. A flat outside a
    mode folder, beside biases of two modes, is normalized without bias
    subtraction, with a warning; put it in `Flats/<mode>/` to have that mode's
    bias subtracted. Flats are matched to lights by filter and night, not by
    mode.
- **Files:** with one camera mode nothing changes (`master_dark.fits`,
  `master_dark_<s>s.fits`, `master_bias.fits`). With several:
  - `master_dark.fits` is the longest exposure of the mode most lights use.
  - Every other master is named with a tag for what tells the modes apart, e.g.
    `master_dark_lcg_60s.fits` or `master_bias_lcg.fits`.
  - `master_bias.fits` belongs to `master_dark.fits`'s mode.
  - Darks of a mode no light uses are listed in the log and not built.
- **Records:** each calibrated light records its master dark (DARKMAST) and,
  with dark scaling, its bias (BIASMAST). With several modes it also records
  its mode tag (CAMMODE).
  - The manifest lists, for each frame, `camera_mode` (the light's own mode
    tag, null when all lights share one mode), `master_dark_used` and
    `master_bias_used`. For the run it lists `camera_modes`: each mode's
    settings, light count, master darks and bias.
  - With several modes the log summarizes each mode's lights and masters.
- **Review and stacking:** a conversion-gain change scales a frame's ADU (the
  same sky reads several times higher in HCG). So frame quality (sky level,
  sky noise, star flux) is compared only among frames of the same filter,
  exposure and camera mode.
  - **Stack-time check:** the test that leaves out frames brighter than their
    group ("a longer exposure than recorded") compares each frame only with
    its own mode. The other-filter check removes each frame's overall scale
    and still spans modes.
  - **Normalization:** each frame is scaled to the reference by its stars'
    flux ratio, and weighted by its noise on that scale, so HCG and LCG frames
    of one filter and exposure stack together.
- **Not per mode:** the bad-pixel mask comes from `master_dark.fits`.
- **Single-master paths:** the single-pass photometry pipeline (`run_pipeline`)
  and the survey build one master dark from all darks, so there darks of
  several modes stop with "Incompatible dark calibration".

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
exposure and camera mode (gain, offset, binning, image size, readout mode), or
calibration stops. Under **Mismatch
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
Hα strength, and full-resolution artistic PNG export. `rgb_linear.fits` preserves
the linear channel cube; `lrgb_stack.fits` is an artistic display product
(header `HABLEND` records the Hα strength it was built with). Scientific FITS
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
