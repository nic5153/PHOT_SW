"""Empirical sky-noise normalization of RMS navigation images.

The ratio is NOT a Gaussian significance or a variability probability. Source
shot noise, seeing and transparency changes still require time-series vetting.
Only the noise model is spatially interpolated; science pixels are not filtered.
"""
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates

from .alignment import FrameAlignment
from .fitsio import read_fits, write_fits
from .variability import write_rms_preview

NOISE_MAP_VERSION = 1


class UnsupportedResampling(ValueError):
    """Frames were resampled with a kernel the noise model does not describe."""


def _interpolation(header) -> str:
    # Frames aligned before ALNINTP existed were resampled bilinearly.
    return str(header.get('ALNINTP', 'bilinear')).strip().lower()


def require_bilinear(headers) -> None:
    """The phase model sums squared bilinear weights; other kernels correlate noise differently."""
    kernels = [_interpolation(header) for header in headers]
    unsupported = sorted(set(kernels) - {'bilinear'})
    if unsupported:
        count = sum(kernel != 'bilinear' for kernel in kernels)
        raise UnsupportedResampling(
            f"{count}/{len(kernels)} frame(s) were aligned with {', '.join(unsupported)} interpolation; the RMS "
            "noise model assumes bilinear resampling weights, so the noise-normalized RMS is skipped. "
            "Align with a science preset (bilinear) to use it.")


def _tiles(image, size):
    height, width = image.shape
    padded = np.full(((height+size-1)//size*size, (width+size-1)//size*size), np.nan)
    padded[:height, :width] = image
    blocks = padded.reshape(padded.shape[0]//size, size, padded.shape[1]//size, size)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # Masked tiles have no samples.
        return np.nanmedian(blocks, axis=(1, 3)), np.isfinite(blocks).sum(axis=(1, 3))


def _smooth(values, valid, sigma):
    weight = gaussian_filter(valid.astype(float), sigma, mode='nearest')
    numerator = gaussian_filter(np.where(valid, values, 0), sigma, mode='nearest')
    fallback = float(np.median(values[valid])) if valid.any() else 0.0
    return np.divide(numerator, weight, out=np.full_like(values, fallback), where=weight > 1e-6)


def _expand(values, shape, size, order=1):
    yy, xx = np.indices(shape, dtype=np.float32)
    return map_coordinates(values, [yy/size-size//2/size, xx/size-size//2/size],
                           order=order, mode='nearest', prefilter=False)


def _resampling_model(shape, headers, size):
    """Sum squared bilinear weights; also conservatively count geometric coverage."""
    height, width = shape
    yy, xx = np.meshgrid(np.arange(0, height, size)+size//2,
                         np.arange(0, width, size)+size//2, indexing='ij')
    total, count = np.zeros(xx.shape), np.zeros(xx.shape)
    known = 0
    for header in headers:
        if int(header.get('ALNVER', 0)) < 2:
            continue
        known += 1
        transform = FrameAlignment.from_header(header)
        # Includes a fitted affine matrix, which rotation_deg alone ignores.
        sx, sy = transform.oriented_positions(xx, yy, shape)
        fx, fy = sx % 1, sy % 1
        factor = (fx**2+(1-fx)**2)*(fy**2+(1-fy)**2)
        # Every pixel in the tile must be covered; no fractional border coverage.
        margin = (size/2+1)*float(np.abs(np.linalg.inv(transform.linear_map())).sum(axis=1).max())
        covered = (sx >= margin) & (sy >= margin) & (sx < width-1-margin) & (sy < height-1-margin)
        total += np.where(covered, factor, 0)
        count += covered
    factor = np.divide(total, count, out=np.ones_like(total), where=count > 0)
    return factor, count, known


def normalize_rms(reference, rms, headers, coverage=None, tile_size=8):
    """Return RMS/local sky RMS, the sky RMS model and diagnostic provenance.

    Fit the interpolation-phase contribution on star-masked sky tiles, then
    interpolate the remaining local sky variance. This captures sky-level
    changes empirically without rescaling stellar flux or assuming a CCD gain.
    """
    reference, rms = np.asarray(reference), np.asarray(rms)
    if reference.shape != rms.shape or reference.ndim != 2:
        raise ValueError('Reference and RMS images must have matching 2D shapes')
    n = len(headers)
    if n < 3:
        raise ValueError('At least three accepted exposures are needed for an RMS noise model')
    require_bilinear(headers)
    finite = np.isfinite(reference) & np.isfinite(rms) & (rms >= 0)
    if not finite.any():
        raise ValueError('No valid overlapping pixels for the RMS noise model')
    fill = float(np.median(reference[finite]))
    image = np.where(finite, reference, fill).astype(float)
    structure = gaussian_filter(image, 1)-gaussian_filter(image, 12)
    sky = structure[finite]
    median = np.median(sky)
    sigma = max(1.4826*np.median(np.abs(sky-median)), 1e-6)
    sources = maximum_filter((structure > median+5*sigma).astype(np.uint8), size=25) > 0
    q, geometric_count, known = _resampling_model(reference.shape, headers, tile_size)
    minimum = max(3, int(np.ceil(.9*n)))
    if coverage is not None:
        if coverage.shape != rms.shape:
            raise ValueError('Coverage dimensions do not match the RMS image')
        covered = coverage >= minimum
    elif known == n:
        covered = _expand(geometric_count, rms.shape, tile_size, order=0) >= minimum
    else:
        # Legacy/external alignment has no reliable footprint; mask finite
        # interiors and explicitly report that count-based coverage is unknown.
        covered = finite.copy()
        covered[:tile_size] = covered[-tile_size:] = False
        covered[:, :tile_size] = covered[:, -tile_size:] = False
    sky_mask = finite & covered & ~sources
    variance, samples = _tiles(np.where(sky_mask, rms.astype(float)**2, np.nan), tile_size)
    valid = np.isfinite(variance) & (samples >= max(8, tile_size**2//4))
    if valid.sum() < 12:
        raise ValueError('Too little source-free sky to estimate a local RMS noise model')
    # A robust fit separates the periodic interpolation phase from broad sky
    # structure. Missing/unknown transforms use the empirical local model only.
    slope = 0.0
    if known == n:
        x = q-_smooth(q, valid, 5)
        y = variance-_smooth(variance, valid, 5)
        fit = valid.copy()
        for _ in range(4):
            denominator = float(np.sum(x[fit]**2))
            if denominator < 1e-8:
                break
            slope = max(0.0, float(np.sum(x[fit]*y[fit])/denominator))
            residual = y-slope*x
            mid = np.median(residual[fit])
            width = max(1.4826*np.median(np.abs(residual[fit]-mid)), 1e-6)
            fit = valid & (np.abs(residual-mid) < 4*width)
            if fit.sum() < 12:
                slope = 0.0
                break
    baseline = _smooth(variance-slope*q, valid, 1.0)
    model_variance = _expand(baseline+slope*q, rms.shape, tile_size)
    floor = max(float(np.median(variance[valid]))*1e-6, 1e-12)
    model = np.sqrt(np.maximum(model_variance, floor))
    ratio = np.divide(rms, model, out=np.full(rms.shape, np.nan), where=finite & covered)
    model[~finite | ~covered] = np.nan
    metadata = {
        'version': NOISE_MAP_VERSION, 'method': 'star_masked_local_sky_with_bilinear_phase',
        'units': 'RMS / local sky RMS', 'frame_count': n, 'minimum_coverage': minimum,
        'coverage_known': coverage is not None or known == n,
        'alignment_models': known, 'tile_size': tile_size, 'phase_variance_coefficient': slope,
        'interpretation': ('A value near 1 is typical sky scatter. Elevated stellar values can also reflect '
                          'shot noise, seeing or transparency. This is not sigma significance or proof of '
                          'variability; confirm with individual-exposure differential light curves.'),
    }
    return ratio.astype(np.float32), model.astype(np.float32), metadata


def write_noise_products(output_dir: Path, reference, rms, paths, header, coverage=None):
    headers = [fits.getheader(path) for path in paths]
    ratio, noise, metadata = normalize_rms(reference, rms, headers, coverage)
    ratio_path, noise_path = output_dir/'variability_noise_ratio.fits', output_dir/'variability_sky_noise.fits'
    h = header.copy()
    h['RMSNVER'] = NOISE_MAP_VERSION
    h['BUNIT'] = 'ratio'
    h['HISTORY'] = 'RMS divided by star-masked local sky noise; diagnostic only, not significance.'
    write_fits(ratio_path, ratio, h)
    h['BUNIT'] = 'ADU'
    write_fits(noise_path, noise, h)
    preview = write_rms_preview(ratio, [], output_dir/'variability_noise_ratio_preview.png')
    return {'variability_noise_ratio': str(ratio_path.resolve()),
            'variability_noise_preview': str(preview.resolve()),
            'variability_sky_noise': str(noise_path.resolve()), 'variability_noise': metadata}


def refresh_noise_products(output_dir, log=print, progress=lambda _: None):
    from .preprocessing import _load_calibration_manifest, _write_calibration_manifest
    manifest = _load_calibration_manifest(Path(output_dir)) or {}
    if not manifest.get('aligned_stack') or not manifest.get('variability_rms'):
        raise ValueError('Prepare the reference field after reviewing exposures first')
    reference, header = read_fits(Path(manifest['aligned_stack']))
    rms, _ = read_fits(Path(manifest['variability_rms']))
    paths = [Path(f['aligned']) for f in manifest['frames'] if f.get('included', True)]
    progress(.1)
    log('Updating noise-normalized RMS from existing reference products')
    try:
        products = write_noise_products(Path(output_dir), reference, rms, paths, header)
    except UnsupportedResampling as exc:
        log(f'Noise-normalized RMS skipped: {exc}')
        products = {'variability_noise': {'status': 'unavailable', 'reason': str(exc)}}
    progress(.9)
    manifest.update(products)
    _write_calibration_manifest(Path(output_dir), manifest)
    progress(1)
    return manifest
