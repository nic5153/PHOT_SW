from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter, minimum_filter, affine_transform
from scipy.ndimage import shift as nd_shift
from scipy.spatial import cKDTree


# Version 3 searches every camera rotation, not just 0/180 +/- 2 degrees.
ALIGNMENT_VERSION = 3
COARSE_STEP_DEG = 1.0
COARSE_SOURCES = 120
COARSE_CANDIDATES = 6
# More stars than the coarse vote uses: the refinement benefits, the vote's
# N^2 cost does not grow.
REGISTRATION_SOURCES = 250
# Cross-validated on multi-night data, an affine fit (scale + shear) cut the
# median registration residual from ~0.41 to ~0.28 px; it needs enough stars.
AFFINE_MIN_MATCHES = 12
AFFINE_MAX_SCALE_CHANGE = 0.02
AFFINE_KEYS = ("ALNM11", "ALNM12", "ALNM21", "ALNM22")


@dataclass(frozen=True)
class FrameAlignment:
    """Rotate the calibrated detector image, then translate onto the reference.

    ``meridian_flipped`` marks a ~180 degree rotation; ``rotation_deg`` is the
    remaining roll in (-90, 90], so any camera angle can be represented.
    ``matrix`` optionally replaces the pure rotation with a fitted affine map
    (row-major xy, applied after the flip about the image centre), which also
    absorbs the small scale and shear differences between nights.
    """
    shift_x: float = 0.0
    shift_y: float = 0.0
    meridian_flipped: bool = False
    score: float | None = None
    orientation_ratio: float | None = None
    reliable: bool = True
    rotation_deg: float = 0.0
    matches: int | None = None
    residual_px: float | None = None
    matrix: tuple[float, float, float, float] | None = None

    def linear_map(self) -> np.ndarray:
        """2x2 xy map from the (flipped) detector frame onto the reference."""
        if self.matrix is not None:
            return np.asarray(self.matrix, dtype=float).reshape(2, 2)
        return _rotation(self.rotation_deg)

    def oriented_positions(self, x, y, shape: tuple[int, int]):
        """Positions in the (flipped, if any) detector frame that land on reference pixels x, y.

        Vectorized; use this rather than re-deriving geometry from
        rotation_deg, which ignores a fitted affine matrix.
        """
        center_x, center_y = (shape[1]-1)/2, (shape[0]-1)/2
        inverse = np.linalg.inv(self.linear_map())
        dx = np.asarray(x, dtype=float) - self.shift_x - center_x
        dy = np.asarray(y, dtype=float) - self.shift_y - center_y
        return (inverse[0, 0]*dx + inverse[0, 1]*dy + center_x,
                inverse[1, 0]*dx + inverse[1, 1]*dy + center_y)

    def detector_position(self, x: float, y: float, shape: tuple[int, int]) -> tuple[float, float]:
        x, y = self.oriented_positions(x, y, shape)
        if self.meridian_flipped:
            x, y = shape[1] - 1 - x, shape[0] - 1 - y
        return float(x), float(y)

    def write_header(self, header, enabled: bool = True):
        result = header.copy()
        result["ALNVER"] = ALIGNMENT_VERSION
        result["ALNEN"] = enabled
        result["MERFLIP"] = self.meridian_flipped
        result["ALNSDX"] = self.shift_x
        result["ALNSDY"] = self.shift_y
        result["ALNOK"] = self.reliable
        result["ALNROT"] = self.rotation_deg
        for key, value in (("ALNSCORE", self.score), ("ALNRATIO", self.orientation_ratio),
                           ("ALNNMAT", self.matches), ("ALNRESID", self.residual_px)):
            if value is not None:
                result[key] = value
        result["ALNMODEL"] = "affine" if self.matrix is not None else "rigid"
        for key in AFFINE_KEYS:
            result.remove(key, ignore_missing=True)
        if self.matrix is not None:
            for key, value in zip(AFFINE_KEYS, self.matrix):
                result[key] = float(value)
        return result

    @classmethod
    def from_header(cls, header):
        matches = header.get("ALNNMAT")
        matrix = (tuple(float(header[key]) for key in AFFINE_KEYS)
                  if all(key in header for key in AFFINE_KEYS) else None)
        return cls(float(header.get("ALNSDX", 0)), float(header.get("ALNSDY", 0)),
                   bool(header.get("MERFLIP", False)), header.get("ALNSCORE"),
                   header.get("ALNRATIO"), bool(header.get("ALNOK", True)),
                   float(header.get("ALNROT", 0)),
                   int(matches) if matches is not None else None, header.get("ALNRESID"), matrix)

    def describe(self) -> str:
        orientation = "180 deg (meridian flip)" if self.meridian_flipped else "0 deg"
        details = f"orientation={orientation}, residual rotation={self.rotation_deg:+.3f} deg"
        if self.matrix is not None:
            details += f", model=affine (scale {np.sqrt(abs(np.linalg.det(self.linear_map()))):.5f})"
        if self.matches is not None:
            details += f", matched stars={self.matches}"
        if self.residual_px is not None:
            details += f", fit residual={self.residual_px:.2f} px"
        if self.orientation_ratio is not None:
            details += f", runner-up ratio={self.orientation_ratio:.1f}"
        return details


@lru_cache(maxsize=8)
def _registration_taper(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    taper_y = np.hanning(height).astype(np.float32)
    taper_x = np.hanning(width).astype(np.float32)
    return taper_y[:, None] * taper_x[None, :]


def _structure_image(data: np.ndarray) -> np.ndarray:
    """Retain compact stellar structure while suppressing broad flat residuals."""
    data = np.asarray(data, dtype=np.float32)
    finite = np.isfinite(data)
    median = float(np.median(data[finite])) if finite.any() else 0.0
    image = np.where(finite, data, median)
    image = image - gaussian_filter(image, sigma=8.0)
    image = np.clip(image, 0.0, None)
    if not finite.all():
        # The blank border of an aligned frame leaves a high-pass step that
        # would otherwise be detected as a line of false stars.
        image[maximum_filter((~finite).astype(np.uint8), size=25) > 0] = 0.0
    return image


def _registration_image(data: np.ndarray) -> np.ndarray:
    """Tapered structure image for phase correlation."""
    image = _structure_image(data)
    return image * _registration_taper(image.shape)


@dataclass(frozen=True)
class TranslationReference:
    shape: tuple[int, int]
    spectrum: np.ndarray
    sources: np.ndarray | None = None
    saturated: np.ndarray | None = None


def prepare_translation_reference(reference: np.ndarray) -> TranslationReference:
    """Precompute registration work shared by every frame in a sequence."""
    structure = _structure_image(reference)
    # Detect on the untapered image: the taper gradient biases centroids.
    sources, saturated = _registration_sources(structure)
    return TranslationReference(
        shape=reference.shape,
        spectrum=rfft2(structure * _registration_taper(structure.shape), workers=-1),
        sources=sources,
        saturated=saturated,
    )


def _gaussian_peak_offset(before: float, center: float, after: float) -> float:
    """Estimate a subpixel offset from three samples around a positive peak."""
    before_log, center_log, after_log = np.log(
        np.maximum([before, center, after], 1e-12)
    )
    curvature = before_log - 2.0 * center_log + after_log
    if abs(curvature) < 1e-12:
        return 0.0
    return float(
        np.clip(0.5 * (before_log - after_log) / curvature, -0.5, 0.5)
    )


def estimate_translation(
    reference: np.ndarray | TranslationReference,
    moving: np.ndarray,
) -> tuple[float, float]:
    """Return the x/y shift that maps moving image pixels onto the reference."""
    prepared = (
        reference
        if isinstance(reference, TranslationReference)
        else prepare_translation_reference(reference)
    )
    if prepared.shape != moving.shape:
        raise ValueError("Reference and moving image shapes do not match")
    mov = _registration_image(moving)
    shift_x, shift_y, _ = _phase_translation(prepared, rfft2(mov, workers=-1))
    return shift_x, shift_y


def _phase_translation(prepared: TranslationReference, spectrum: np.ndarray) -> tuple[float, float, float]:
    cross_power = prepared.spectrum * np.conj(spectrum)
    denominator = np.abs(cross_power)
    cross_power = np.divide(
        cross_power,
        denominator,
        out=np.zeros_like(cross_power),
        where=denominator > 1e-12,
    )
    correlation = np.abs(irfft2(cross_power, s=prepared.shape, workers=-1))
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), prepared.shape)
    peak = float(correlation[peak_y, peak_x])
    score = peak / max(float(np.sqrt(np.mean(correlation**2))), 1e-12)
    height, width = prepared.shape
    offset_x = _gaussian_peak_offset(
        correlation[peak_y, (peak_x - 1) % width],
        correlation[peak_y, peak_x],
        correlation[peak_y, (peak_x + 1) % width],
    )
    offset_y = _gaussian_peak_offset(
        correlation[(peak_y - 1) % height, peak_x],
        correlation[peak_y, peak_x],
        correlation[(peak_y + 1) % height, peak_x],
    )
    if peak_x > width // 2:
        peak_x -= width
    if peak_y > height // 2:
        peak_y -= height
    return float(peak_x + offset_x), float(peak_y + offset_y), score


def estimate_alignment(
    reference: np.ndarray | TranslationReference,
    moving: np.ndarray,
    log: Callable[[str], None] | None = None,
) -> FrameAlignment:
    """Match stars at any camera rotation, including meridian flips.

    Re-mounting or rotating the camera between nights commonly changes the
    sky angle by several degrees, so the search covers the full circle.
    """
    prepared = reference if isinstance(reference, TranslationReference) else prepare_translation_reference(reference)
    if prepared.shape != moving.shape:
        raise ValueError("Reference and moving image shapes do not match")
    points, points_saturated = _registration_sources(_structure_image(moving))
    reference_points = prepared.sources
    if reference_points is None or min(len(points), len(reference_points)) < 3:
        if log:
            log(f"alignment: too few stars to match ({len(points)} in frame, "
                f"{0 if reference_points is None else len(reference_points)} in reference)")
        return FrameAlignment(reliable=False, score=0.0, matches=0)
    best, runner_up, candidates = _match_rigid(reference_points, points, prepared.shape)
    score, count, error, rotation, shift = best
    if count == 0:
        if log:
            log(f"alignment: no consistent star pattern among {candidates} rotation candidate(s)")
        return FrameAlignment(reliable=False, score=0.0, matches=0)
    height, width = prepared.shape
    linear, model = rotation, "rigid"
    affine = _refine_affine(reference_points, points, rotation, shift, prepared.shape,
                            prepared.saturated, points_saturated)
    if affine is not None and affine[3] <= error:
        linear, shift, count, error = affine
        model = "affine"
    angle = float(np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1])))
    flipped = abs(angle) > 90
    residual_roll = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
    # A meridian flip is a 180 degree rotation (-I), so the residual map is -linear.
    residual_map = -linear if flipped else linear
    ratio = min(score/max(runner_up[0], 1e-12), 1e6)
    overlap = max(0, width-abs(shift[0])) * max(0, height-abs(shift[1])) / (height*width)
    minimum = max(3, min(8, int(np.ceil(min(len(points),len(reference_points))*.15))))
    reliable = count >= minimum and error <= 2 and ratio >= 1.5 and overlap >= .5
    if log:
        log(f"alignment: {len(points)} frame / {len(reference_points)} reference stars, "
            f"{candidates} rotation candidate(s); best rotation {angle:+.2f} deg, {model} fit, "
            f"{count} matched (need {minimum}), median residual {error:.2f} px"
            + (f" (rigid {best[2]:.2f} px)" if model == "affine" else "")
            + f", runner-up ratio {ratio:.1f} (need 1.5), overlap {overlap:.0%}"
            + ("" if reliable else " -> UNRELIABLE"))
    matrix = tuple(float(value) for value in residual_map.ravel()) if model == "affine" else None
    return FrameAlignment(float(shift[0]), float(shift[1]), flipped, score, ratio,
                          bool(reliable), residual_roll, count, error, matrix)


def _refine_affine(reference, points, rotation, shift, shape, reference_saturated=None, points_saturated=None):
    """Least-squares affine fit seeded by the rigid solution.

    Returns (matrix, shift, matches, median residual) in the same
    reference = A (p - centre) + centre + shift convention, or None when too
    few stars match or the fit departs implausibly from a rotation. Pairs
    with a saturated (flat-topped) star are left out of the fit and the
    residual whenever enough unsaturated pairs remain.
    """
    center = (np.asarray(shape[::-1], dtype=float) - 1) / 2
    tree = cKDTree(reference)
    reference_saturated = np.zeros(len(reference), bool) if reference_saturated is None else reference_saturated
    points_saturated = np.zeros(len(points), bool) if points_saturated is None else points_saturated

    def unsaturated(keep, ids):
        clean = keep[~(points_saturated[keep] | reference_saturated[ids[keep]])]
        return clean if len(clean) >= AFFINE_MIN_MATCHES else keep

    matrix, translation = np.asarray(rotation, dtype=float), np.asarray(shift, dtype=float)
    for tolerance in (3.0, 2.0, 2.0):
        transformed = (points - center) @ matrix.T + center + translation
        distances, ids = tree.query(transformed)
        order = np.argsort(distances)
        _, first = np.unique(ids[order], return_index=True)
        keep = order[first]
        keep = keep[distances[keep] < tolerance]
        if len(keep) < AFFINE_MIN_MATCHES:
            return None
        keep = unsaturated(keep, ids)
        source, target = points[keep] - center, reference[ids[keep]] - center
        design = np.column_stack([source, np.ones(len(source))])
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residuals = np.linalg.norm(design @ coefficients - target, axis=1)
        # One robust pass: drop mismatches before the final coefficients.
        good = residuals < max(3.0 * float(np.median(residuals)), 0.75)
        if good.sum() < AFFINE_MIN_MATCHES:
            return None
        coefficients, *_ = np.linalg.lstsq(design[good], target[good], rcond=None)
        matrix, translation = coefficients[:2].T, coefficients[2]
    singular = np.linalg.svd(matrix, compute_uv=False)
    if np.linalg.det(matrix) <= 0 or np.any(np.abs(singular - 1) > AFFINE_MAX_SCALE_CHANGE):
        return None
    transformed = (points - center) @ matrix.T + center + translation
    distances, ids = tree.query(transformed)
    order = np.argsort(distances)
    _, first = np.unique(ids[order], return_index=True)
    inliers = order[first]
    inliers = inliers[distances[inliers] < 2.5]
    if len(inliers) < AFFINE_MIN_MATCHES:
        return None
    return matrix, translation, int(len(inliers)), float(np.median(distances[unsaturated(inliers, ids)]))


def _registration_sources(structure: np.ndarray) -> np.ndarray:
    # Detect on a 3x3 median so hot pixels and cosmic rays cannot crowd real
    # stars out of the brightest-source list; centroid on the unfiltered image.
    smooth = gaussian_filter(median_filter(structure, size=3), 1.0)
    noise = max(float(1.4826*np.median(np.abs(smooth-np.median(smooth)))), 1e-6)
    threshold = max(float(np.median(smooth)+6*noise), float(np.max(smooth))*.005)
    peaks = (smooth == maximum_filter(smooth, 9)) & (smooth > threshold)
    peaks[:6] = peaks[-6:] = False
    peaks[:, :6] = peaks[:, -6:] = False
    yy, xx = np.nonzero(peaks)
    height, width = structure.shape
    candidates = []
    for index in np.argsort(smooth[yy, xx])[::-1][:4 * REGISTRATION_SOURCES]:
        x, y = xx[index], yy[index]
        stamp = structure[y-4:y+5, x-4:x+5].astype(float)
        weights = np.maximum(stamp-np.median(stamp), 0)
        total = weights.sum()
        if total <= 0 or weights.max()/total > .55:
            continue  # Reject isolated hot pixels, which stay fixed across a flip.
        sy, sx = np.indices(stamp.shape)
        cx, cy = np.sum(sx*weights)/total, np.sum(sy*weights)/total
        # Saturated stars share the same clipped peak, so ranking them by peak
        # made "the brightest N" an arbitrary, frame-dependent subset. They
        # are the brightest stars, so they lead, ordered by integrated flux;
        # the rest keep peak order, which favours compact stars over the
        # nebular knots that flux ranking would promote.
        saturated = _flat_topped(stamp)
        flux = float(structure[max(0, y-7):min(height, y+8), max(0, x-7):min(width, x+8)].sum())
        candidates.append((saturated, flux if saturated else float(smooth[y, x]), x-4+cx, y-4+cy))
    candidates.sort(key=lambda item: item[:2], reverse=True)
    kept = candidates[:REGISTRATION_SOURCES]
    return (np.asarray([(x, y) for _, _, x, y in kept], dtype=float).reshape(-1, 2),
            np.asarray([saturated for saturated, *_ in kept], dtype=bool))


def _flat_topped(stamp: np.ndarray) -> bool:
    """Saturated cores are clipped flat; their centroids are less precise.

    Six pixels within 3% of the peak: a star centred on a pixel corner has
    four nearly equal top pixels, a clipped core has many more.
    """
    return int(np.sum(stamp >= 0.97 * stamp.max())) >= 6


def select_reference_index(images) -> int:
    """Choose the earliest frame in the dominant matching field of a small sample."""
    catalogs = []
    shape = None
    for image in images:
        if shape is None:
            shape = image.shape
        if image.shape != shape:
            raise ValueError("Reference and moving image shapes do not match")
        catalogs.append(_registration_sources(_structure_image(image))[0])
    votes = np.zeros(len(catalogs), dtype=int)
    for i, reference in enumerate(catalogs):
        for j in range(i+1, len(catalogs)):
            points = catalogs[j]
            if min(len(reference), len(points)) < 3:
                continue
            best, runner_up, _ = _match_rigid(reference, points, shape)
            minimum = max(3, min(8, int(np.ceil(min(len(reference),len(points))*.15))))
            if best[1] >= minimum and best[2] <= 2 and best[0] >= 1.5*runner_up[0]:
                votes[i] += 1
                votes[j] += 1
    return int(np.argmax(votes)) if len(votes) else 0


_NO_MATCH = (0.0, 0, float("inf"), np.eye(2), np.zeros(2))


def _rotation(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def _coarse_rotation_candidates(reference, points, center, cell):
    """Vote for (rotation, shift) over the full circle using every star pair.

    For each trial rotation about the image centre, the true shift appears as
    a dense cluster of reference-minus-moving offsets. Brightness rankings
    differ between filters and nights, so all detected stars take part.
    Four half-cell grid phases keep a cluster from being split across bins.
    """
    reference = reference[:COARSE_SOURCES]
    centred = points[:COARSE_SOURCES] - center
    # Offsets are bounded by the image diagonal, which bounds the histogram.
    half_span = int(np.ceil(2 * np.hypot(*center) / cell)) + 2
    span = 2 * half_span
    votes = []
    for angle in np.arange(-180.0, 180.0, COARSE_STEP_DEG):
        moved = centred @ _rotation(angle).T + center
        offsets = (reference[:, None, :] - moved[None, :, :]).reshape(-1, 2)
        scaled = offsets / cell
        best_count, best_offset = 0, None
        for phase in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
            bins = np.floor(scaled + phase).astype(np.int64) + half_span
            valid = np.all((bins >= 0) & (bins < span), axis=1)
            keys = bins[valid, 1] * span + bins[valid, 0]
            counts = np.bincount(keys, minlength=span * span)
            winner = int(np.argmax(counts))
            if counts[winner] > best_count:
                best_count = int(counts[winner])
                best_offset = offsets[valid][keys == winner].mean(axis=0)
        if best_count >= 3:
            votes.append((best_count, float(angle), best_offset))
    votes.sort(key=lambda vote: vote[0], reverse=True)
    chosen = []
    for vote in votes:
        if all(abs((vote[1] - other[1] + 180) % 360 - 180) > 3 * COARSE_STEP_DEG for other in chosen):
            chosen.append(vote)
            if len(chosen) == COARSE_CANDIDATES:
                break
    return chosen


def _refine_rigid(reference, points, tree, center, angle, shift, cell):
    """Iterative one-to-one rigid fit: reference = R (p - centre) + centre + shift."""
    rotation, translation = _rotation(angle), np.asarray(shift, dtype=float)
    best = _NO_MATCH
    for iteration in range(8):
        transformed = (points - center) @ rotation.T + center + translation
        distances, ids = tree.query(transformed)
        order = np.argsort(distances)
        _, first = np.unique(ids[order], return_index=True)
        keep = order[first]
        tolerance = cell if iteration < 2 else max(2.5, cell / 2 ** (iteration - 1))
        keep = keep[distances[keep] < tolerance]
        if len(keep) < 3:
            break
        source, target = points[keep] - center, reference[ids[keep]] - center
        source_center, target_center = source.mean(axis=0), target.mean(axis=0)
        u, _, vt = np.linalg.svd((source-source_center).T @ (target-target_center))
        parity = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rotation = vt.T @ np.diag([1.0, parity]) @ u.T
        translation = target_center - rotation @ source_center
        residuals = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
        inliers = residuals < 2.5
        count = int(np.sum(inliers))
        if count >= 3:
            error = float(np.median(residuals[inliers]))
            score = count/(1+error)
            if score > best[0]:
                best = (score, count, error, rotation.copy(), translation.copy())
    return best


def _match_rigid(reference: np.ndarray, points: np.ndarray, shape: tuple[int, int]):
    """Return the best rigid solution, the best distinct alternative, and the candidate count."""
    center = (np.asarray(shape[::-1], dtype=float) - 1) / 2
    cell = max(6.0, min(40.0, np.hypot(*shape) * .008))
    tree = cKDTree(reference)
    results = [
        _refine_rigid(reference, points, tree, center, angle, offset, cell)
        for _, angle, offset in _coarse_rotation_candidates(reference, points, center, cell)
    ]
    results = sorted((item for item in results if item[1]), key=lambda item: item[0], reverse=True)
    if not results:
        return _NO_MATCH, _NO_MATCH, 0
    best = results[0]
    best_angle = np.degrees(np.arctan2(best[3][1, 0], best[3][0, 0]))
    def distinct(item):
        angle = np.degrees(np.arctan2(item[3][1, 0], item[3][0, 0]))
        return (abs((angle - best_angle + 180) % 360 - 180) > 2
                or np.hypot(*(item[4] - best[4])) > cell)
    runner_up = next((item for item in results[1:] if distinct(item)), _NO_MATCH)
    return best, runner_up, len(results)


INTERPOLATIONS = ("bilinear", "cubic")


def _output_to_input(alignment: FrameAlignment, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(y, x) matrix and offset mapping aligned pixels back into the oriented frame."""
    forward_xy = alignment.linear_map()
    forward_yx = forward_xy[::-1, ::-1]  # swap both axes: (x, y) -> (y, x)
    inverse_yx = np.linalg.inv(forward_yx)
    center = (np.asarray(shape) - 1) / 2
    offset = center - inverse_yx @ (center + np.asarray([alignment.shift_y, alignment.shift_x]))
    return inverse_yx, offset


def _cubic_resample(image: np.ndarray, matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Interpolating cubic spline, clamped to the local pixel range.

    Sharper than bilinear (less star blur and less correlated noise), with
    the overshoot around bright stars clamped to the neighbouring pixels.
    """
    finite = np.isfinite(image)
    filled = np.asarray(image if finite.all() else np.where(finite, image, np.median(image[finite])), dtype=np.float32)
    result = affine_transform(filled, matrix, offset=offset, order=3, mode="nearest", prefilter=True, output=np.float32)
    low = affine_transform(minimum_filter(filled, size=3), matrix, offset=offset, order=0, mode="nearest", output=np.float32)
    high = affine_transform(maximum_filter(filled, size=3), matrix, offset=offset, order=0, mode="nearest", output=np.float32)
    np.clip(result, low, high, out=result)
    coverage = affine_transform(finite.astype(np.float32), matrix, offset=offset, order=1,
                                mode="constant", cval=0.0, prefilter=False, output=np.float32)
    result[coverage < 0.999] = np.nan
    return result


def apply_alignment(data: np.ndarray, alignment: FrameAlignment, interpolation: str = "bilinear") -> np.ndarray:
    """Resample a calibrated detector frame onto the reference grid.

    "bilinear" is the default for science presets: the variability noise
    model is calibrated for its interpolation weights. "cubic" is sharper
    and suits imaging stacks. Record the choice in ALNINTP.
    """
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"Unsupported interpolation: {interpolation}")
    oriented = data[::-1, ::-1] if alignment.meridian_flipped else data
    if interpolation == "cubic":
        return _cubic_resample(oriented, *_output_to_input(alignment, data.shape))
    if alignment.matrix is not None or abs(alignment.rotation_deg) > 1e-8:
        inverse_yx, offset = _output_to_input(alignment, data.shape)
        return affine_transform(oriented, inverse_yx, offset=offset, order=1,
                                mode="constant", cval=np.nan, prefilter=False)
    return apply_translation(oriented, alignment.shift_x, alignment.shift_y)


def apply_translation(data: np.ndarray, shift_x: float, shift_y: float) -> np.ndarray:
    rounded_x = int(round(shift_x))
    rounded_y = int(round(shift_y))
    if abs(shift_x - rounded_x) < 1e-8 and abs(shift_y - rounded_y) < 1e-8:
        output = np.full_like(data, np.nan)
        height, width = data.shape
        source_x0 = max(0, -rounded_x)
        source_x1 = min(width, width - rounded_x)
        source_y0 = max(0, -rounded_y)
        source_y1 = min(height, height - rounded_y)
        target_x0 = max(0, rounded_x)
        target_x1 = min(width, width + rounded_x)
        target_y0 = max(0, rounded_y)
        target_y1 = min(height, height + rounded_y)
        output[target_y0:target_y1, target_x0:target_x1] = data[
            source_y0:source_y1, source_x0:source_x1
        ]
        return output
    return nd_shift(
        data,
        shift=(shift_y, shift_x),
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
