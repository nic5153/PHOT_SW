from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image


FILTER_ALIASES = {
    "L": "L",
    "LUM": "L",
    "LUMINANCE": "L",
    "R": "R",
    "RED": "R",
    "G": "G",
    "GREEN": "G",
    "B": "B",
    "BLUE": "B",
}


def normalize_filter_name(value: object | None) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "", str(value or "")).upper()
    return FILTER_ALIASES.get(text, text or "UNKNOWN")


def infer_filter_name(path: Path, header: fits.Header | None = None) -> str:
    if header is not None:
        for key in ("FILTER", "FILTERNAME", "FILT"):
            if key in header and str(header[key]).strip():
                return normalize_filter_name(header[key])
    for part in reversed(path.parts):
        normalized = normalize_filter_name(part)
        if normalized in FILTER_ALIASES.values():
            return normalized
    return "UNKNOWN"


def _stretch(data: np.ndarray) -> np.ndarray:
    finite = np.asarray(data, dtype=np.float64)
    valid = finite[np.isfinite(finite)]
    if valid.size == 0:
        return np.zeros(finite.shape, dtype=np.float32)
    low, high = np.percentile(valid, (1.0, 99.7))
    if high <= low:
        return np.zeros(finite.shape, dtype=np.float32)
    scaled = np.clip((finite - low) / (high - low), 0.0, 1.0)
    return np.asarray(np.arcsinh(8.0 * scaled) / np.arcsinh(8.0), dtype=np.float32)


def write_lrgb_preview(
    channel_stacks: dict[str, np.ndarray],
    path: Path,
) -> tuple[Path | None, np.ndarray | None]:
    """Write an RGB preview, optionally modulated by a luminance channel."""
    if not all(channel in channel_stacks for channel in ("R", "G", "B")):
        return None, None
    rgb = np.stack([_stretch(channel_stacks[channel]) for channel in ("R", "G", "B")], axis=-1)
    if "L" in channel_stacks:
        luminance = _stretch(channel_stacks["L"])
        rgb_luminance = np.maximum(np.mean(rgb, axis=-1), 0.06)
        rgb = rgb * ((0.25 + 0.75 * luminance) / rgb_luminance)[..., None]
    rgb = np.nan_to_num(np.clip(rgb, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb * 255.0, dtype=np.uint8), "RGB").save(path)
    return path, np.moveaxis(rgb, -1, 0)
