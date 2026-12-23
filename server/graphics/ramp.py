"""Colour ramps: quantize each material to a few same-hue shades of the palette.

Hand-pixelled walls of the AGA era drew a material from one ramp, a handful of
shades of one hue family from dark to light, with ordered dither between the
steps. Quantizing a neutral grey render to a mixed palette instead flips
pixels between equally close families (blue slate, brown umber) and gives a
camouflage mottle. Here the image's hues are grouped first (one group, or two
when it clearly holds two materials, e.g. moss on stone), each group gets one
hue anchor from the palette and a ramp of up to ``n`` shades around it, and
every pixel is quantized within its group's ramp only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage

from .palette import quantize, srgb_to_oklab
from .tiling import axes

# Weight of hue distance against lightness distance when picking ramp shades:
# high, so a ramp stays in one family even if another fits a lightness better.
HUE_WEIGHT = 20.0
# Two hue groups only if their centres are this far apart in OKLab a/b and the
# smaller one holds at least MIN_SHARE of the pixels.
HUE_SPLIT = 0.05
MIN_SHARE = 0.15
# Lightness weight when picking the hue anchor: it must sit near the group's
# median lightness, or a near-black or near-white colour with a faint cast
# (e.g. a warm void) decides the hue of a neutral grey material.
ANCHOR_LIGHTNESS = 0.15
_ITER = 20


def _kmeans_ab(ab: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(ab[:, 0] + ab[:, 1])
    centres = np.stack([ab[order[int((i + 0.5) * len(ab) / k)]] for i in range(k)])
    for _ in range(_ITER):
        assign = ((ab[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        new = np.stack([ab[assign == j].mean(0) if (assign == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, assign


def hue_groups(lab: np.ndarray, hues: Optional[int]) -> np.ndarray:
    """Group centres (k, 2) in OKLab a/b. ``hues`` None = 1 or 2, decided by the image."""
    ab = lab[:, 1:]
    if hues == 1 or (hues is None and len(ab) < 8):
        return ab.mean(0, keepdims=True)
    k = hues or 2
    centres, assign = _kmeans_ab(ab, k)
    if hues is None:
        share = np.bincount(assign, minlength=2) / len(assign)
        if np.linalg.norm(centres[0] - centres[1]) < HUE_SPLIT or share.min() < MIN_SHARE:
            return ab.mean(0, keepdims=True)
    return centres


def build(lab: np.ndarray, palette: np.ndarray, n: int, centre: np.ndarray) -> np.ndarray:
    """Up to ``n`` palette colours spanning the lightness of ``lab`` pixels,
    all near one hue anchor: the palette colour closest to ``centre``."""
    pal = srgb_to_oklab(palette)
    med = float(np.median(lab[:, 0]))
    anchor = pal[np.argmin(((pal[:, 1:] - centre) ** 2).sum(1) + ANCHOR_LIGHTNESS * (pal[:, 0] - med) ** 2), 1:]
    lo, hi = np.percentile(lab[:, 0], [1, 99])
    hue_cost = HUE_WEIGHT * ((pal[:, 1:] - anchor) ** 2).sum(1)
    picks = {int(np.argmin((pal[:, 0] - t) ** 2 + hue_cost)) for t in np.linspace(lo, hi, n)}
    idx = sorted(picks, key=lambda i: pal[i, 0])
    return palette[idx]


def apply(
    rgb: np.ndarray,
    palette: np.ndarray,
    n: int,
    hues: Optional[int],
    dither: str,
    strength: float,
    wrap: bool,
    opaque: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Quantize ``rgb`` (H, W, 3) so each hue group uses only its own ramp."""
    h, w, _ = rgb.shape
    lab = srgb_to_oklab(rgb)
    sample = lab[opaque] if opaque is not None and opaque.any() else lab.reshape(-1, 3)
    centres = hue_groups(sample, hues)
    if len(centres) == 1:
        return quantize(rgb, build(sample, palette, n, centres[0]), dither, strength, wrap)

    labels = ((lab[..., 1:][:, :, None] - centres[None, None]) ** 2).sum(-1).argmin(-1)
    # Smooth the group map so single pixels don't hop between materials.
    wy, wx = axes(wrap)
    padded = np.pad(labels, ((1, 1), (0, 0)), mode="wrap" if wy else "edge")
    padded = np.pad(padded, ((0, 0), (1, 1)), mode="wrap" if wx else "edge")
    labels = ndimage.median_filter(padded, size=3)[1:-1, 1:-1]
    sample_labels = labels[opaque] if opaque is not None and opaque.any() else labels.reshape(-1)
    share = np.bincount(sample_labels, minlength=len(centres)) / max(len(sample_labels), 1)
    out = np.zeros_like(rgb)
    for g, c in enumerate(centres):
        members = sample[sample_labels == g]
        if not len(members):
            continue
        k = max(2, int(round(n * share[g])))
        q = quantize(rgb, build(members, palette, k, c), dither, strength, wrap)
        out[labels == g] = q[labels == g]
    return out
