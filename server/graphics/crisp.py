"""Make a large render read as hand-pixelled art at game size.

A 10x box downscale averages fine detail (cracks, pores, cloth weave) into grey
noise and softens the edges between big shapes. ``crisp`` simplifies at twice
the final size first (median), so only shapes that survive at game size are
left, then restores edge and local contrast after the downscale. ``bevel``
adds the 1 px light-from-upper-left rim that makes blocks, planks and figures
look raised.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from .tiling import axes, tile_around

MEDIAN = 5             # at 2x final size: removes detail under ~1 final pixel
LOCAL_CONTRAST = (4, 80)  # UnsharpMask radius/percent: shapes stand apart
EDGE_SHARPEN = (1, 60)    # UnsharpMask radius/percent: crisp shape edges


def _filtered(img: Image.Image, f: Callable[[Image.Image], Image.Image], wrap) -> Image.Image:
    """Apply ``f`` to the RGB channels; with ``wrap`` (True or "x"), as if
    the image tiled along the wrapped axes."""
    rgb = img.convert("RGB")
    if wrap:
        w, h = rgb.size
        t, ox, oy = tile_around(rgb, wrap)
        out = f(t).crop((ox, oy, ox + w, oy + h))
    else:
        out = f(rgb)
    if img.mode == "RGBA":
        out = out.convert("RGBA")
        out.putalpha(img.getchannel("A"))
    return out


def simplify(img: Image.Image, wrap: bool) -> Image.Image:
    return _filtered(img, lambda t: t.filter(ImageFilter.MedianFilter(MEDIAN)), wrap)


def sharpen(img: Image.Image, wrap: bool) -> Image.Image:
    def f(t):
        t = t.filter(ImageFilter.UnsharpMask(*LOCAL_CONTRAST, 0))
        return t.filter(ImageFilter.UnsharpMask(*EDGE_SHARPEN, 0))

    return _filtered(img, f, wrap)


def bevel(img: Image.Image, strength: float, wrap: bool) -> Image.Image:
    """Brighten pixels whose upper-left neighbour is lower (lit edges) and
    darken the opposite ones, from a lightly blurred lightness map."""
    if strength <= 0:
        return img
    height = np.asarray(_filtered(img, lambda t: t.filter(ImageFilter.GaussianBlur(0.7)), wrap).convert("L"),
                        dtype=np.float64)
    wy, wx = axes(wrap)
    padded = np.pad(height, ((1, 0), (0, 0)), mode="wrap" if wy else "edge")
    padded = np.pad(padded, ((0, 0), (1, 0)), mode="wrap" if wx else "edge")
    upper_left = padded[:-1, :-1]
    light = strength * (height - upper_left)
    a = np.asarray(img.convert("RGBA")).astype(np.float64)
    a[..., :3] = np.clip(a[..., :3] + light[..., None], 0, 255)
    out = Image.fromarray(a.astype(np.uint8), "RGBA")
    return out if img.mode == "RGBA" else out.convert(img.mode)
