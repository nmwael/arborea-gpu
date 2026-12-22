"""Crop -> downscale -> palette quantize, shared by every graphics endpoint."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from . import palette as pal
from .resample import bust_crop, downscale
from .schemas import PostOptions


class PostprocessError(ValueError):
    pass


def load_palette(post: PostOptions) -> Optional[np.ndarray]:
    try:
        if post.palette is not None:
            return pal.parse_hex(post.palette)
        if post.palette_gpl is not None:
            return pal.parse_gpl(post.palette_gpl)
    except pal.PaletteError as e:
        raise PostprocessError(str(e)) from e
    return None


# Floyd-Steinberg is a sequential per-pixel loop in Python (~4 s at 512x512).
# It's meant for final game-size images; bigger ones should use bayer.
FS_MAX_PIXELS = 512 * 512


def check_size(post: PostOptions, source: tuple[int, int], tileable: bool, crop: str) -> None:
    """Fail fast on a post block that can't apply to a ``source``-sized image."""
    w, h = source
    if crop == "bust":
        w = h = min(w, h)
    final = (int(post.size[0]), int(post.size[1])) if post.size is not None else (w, h)
    if final[0] > w or final[1] > h:
        raise PostprocessError(f"size {final} is larger than the image ({w}, {h})")
    if tileable and post.size is not None and (w % final[0] or h % final[1]):
        raise PostprocessError(
            f"tileable downscale needs an integer factor: ({w}, {h}) is not a multiple of {final}"
        )
    if post.dither == "fs" and final[0] * final[1] > FS_MAX_PIXELS:
        raise PostprocessError(
            f"fs dither is limited to {FS_MAX_PIXELS} pixels (got {final[0]}x{final[1]}); "
            "downscale first or use bayer4/bayer8"
        )


@dataclass
class Result:
    image: Image.Image
    colors_used: int


def run(img: Image.Image, post: PostOptions, tileable: bool = False, crop: str = "none") -> Result:
    img = img.convert("RGBA")
    if crop == "bust":
        img = bust_crop(img)

    check_size(post, img.size, tileable, "none")
    if post.size is not None:
        img = downscale(img, (int(post.size[0]), int(post.size[1])), post.resample, tileable)

    arr = np.asarray(img).copy()
    rgb, alpha = arr[..., :3], arr[..., 3]
    if post.alpha == "opaque":
        alpha[:] = 255
    elif post.alpha == "binary":
        alpha[:] = np.where(alpha >= 128, 255, 0)

    colours = load_palette(post)
    if colours is not None:
        rgb = pal.quantize(rgb, colours, post.dither, post.dither_strength, wrap=tileable)

    out = np.dstack([rgb, alpha]).astype(np.uint8)
    opaque = out[..., 3] > 0
    used = pal.colors_used(out[..., :3][opaque]) if opaque.any() else 0
    return Result(image=Image.fromarray(out, "RGBA"), colors_used=used)
