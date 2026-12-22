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


@dataclass
class Result:
    image: Image.Image
    colors_used: int


def run(img: Image.Image, post: PostOptions, tileable: bool = False, crop: str = "none") -> Result:
    img = img.convert("RGBA")
    if crop == "bust":
        img = bust_crop(img)

    if post.size is not None:
        size = (int(post.size[0]), int(post.size[1]))
        w, h = img.size
        if size[0] > w or size[1] > h:
            raise PostprocessError(f"size {size} is larger than the image {img.size}")
        if tileable and (w % size[0] or h % size[1]):
            raise PostprocessError(
                f"tileable downscale needs an integer factor: {img.size} is not a multiple of {size}"
            )
        img = downscale(img, size, post.resample, tileable)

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
