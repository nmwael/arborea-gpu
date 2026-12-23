"""Crop -> downscale -> palette quantize, shared by every graphics endpoint."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from . import crisp as crisp_mod
from . import palette as pal
from . import ramp
from . import retro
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
    if tileable and post.size is not None:
        from .tiling import axes

        wy, wx = axes(tileable)
        if (wx and w % final[0]) or (wy and h % final[1]):
            raise PostprocessError(
                f"tileable downscale needs an integer factor on each wrapped axis: ({w}, {h}) vs {final}"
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
    cleaned: int = 0


def prepare(img: Image.Image, post: PostOptions, tileable: bool = False, crop: str = "none") -> Image.Image:
    """Crop and downscale to the final size (RGBA)."""
    img = img.convert("RGBA")
    if crop == "bust":
        img = bust_crop(img)
    check_size(post, img.size, tileable, "none")
    if post.size is None:
        return img
    final = (int(post.size[0]), int(post.size[1]))
    if post.crisp:
        mid = (final[0] * 2, final[1] * 2)
        w, h = img.size
        # A tile can only shrink by whole factors; otherwise any 2x stage fits.
        from .tiling import axes

        wy, wx = axes(tileable)
        if w >= mid[0] and h >= mid[1] and not (wx and w % mid[0]) and not (wy and h % mid[1]):
            img = crisp_mod.simplify(downscale(img, mid, post.resample, tileable), tileable)
    img = downscale(img, final, post.resample, tileable)
    if post.crisp:
        img = crisp_mod.sharpen(img, tileable)
    if post.bevel:
        img = crisp_mod.bevel(img, post.bevel, tileable)
    return img


def resolve_palette(post: PostOptions, prepared: list[Image.Image]) -> Optional[np.ndarray]:
    """The palette every image of one call is quantized to.

    With ``palette_auto`` it's built from all ``prepared`` images together, so
    the variants share one palette, and any client palette is kept as locked
    colours. ``channel_bits`` 4 rounds colours to 12-bit (OCS/ECS) depth.
    """
    locked = load_palette(post)
    if not post.palette_auto:
        return retro.snap_bits(locked, post.channel_bits) if locked is not None else None
    if locked is not None and len(locked) > post.palette_auto:
        raise PostprocessError(
            f"palette_auto={post.palette_auto} is smaller than the {len(locked)} locked palette colours"
        )
    pixels = []
    for img in prepared:
        a = np.asarray(img.convert("RGBA"))
        pixels.append(a[..., :3][a[..., 3] > 0])
    try:
        return retro.extract(pixels, post.palette_auto, locked, post.channel_bits)
    except ValueError as e:
        raise PostprocessError(str(e)) from e


def finish(img: Image.Image, post: PostOptions, colours: Optional[np.ndarray], tileable: bool = False) -> Result:
    """Alpha handling, palette quantization and optional stray-pixel cleanup."""
    arr = np.asarray(img.convert("RGBA")).copy()
    rgb, alpha = arr[..., :3], arr[..., 3]
    if post.alpha == "opaque":
        alpha[:] = 255
    elif post.alpha == "binary":
        alpha[:] = np.where(alpha >= 128, 255, 0)

    cleaned = 0
    if colours is not None and post.ramp:
        # Ramps come from the client's own palette when there is one (the game
        # palette), otherwise from the resolved (auto) palette.
        source = load_palette(post)
        source = retro.snap_bits(source, post.channel_bits) if source is not None else colours
        rgb = ramp.apply(rgb, source, post.ramp, post.ramp_hues, post.dither, post.dither_strength,
                         tileable, alpha > 0)
        if post.cleanup:
            rgb, cleaned = retro.cleanup(rgb, wrap=tileable)
    elif colours is not None:
        rgb = pal.quantize(rgb, colours, post.dither, post.dither_strength, wrap=tileable)
        if post.cleanup:
            rgb, cleaned = retro.cleanup(rgb, wrap=tileable)

    out = np.dstack([rgb, alpha]).astype(np.uint8)
    if post.outline is not None:
        from .sprite import outline

        out = np.asarray(outline(Image.fromarray(out, "RGBA"), pal.parse_colour(post.outline)))
    opaque = out[..., 3] > 0
    used = pal.colors_used(out[..., :3][opaque]) if opaque.any() else 0
    return Result(image=Image.fromarray(out, "RGBA"), colors_used=used, cleaned=cleaned)


def run(img: Image.Image, post: PostOptions, tileable: bool = False, crop: str = "none") -> Result:
    prepared = prepare(img, post, tileable, crop)
    return finish(prepared, post, resolve_palette(post, [prepared]), tileable)
