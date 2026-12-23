"""Cropping and downscaling, including wrap-aware downscale for seamless tiles."""
from __future__ import annotations

from PIL import Image

RESAMPLE = {
    "box": Image.Resampling.BOX,
    "lanczos": Image.Resampling.LANCZOS,
    "nearest": Image.Resampling.NEAREST,
}

BUST_TOP = 0.08


def bust_crop(img: Image.Image) -> Image.Image:
    """Full-width square anchored 8% from the top (clamped to the image)."""
    w, h = img.size
    side = min(w, h)
    top = min(int(round(h * BUST_TOP)), h - side)
    left = (w - side) // 2
    return img.crop((left, top, left + side, top + side))


def _resize(img: Image.Image, size: tuple[int, int], method: str) -> Image.Image:
    if img.mode == "RGBA" and method != "nearest":
        # Premultiply so transparent pixels don't bleed their colour into edges.
        return img.convert("RGBa").resize(size, RESAMPLE[method]).convert("RGBA")
    return img.resize(size, RESAMPLE[method])


def downscale(img: Image.Image, size: tuple[int, int], method: str = "box", tileable=False) -> Image.Image:
    """Resize to ``size``. With ``tileable`` (True, or "x" for left/right
    only), filter as if the image repeated along the wrapped axes so the
    result still tiles there (those edges are not clamped)."""
    from .tiling import axes

    if method not in RESAMPLE:
        raise ValueError(f"unknown resample {method!r}")
    if img.size == size:
        return img.copy()
    if not tileable:
        return _resize(img, size, method)
    wy, wx = axes(tileable)
    w, h = img.size
    tw, th = size
    nx, ny = (3 if wx else 1), (3 if wy else 1)
    tiled = Image.new(img.mode, (w * nx, h * ny))
    for ty in range(ny):
        for tx in range(nx):
            tiled.paste(img, (tx * w, ty * h))
    small = _resize(tiled, (tw * nx, th * ny), method)
    ox, oy = (tw if wx else 0), (th if wy else 0)
    return small.crop((ox, oy, ox + tw, oy + th))
