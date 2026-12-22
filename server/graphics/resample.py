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


def downscale(img: Image.Image, size: tuple[int, int], method: str = "box", tileable: bool = False) -> Image.Image:
    """Resize to ``size``. With ``tileable``, filter as if the image repeated
    in every direction so the result still tiles (edges are not clamped)."""
    if method not in RESAMPLE:
        raise ValueError(f"unknown resample {method!r}")
    if img.size == size:
        return img.copy()
    if not tileable:
        return _resize(img, size, method)
    w, h = img.size
    tw, th = size
    tiled = Image.new(img.mode, (w * 3, h * 3))
    for ty in range(3):
        for tx in range(3):
            tiled.paste(img, (tx * w, ty * h))
    small = _resize(tiled, (tw * 3, th * 3), method)
    return small.crop((tw, th, tw * 2, th * 2))
