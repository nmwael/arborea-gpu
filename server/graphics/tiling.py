"""Seamless generation: circular padding on every convolution, per request.

A wrap setting is ``True`` (tiles both ways: floors, dungeon walls), ``"x"``
(tiles left/right only: sky panoramas, forest edges, cliffs, anything with a
top and a bottom) or ``False``. Every post step reads it through ``axes``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Union

from PIL import Image

Wrap = Union[bool, str]


def axes(wrap: Wrap) -> tuple[bool, bool]:
    """(wraps vertically, wraps horizontally) for a wrap setting."""
    if wrap == "x":
        return False, True
    return bool(wrap), bool(wrap)


def from_tiling(tiling: str) -> Wrap:
    return {"both": True, "x": "x", "none": False}[tiling]


def _x_only_forward(conv):
    """Conv2d forward that wraps left/right and zero-pads top/bottom."""
    import torch.nn.functional as F

    ph, pw = conv.padding

    def forward(x):
        x = F.pad(x, (pw, pw, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, ph, ph))
        return F.conv2d(x, conv.weight, conv.bias, conv.stride, 0, conv.dilation, conv.groups)

    return forward


def _has_padding(conv) -> bool:
    p = conv.padding
    if isinstance(p, str):
        return p != "valid"
    return any(x > 0 for x in p)


@contextmanager
def circular_padding(*modules, wrap: Wrap = True):
    """Switch Conv2d padding to wrap around inside the block, then restore.
    ``wrap="x"`` wraps left/right only and keeps zero padding top/bottom.

    Must run under the generation lock: the modules are shared by every
    request, and a portrait must never inherit tiling.
    """
    import torch

    x_only = wrap == "x"
    changed = []
    try:
        for module in modules:
            if module is None:
                continue
            for sub in module.modules():
                if not (isinstance(sub, torch.nn.Conv2d) and _has_padding(sub)):
                    continue
                if x_only and not isinstance(sub.padding, str) and sub.padding_mode == "zeros":
                    changed.append((sub, None))
                    sub.forward = _x_only_forward(sub)
                elif not x_only and sub.padding_mode != "circular":
                    changed.append((sub, sub.padding_mode))
                    sub.padding_mode = "circular"
        yield len(changed)
    finally:
        for sub, mode in changed:
            if mode is None:
                del sub.forward  # back to the class method
            else:
                sub.padding_mode = mode


@contextmanager
def vae_tiling_off(vae):
    """VAE tiling decodes tiles separately, which breaks wrap-around seams."""
    was = bool(getattr(vae, "use_tiling", False))
    if was:
        vae.disable_tiling()
    try:
        yield
    finally:
        if was:
            vae.enable_tiling()


def seam_preview(img: Image.Image, wrap: Wrap = True) -> Image.Image:
    """2x2 repeat, or 2x1 for a left/right-only tile."""
    wy, _ = axes(wrap)
    w, h = img.size
    ny = 2 if wy else 1
    out = Image.new(img.mode, (w * 2, h * ny))
    for y in range(ny):
        for x in range(2):
            out.paste(img, (x * w, y * h))
    return out


def tile_around(img: Image.Image, wrap: Wrap) -> tuple[Image.Image, int, int]:
    """``img`` repeated 3x along each wrapped axis, with the offset of the
    centre copy, so filters see the wrap-around neighbours there."""
    wy, wx = axes(wrap)
    w, h = img.size
    nx, ny = (3 if wx else 1), (3 if wy else 1)
    out = Image.new(img.mode, (w * nx, h * ny))
    for y in range(ny):
        for x in range(nx):
            out.paste(img, (x * w, y * h))
    return out, (w if wx else 0), (h if wy else 0)
