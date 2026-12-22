"""Seamless generation: circular padding on every convolution, per request."""
from __future__ import annotations

from contextlib import contextmanager

from PIL import Image


def _has_padding(conv) -> bool:
    p = conv.padding
    if isinstance(p, str):
        return p != "valid"
    return any(x > 0 for x in p)


@contextmanager
def circular_padding(*modules):
    """Switch Conv2d padding to wrap around inside the block, then restore.

    Must run under the generation lock: the modules are shared by every
    request, and a portrait must never inherit tiling.
    """
    import torch

    changed = []
    try:
        for module in modules:
            if module is None:
                continue
            for sub in module.modules():
                if isinstance(sub, torch.nn.Conv2d) and _has_padding(sub) and sub.padding_mode != "circular":
                    changed.append((sub, sub.padding_mode))
                    sub.padding_mode = "circular"
        yield len(changed)
    finally:
        for sub, mode in changed:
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


def seam_preview(img: Image.Image) -> Image.Image:
    w, h = img.size
    out = Image.new(img.mode, (w * 2, h * 2))
    for y in range(2):
        for x in range(2):
            out.paste(img, (x * w, y * h))
    return out
