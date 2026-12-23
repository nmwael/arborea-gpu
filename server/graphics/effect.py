"""Attack and spell effects: glow on black -> transparent sprite, plus frames.

SDXL can't paint transparency, but a glow (slash arc, fire, spark burst) on a
pure black background carries its own alpha: how bright a pixel is says how
much of it is there. ``luma_key`` turns brightness into alpha and normalises
the colour, as an additive layer on black would look. The one effect image
then becomes a short animation procedurally (grow, wipe, rise), so all frames
share one drawing, one crop, one fit and, downstream, one palette.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# Brightness (max channel, 0-1) below LOW is background, above HIGH is solid.
LOW, HIGH = 0.10, 0.55
MOTIONS = ("grow", "wipe", "rise")


def luma_key(img: Image.Image) -> Image.Image:
    """RGBA from a glow on black: alpha from brightness, colour at full
    brightness so dim fringes keep their hue instead of going muddy."""
    rgb = np.asarray(img.convert("RGB")).astype(np.float64) / 255.0
    v = rgb.max(axis=-1)
    t = np.clip((v - LOW) / (HIGH - LOW), 0.0, 1.0)
    alpha = t * t * (3 - 2 * t)  # smoothstep
    col = np.clip(rgb / np.maximum(v, 0.05)[..., None], 0.0, 1.0)
    out = np.dstack([col, alpha]) * 255.0
    return Image.fromarray(np.rint(out).astype(np.uint8), "RGBA")


def touches_edge(img: Image.Image, share: float = 0.05) -> bool:
    a = np.asarray(img.getchannel("A")) > 128
    return any(edge.mean() > share for edge in (a[0], a[-1], a[:, 0], a[:, -1]))


def _fade(t: float, start: float) -> float:
    return 1.0 if t <= start else max(1.0 - 0.4 * (t - start) / (1.0 - start), 0.55)


def frames(keyed: Image.Image, n: int, motion: str) -> list[tuple[str, Image.Image]]:
    """``n`` frames of one effect on a shared canvas (source resolution).
    grow: swells from 55% to 110% and dissolves. wipe: revealed left to
    right (a slash stroke), then dissolves. rise: drifts up and dissolves
    (fire, heal, smoke). One frame is the effect at its peak."""
    box = keyed.getbbox()
    if box is None:
        raise ValueError("no effect found: the image is empty (is the background really black?)")
    cut = keyed.crop(box)
    w, h = cut.size
    cw, ch = round(w * 1.2), round(h * 1.2)
    out = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.4
        img, dx, dy, fade = cut, 0.0, 0.0, 1.0
        if motion == "grow":
            s = 0.55 + 0.55 * t if n > 1 else 1.0
            img = cut.resize((max(round(w * s), 1), max(round(h * s), 1)), Image.NEAREST)
            fade = _fade(t, 0.35)
        elif motion == "wipe":
            reveal = max(round(w * min(1.0, 0.2 + 0.8 * t / 0.6)), 1) if n > 1 else w
            img = cut.copy()
            a = np.asarray(img).copy()
            a[:, reveal:, 3] = 0
            img = Image.fromarray(a, "RGBA")
            fade = _fade(t, 0.6)
        else:  # rise
            s = 0.9 + 0.2 * t if n > 1 else 1.0
            img = cut.resize((max(round(w * s), 1), max(round(h * s), 1)), Image.NEAREST)
            dy = -0.25 * h * t
            fade = _fade(t, 0.3)
        a = np.asarray(img).copy()
        a[..., 3] = np.rint(a[..., 3] * fade).astype(np.uint8)
        img = Image.fromarray(a, "RGBA")
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        # paste clips an image larger than the canvas (grow at 110%)
        canvas.paste(img, (round((cw - img.width) / 2 + dx), round((ch - img.height) / 2 + dy)))
        out.append((f"fx{i}", canvas))
    return out
