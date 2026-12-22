"""Generic structure guides: white edge lines on black, seamless by construction.

Every shape is drawn nine times, shifted by one tile in each direction, on a
3x3 canvas and the centre is cropped out, so lines crossing an edge come back
in on the opposite side.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw

LINE = 4  # px at 1024: close to what the canny adapter was trained on


def _render(width: int, height: int, segments: list[tuple[float, float, float, float]], line: int) -> Image.Image:
    canvas = Image.new("L", (width * 3, height * 3), 0)
    draw = ImageDraw.Draw(canvas)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            ox, oy = dx * width, dy * height
            for x0, y0, x1, y1 in segments:
                draw.line((x0 + ox, y0 + oy, x1 + ox, y1 + oy), fill=255, width=line)
    return canvas.crop((width, height, width * 2, height * 2))


def bricks(width, height, rows=6, cols=4, jitter=0.15, seed=0, line=LINE) -> Image.Image:
    """Running bond. ``rows`` is rounded up to even so the bond wraps vertically."""
    rng = random.Random(seed)
    rows += rows % 2
    rh, bw = height / rows, width / cols
    segs = []
    for r in range(rows):
        y0, y1 = r * rh, (r + 1) * rh
        segs.append((0, y0, width, y0))
        offset = bw / 2 if r % 2 else 0
        for c in range(cols):
            x = offset + c * bw + rng.uniform(-jitter, jitter) * bw * 0.5
            segs.append((x, y0, x, y1))
    return _render(width, height, segs, line)


def flagstones(width, height, rows=4, cols=4, jitter=0.25, seed=0, line=LINE) -> Image.Image:
    """Irregular stones: a periodic lattice with jittered corners, plus random splits."""
    rng = random.Random(seed)
    cw, ch = width / cols, height / rows
    pts = {
        (r, c): (c * cw + rng.uniform(-jitter, jitter) * cw, r * ch + rng.uniform(-jitter, jitter) * ch)
        for r in range(rows)
        for c in range(cols)
    }

    def p(r, c):
        x, y = pts[(r % rows, c % cols)]
        return x + (c // cols) * width, y + (r // rows) * height

    segs = []
    for r in range(rows):
        for c in range(cols):
            a, b, d = p(r, c), p(r, c + 1), p(r + 1, c)
            segs.append((*a, *b))
            segs.append((*a, *d))
            if rng.random() < 0.35:  # split some cells so stones vary in size
                e, f = p(r, c + 1), p(r + 1, c + 1)
                mx0, my0 = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                mx1, my1 = (d[0] + f[0]) / 2, (d[1] + f[1]) / 2
                segs.append((mx0, my0, mx1, my1))
    return _render(width, height, segs, line)


def planks(width, height, rows=1, cols=5, jitter=0.3, seed=0, line=LINE) -> Image.Image:
    """Vertical boards with staggered butt joints; ``rows`` joints per board."""
    rng = random.Random(seed)
    bw = width / cols
    segs = []
    for c in range(cols):
        x0 = c * bw
        segs.append((x0, 0, x0, height))
        for _ in range(rows):
            y = rng.uniform(0, height)
            segs.append((x0, y, x0 + bw, y + rng.uniform(-jitter, jitter) * line * 4))
    return _render(width, height, segs, line)


TEMPLATES = {"bricks": bricks, "flagstones": flagstones, "planks": planks}


def render(name: str, width: int, height: int, **params) -> Image.Image:
    if name not in TEMPLATES:
        raise ValueError(f"unknown template {name!r}")
    return TEMPLATES[name](width, height, **params)
