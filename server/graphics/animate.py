"""Procedural sprite animation: frames derived from one cut-out figure.

A second SDXL seed is a different creature, so frames are made the way many
first-person dungeon games of the AGA era animated monsters: by deforming the
one drawing. Idle sways the top and breathes, attack lunges toward the viewer
(grows from the feet), hurt recoils with a colour flash. The deformation runs
on the full-size cut-out with nearest sampling (alpha stays hard), all frames
share one crop and one fit, and the caller quantizes them to one palette, so
nothing jitters between frames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Pose:
    sway: float = 0.0     # final pixels the top of the figure moves sideways (+ = right)
    breathe: float = 0.0  # final pixels taller (vertical stretch from the feet)
    scale: float = 1.0    # uniform scale from the feet: >1 = closer to the viewer
    lift: float = 0.0     # final pixels up (a bob)
    flash: float = 0.0    # 0-1 mix toward the flash colour


# Presets by frame count. Amounts are in final pixels so they read the same
# at any master size; 1-2 px is what hand-made idle cycles moved.
PRESETS: dict[str, dict[int, list[Pose]]] = {
    "idle": {
        2: [Pose(sway=-1.0), Pose(sway=1.0, breathe=1.0)],
        3: [Pose(sway=-1.0), Pose(breathe=1.0), Pose(sway=1.0)],
        4: [Pose(sway=-1.0), Pose(breathe=1.0), Pose(sway=1.0), Pose(lift=0.5, breathe=0.5)],
    },
    "attack": {
        2: [Pose(scale=1.08, sway=0.5), Pose(scale=1.2, sway=1.0, lift=1.0)],
        3: [Pose(scale=1.06, sway=0.5, breathe=0.5), Pose(scale=1.13, sway=1.0), Pose(scale=1.22, sway=1.5, lift=1.0)],
    },
    "hurt": {
        1: [Pose(scale=0.96, sway=-1.5, flash=0.4)],
        2: [Pose(scale=0.96, sway=-1.5, flash=0.4), Pose(scale=0.98, sway=-0.75, flash=0.2)],
    },
}
MAX_FRAMES = {name: max(p) for name, p in PRESETS.items()}


def poses(name: str, count: int) -> list[Pose]:
    table = PRESETS[name]
    if count not in table:
        raise ValueError(f"{name} supports {sorted(table)} frames, not {count}")
    return table[count]


def warp(img: Image.Image, pose: Pose, px: float, flash_rgb: tuple[int, int, int]) -> Image.Image:
    """Deform an RGBA cut-out. ``px`` = source pixels per final pixel.

    Anchored at the feet (bottom centre of the opaque box). Sway is a shear
    that grows toward the top, so feet stay planted and the head moves."""
    a = np.asarray(img.convert("RGBA"))
    box = img.getbbox()
    if box is None:
        return img.copy()
    x0, y0, x1, y1 = box
    fig_h = max(y1 - y0, 1)
    cx, foot = (x0 + x1) / 2.0, float(y1)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    sy = pose.scale * (1.0 + pose.breathe * px / fig_h)
    sx = pose.scale
    y_rel = foot - yy - pose.lift * px          # height above the feet in the output
    src_y = foot - y_rel / sy
    up = np.clip((foot - src_y) / fig_h, 0.0, 1.0)
    shear = pose.sway * px * up ** 1.5
    src_x = cx + (xx - cx - shear) / sx

    sxi, syi = np.rint(src_x).astype(int), np.rint(src_y).astype(int)
    inside = (sxi >= 0) & (sxi < w) & (syi >= 0) & (syi < h)
    out = np.zeros_like(a)
    out[inside] = a[syi[inside], sxi[inside]]
    if pose.flash > 0:
        rgb = out[..., :3].astype(np.float64)
        rgb += pose.flash * (np.array(flash_rgb, np.float64) - rgb)
        out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def pad_for(img: Image.Image, frames: list[Pose], px: float) -> Image.Image:
    """Transparent border big enough for the largest pose."""
    box = img.getbbox() or (0, 0, img.width, img.height)
    fig_w, fig_h = box[2] - box[0], box[3] - box[1]
    grow = max((p.scale - 1.0) for p in frames) if frames else 0.0
    extra = max(abs(p.sway) + abs(p.lift) + abs(p.breathe) for p in frames) * px if frames else 0.0
    pad_x = int(fig_w * max(grow, 0) / 2 + extra + 4)
    pad_y = int(fig_h * max(grow, 0) + extra + 4)
    out = Image.new("RGBA", (img.width + 2 * pad_x, img.height + pad_y), (0, 0, 0, 0))
    out.paste(img, (pad_x, pad_y))
    return out


def union_crop(frames: list[Image.Image]) -> list[Image.Image]:
    """Crop every frame to the box that holds all of them, so one fit applies."""
    boxes = [f.getbbox() for f in frames if f.getbbox() is not None]
    if not boxes:
        return frames
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return [f.crop(box) for f in frames]
