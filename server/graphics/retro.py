"""Retro-hardware look: adaptive palettes, channel depth, pixel cleanup.

AGA Amiga screens showed up to 256 colours chosen from 24 bits (8 bits per
channel); OCS/ECS showed 32 (64 with Extra Half-Brite) from 12 bits. A shared,
art-derived palette and the absence of stray pixels are much of what made
hand-pixelled art of that era look clean.
"""
from __future__ import annotations

import numpy as np

from .palette import srgb_to_oklab

_SAMPLE = 60000
_ITERATIONS = 25


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """(..., 3) OKLab -> (..., 3) uint8 sRGB (clipped to gamut)."""
    m2_inv = np.array(
        [[1.0, 0.3963377774, 0.2158037573],
         [1.0, -0.1055613458, -0.0638541728],
         [1.0, -0.0894841775, -1.2914855480]],
        dtype=np.float64,
    )
    m1_inv = np.array(
        [[4.0767416621, -3.3077115913, 0.2309699292],
         [-1.2684380046, 2.6097574011, -0.3413193965],
         [-0.0041960863, -0.7034186147, 1.7076147010]],
        dtype=np.float64,
    )
    lms = (np.asarray(lab, dtype=np.float64) @ m2_inv.T) ** 3
    lin = np.clip(lms @ m1_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255), 0, 255).astype(np.uint8)


def snap_bits(colors: np.ndarray, bits: int) -> np.ndarray:
    """Round each channel to ``bits`` per channel (4 = OCS/ECS 12-bit colour)."""
    if bits >= 8:
        return colors.astype(np.uint8)
    levels = (1 << bits) - 1
    step = 255 / levels
    return (np.round(np.asarray(colors, dtype=np.float64) / step) * step).round().astype(np.uint8)


def _dedupe(colors: np.ndarray) -> np.ndarray:
    _, idx = np.unique(colors, axis=0, return_index=True)
    return colors[np.sort(idx)]


def extract(
    pixels: list[np.ndarray],
    n: int,
    locked: np.ndarray | None = None,
    bits: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Adaptive ``n``-colour palette from (N, 3) uint8 pixel arrays.

    k-means in OKLab with k-means++ seeding. ``locked`` colours (e.g. a game's
    master palette) are kept unchanged as fixed centres; the remaining
    ``n - len(locked)`` colours go where the art needs them. Deterministic
    for a given input and seed. Locked colours come first in the result,
    then the new ones sorted dark to light.
    """
    rgb = np.concatenate([p.reshape(-1, 3) for p in pixels]).astype(np.uint8)
    if rgb.shape[0] == 0:
        raise ValueError("no opaque pixels to build a palette from")
    rng = np.random.default_rng(seed)
    if rgb.shape[0] > _SAMPLE:
        rgb = rgb[rng.choice(rgb.shape[0], _SAMPLE, replace=False)]
    lab = srgb_to_oklab(rgb).astype(np.float64)

    locked = np.zeros((0, 3), np.uint8) if locked is None else snap_bits(np.asarray(locked, np.uint8), bits)
    fixed = srgb_to_oklab(locked).astype(np.float64)
    k = n - len(locked)
    if k < 0:
        raise ValueError(f"palette of {n} colours can't hold {len(locked)} locked colours")
    if k == 0:
        return _dedupe(locked)

    # k-means++: each new centre is drawn with probability ~ squared distance
    # to the nearest existing centre (locked ones count), so new colours fill
    # what the locked palette doesn't already cover.
    centres = []
    d2 = ((lab[:, None, :] - fixed[None]) ** 2).sum(axis=2).min(axis=1) if len(fixed) else None
    for _ in range(k):
        if d2 is None:
            c = lab[rng.integers(lab.shape[0])]
        else:
            total = d2.sum()
            c = lab[rng.choice(lab.shape[0], p=d2 / total)] if total > 0 else lab[rng.integers(lab.shape[0])]
        centres.append(c)
        nd = ((lab - c) ** 2).sum(axis=1)
        d2 = nd if d2 is None else np.minimum(d2, nd)
    free = np.array(centres)

    for _ in range(_ITERATIONS):
        allc = np.concatenate([fixed, free]) if len(fixed) else free
        assign = ((lab[:, None, :] - allc[None]) ** 2).sum(axis=2).argmin(axis=1)
        moved = 0.0
        dist = ((lab - allc[assign]) ** 2).sum(axis=1)
        for j in range(k):
            members = lab[assign == len(fixed) + j]
            if len(members):
                new = members.mean(axis=0)
            else:  # empty cluster: restart it on the worst-served pixel
                worst = int(dist.argmax())
                new = lab[worst]
                dist[worst] = 0.0
            moved = max(moved, float(((new - free[j]) ** 2).sum()))
            free[j] = new
        if moved < 1e-10:
            break

    new_rgb = snap_bits(oklab_to_srgb(free), bits)
    new_rgb = new_rgb[np.argsort(srgb_to_oklab(new_rgb)[:, 0], kind="stable")]
    return _dedupe(np.concatenate([locked, new_rgb]))


def cleanup(rgb: np.ndarray, wrap: bool = False) -> tuple[np.ndarray, int]:
    """Replace isolated pixels (no 8-neighbour shares their colour) with the
    most common neighbour colour. Checkerboard dither survives: each of its
    pixels shares a colour with its diagonal neighbours. Returns (image, count)."""
    h, w, _ = rgb.shape
    key = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    from .tiling import axes

    wy, wx = axes(wrap)
    padded = np.pad(key, ((1, 1), (0, 0)), mode="wrap") if wy else np.pad(key, ((1, 1), (0, 0)), constant_values=-1)
    padded = np.pad(padded, ((0, 0), (1, 1)), mode="wrap") if wx else np.pad(padded, ((0, 0), (1, 1)), constant_values=-1)
    neigh = np.stack([padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    isolated = ~(neigh == key[None]).any(axis=0)
    out = key.copy()
    for y, x in zip(*np.nonzero(isolated)):
        vals = neigh[:, y, x]
        vals = vals[vals >= 0]
        if vals.size:
            u, c = np.unique(vals, return_counts=True)
            out[y, x] = u[c.argmax()]
    res = np.dstack([(out >> 16) & 255, (out >> 8) & 255, out & 255]).astype(np.uint8)
    return res, int(isolated.sum())


def to_gpl(colors: np.ndarray, name: str = "VGI palette") -> str:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    lines += [f"{r:3d} {g:3d} {b:3d}\t#{r:02x}{g:02x}{b:02x}" for r, g, b in colors.tolist()]
    return "\n".join(lines) + "\n"


def to_hex(colors: np.ndarray) -> list[str]:
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in colors.tolist()]
