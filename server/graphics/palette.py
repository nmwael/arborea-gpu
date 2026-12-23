"""Palette parsing and perceptual (OKLab) palette quantization with dithering."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np

MIN_COLORS = 2
MAX_COLORS = 256

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")

# Pixels per distance chunk: keeps the (pixels x colours) matrix around 64 MB.
_CHUNK = 65536


class PaletteError(ValueError):
    pass


def _finish(colors: list[tuple[int, int, int]]) -> np.ndarray:
    seen: dict[tuple[int, int, int], None] = {}
    for c in colors:
        seen.setdefault(c, None)
    unique = list(seen)
    if not MIN_COLORS <= len(unique) <= MAX_COLORS:
        raise PaletteError(f"palette needs {MIN_COLORS}-{MAX_COLORS} distinct colours, got {len(unique)}")
    return np.array(unique, dtype=np.uint8)


def parse_colour(value: str) -> tuple[int, int, int]:
    """One #rrggbb colour."""
    m = _HEX_RE.match(value.strip())
    if not m:
        raise PaletteError(f"not a #rrggbb colour: {value!r}")
    h = m.group(1)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def parse_hex(values: Iterable[str]) -> np.ndarray:
    colors = []
    for v in values:
        m = _HEX_RE.match(v.strip())
        if not m:
            raise PaletteError(f"not a #rrggbb colour: {v!r}")
        h = m.group(1)
        colors.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)))
    return _finish(colors)


def parse_gpl(text: str) -> np.ndarray:
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "GIMP Palette":
        raise PaletteError("not a GIMP palette: first line must be 'GIMP Palette'")
    colors = []
    for n, raw in enumerate(lines[1:], start=2):
        line = raw.strip()
        if not line or line.startswith("#") or re.match(r"^(Name|Columns)\s*:", line):
            continue
        parts = line.split()
        try:
            r, g, b = (int(p) for p in parts[:3])
        except ValueError:
            raise PaletteError(f"gpl line {n}: expected 'R G B [name]', got {raw!r}") from None
        if not all(0 <= c <= 255 for c in (r, g, b)):
            raise PaletteError(f"gpl line {n}: channel out of range")
        colors.append((r, g, b))
    return _finish(colors)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) uint8 or float in 0..255 -> (..., 3) float32 OKLab."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = np.array(
        [[0.4122214708, 0.5363325363, 0.0514459929],
         [0.2119034982, 0.6806995451, 0.1073969566],
         [0.0883024619, 0.2817188376, 0.6299787005]],
        dtype=np.float32,
    )
    m2 = np.array(
        [[0.2104542553, 0.7936177850, -0.0040720468],
         [1.9779984951, -2.4285922050, 0.4505937099],
         [0.0259040371, 0.7827717662, -0.8086757660]],
        dtype=np.float32,
    )
    lms = np.cbrt(lin @ m1.T)
    return (lms @ m2.T).astype(np.float32)


def _nearest(lab: np.ndarray, pal_lab: np.ndarray) -> np.ndarray:
    """lab: (N, 3) -> (N,) palette indices."""
    out = np.empty(lab.shape[0], dtype=np.int32)
    for s in range(0, lab.shape[0], _CHUNK):
        chunk = lab[s : s + _CHUNK]
        d = ((chunk[:, None, :] - pal_lab[None, :, :]) ** 2).sum(axis=2)
        out[s : s + _CHUNK] = d.argmin(axis=1)
    return out


def bayer_matrix(n: int) -> np.ndarray:
    """Normalized n x n Bayer threshold matrix with values in [0, 1)."""
    if n not in (2, 4, 8):
        raise ValueError("bayer size must be 2, 4 or 8")
    m = np.array([[0, 2], [3, 1]], dtype=np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (n * n)


def _lightness_step(pal_lab: np.ndarray) -> float:
    """Median gap to the nearest palette neighbour in OKLab: the dither amplitude unit."""
    d = np.sqrt(((pal_lab[:, None, :] - pal_lab[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def quantize(
    rgb: np.ndarray,
    palette: np.ndarray,
    dither: str = "none",
    strength: float = 0.5,
    wrap: bool = False,
) -> np.ndarray:
    """Map an (H, W, 3) uint8 image onto the palette. Returns (H, W, 3) uint8.

    Ordered dither perturbs OKLab lightness only, so ramps break up into
    value steps without hue noise. Bayer patterns tile whenever H and W are
    multiples of the matrix size. Floyd-Steinberg diffuses ``strength`` x the
    error in OKLab (1.0 = classic FS; lower = less speckle on far-off colours) and,
    with ``wrap``, carries horizontal error across the left/right edge.
    """
    h, w, _ = rgb.shape
    pal_lab = srgb_to_oklab(palette)
    lab = srgb_to_oklab(rgb)

    if dither == "none":
        idx = _nearest(lab.reshape(-1, 3), pal_lab).reshape(h, w)
    elif dither in ("bayer4", "bayer8"):
        n = int(dither[-1])
        thresh = bayer_matrix(n) - 0.5
        offset = np.tile(thresh, (h // n + 1, w // n + 1))[:h, :w]
        lab = lab.copy()
        lab[..., 0] += offset * strength * _lightness_step(pal_lab)
        idx = _nearest(lab.reshape(-1, 3), pal_lab).reshape(h, w)
    elif dither == "fs":
        idx = _floyd_steinberg(lab, pal_lab, wrap, strength)
    else:
        raise ValueError(f"unknown dither {dither!r}")
    return palette[idx]


def _floyd_steinberg(lab: np.ndarray, pal_lab: np.ndarray, wrap: bool, strength: float = 1.0) -> np.ndarray:
    h, w, _ = lab.shape
    buf = lab.astype(np.float32).copy()
    idx = np.empty((h, w), dtype=np.int32)
    for y in range(h):
        row = buf[y]
        for x in range(w):
            px = row[x]
            d = ((pal_lab - px) ** 2).sum(axis=1)
            k = int(d.argmin())
            idx[y, x] = k
            err = (px - pal_lab[k]) * strength
            right = x + 1
            if right < w or wrap:
                row[right % w] += err * (7 / 16)
            if y + 1 < h:
                nxt = buf[y + 1]
                left = x - 1
                if left >= 0 or wrap:
                    nxt[left % w] += err * (3 / 16)
                nxt[x] += err * (5 / 16)
                if right < w or wrap:
                    nxt[right % w] += err * (1 / 16)
    return idx


def colors_used(rgb: np.ndarray) -> int:
    flat = rgb.reshape(-1, rgb.shape[-1])
    return int(np.unique(flat, axis=0).shape[0])
