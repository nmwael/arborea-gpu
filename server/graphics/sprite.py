"""Sprite cut-out: remove the background, trim, and fit the figure into a frame.

SDXL can't paint a truly flat background (it adds studio gradients, vignettes
and a glow behind the figure), so colour keying fails. A small segmentation
model (rembg, ONNX on CPU, ~1 s per image) gives a clean figure mask instead.
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image
from scipy import ndimage

# Opaque islands smaller than this share of the largest one are dropped.
MIN_ISLAND = 0.02
# Share of an image edge the cut-out may cover before it's flagged: a figure
# asked for "with space around it" that reaches the edge is usually a painted
# backdrop kept by the cut-out, or a figure cut off by the frame.
EDGE_TOUCH = 0.05

_session = None
_session_lock = threading.Lock()


def _rembg_session():
    global _session
    with _session_lock:
        if _session is None:
            from rembg import new_session

            from ..config import settings

            _session = new_session(settings.cutout_model)
        return _session


def mask(img: Image.Image) -> np.ndarray:
    """Figure mask (bool, H x W) for ``img``. Tests replace this function."""
    from rembg import remove

    m = remove(img.convert("RGB"), session=_rembg_session(), only_mask=True)
    return np.asarray(m.convert("L")) >= 128


def cutout(img: Image.Image) -> Image.Image:
    """RGBA with the background transparent and stray specks removed."""
    subject = mask(img)
    labels, n = ndimage.label(subject)
    if n:
        sizes = ndimage.sum(subject, labels, range(1, n + 1))
        subject = np.isin(labels, np.flatnonzero(sizes >= sizes.max() * MIN_ISLAND) + 1)
    rgb = np.asarray(img.convert("RGB"))
    return Image.fromarray(np.dstack([rgb, (subject * 255).astype(np.uint8)]), "RGBA")


def touches_edge(img: Image.Image) -> bool:
    """True if the cut-out covers more than EDGE_TOUCH of any image edge."""
    a = np.asarray(img.getchannel("A")) > 0
    return any(edge.mean() > EDGE_TOUCH for edge in (a[0], a[-1], a[:, 0], a[:, -1]))


def fit(img: Image.Image, size: tuple[int, int], margin: int = 2, anchor: str = "bottom") -> Image.Image:
    """Trim to the opaque box and place it on a transparent canvas with the
    aspect of ``size``, scaled so that after downscaling to ``size`` the figure
    fills the frame minus ``margin`` pixels. The canvas stays at source
    resolution, so the normal downscale does the resampling. ``anchor``
    bottom stands the figure on the frame's bottom edge; centre centres it."""
    box = img.getbbox()
    if box is None:
        raise ValueError("no figure found: the cut-out is empty")
    cut = img.crop(box)
    tw, th = size
    inner_w, inner_h = max(tw - 2 * margin, 1), max(th - 2 * margin, 1)
    scale = min(inner_w / cut.width, inner_h / cut.height, 1.0)  # never upscale
    cw, ch = max(round(tw / scale), tw), max(round(th / scale), th)
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    m = round(margin / scale)
    x = (cw - cut.width) // 2
    y = ch - m - cut.height if anchor == "bottom" else (ch - cut.height) // 2
    canvas.paste(cut, (x, max(y, 0)))
    return canvas


def outline(img: Image.Image, colour: tuple[int, int, int]) -> Image.Image:
    """1 px outline in ``colour`` on transparent pixels touching the figure
    (4-neighbourhood, as hand-pixelled sprites do it)."""
    a = np.asarray(img.convert("RGBA")).copy()
    solid = a[..., 3] > 0
    ring = ndimage.binary_dilation(solid, structure=ndimage.generate_binary_structure(2, 1)) & ~solid
    a[ring, :3] = colour
    a[ring, 3] = 255
    return Image.fromarray(a, "RGBA")
