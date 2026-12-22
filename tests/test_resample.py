import numpy as np
from PIL import Image

from server.graphics.resample import bust_crop, downscale


def _periodic(size=64, period=64):
    """Seamless test tile: smooth sine waves with a single period across the tile."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = 2 * np.pi / period
    r = 127 + 120 * np.sin(x * t)
    g = 127 + 120 * np.cos(y * t)
    b = 127 + 120 * np.sin((x + y) * t)
    return Image.fromarray(np.dstack([r, g, b]).astype(np.uint8), "RGB")


def test_tileable_downscale_commutes_with_wrapping_shift():
    """Shifting the tile by k texels before downscaling equals shifting after.
    That only holds if the filter wrapped at the edges instead of clamping."""
    img = _periodic()
    factor = 4
    small = np.asarray(downscale(img, (16, 16), "lanczos", tileable=True)).astype(int)
    for k in (1, 3):
        shifted = Image.fromarray(np.roll(np.asarray(img), k * factor, axis=1))
        small_shifted = np.asarray(downscale(shifted, (16, 16), "lanczos", tileable=True)).astype(int)
        assert np.abs(np.roll(small, k, axis=1) - small_shifted).max() <= 1


def test_clamped_downscale_breaks_wrapping():
    """Sanity check that the test above can fail: plain lanczos is not shift-invariant."""
    img = _periodic()
    small = np.asarray(downscale(img, (16, 16), "lanczos", tileable=False)).astype(int)
    shifted = Image.fromarray(np.roll(np.asarray(img), 4, axis=1))
    small_shifted = np.asarray(downscale(shifted, (16, 16), "lanczos", tileable=False)).astype(int)
    assert np.abs(np.roll(small, 1, axis=1) - small_shifted).max() > 1


def test_rgba_box_downscale_does_not_bleed_transparent_colour():
    arr = np.zeros((4, 4, 4), dtype=np.uint8)
    arr[:, :2] = [255, 0, 0, 0]      # transparent pure red
    arr[:, 2:] = [0, 0, 255, 255]    # opaque blue
    out = np.asarray(downscale(Image.fromarray(arr, "RGBA"), (1, 1), "box"))
    assert out[0, 0, 0] < 10 and out[0, 0, 2] > 240 and 120 <= out[0, 0, 3] <= 135


def test_bust_crop_portrait_and_landscape():
    portrait = bust_crop(Image.new("RGB", (896, 1152)))
    assert portrait.size == (896, 896)
    landscape = bust_crop(Image.new("RGB", (1200, 800)))
    assert landscape.size == (800, 800)
