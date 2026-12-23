"""Hue-coherent ramps: one hue family per material, a few shades each."""
import numpy as np

from server.graphics import palette as pal
from server.graphics import ramp
from server.graphics.schemas import PostOptions, TextureRequest
from server.graphics import postprocess
from PIL import Image

# A small game-like palette: warm near-black, a blue-grey slate ramp, a brown
# umber ramp, a teal ramp and a bone white.
PALETTE = pal.parse_hex([
    "#0e0d0c", "#1b1f2a", "#3d4352", "#586073", "#7d8696",
    "#28231e", "#5b4a3a", "#7e6c54", "#a8916c",
    "#163033", "#2c5458", "#4f8585", "#8ab8b2", "#f0ead8",
])
SLATE = {(27, 31, 42), (61, 67, 82), (88, 96, 115), (125, 134, 150)}
UMBER = {(40, 35, 30), (91, 74, 58), (126, 108, 84), (168, 145, 108)}
TEAL = {(22, 48, 51), (44, 84, 88), (79, 133, 133), (138, 184, 178)}


def _colours(rgb):
    return {tuple(int(v) for v in c) for c in np.unique(rgb.reshape(-1, 3), axis=0)}


def _gradient(c0, c1, size=32):
    t = np.linspace(0, 1, size)[None, :, None]
    row = (np.array(c0) * (1 - t) + np.array(c1) * t)
    return np.repeat(row, size, axis=0).astype(np.uint8)


def test_neutral_grey_stays_in_one_family_without_mottle():
    grey = _gradient((50, 50, 50), (140, 140, 140))
    out = ramp.apply(grey, PALETTE, 6, None, "none", 0.0, wrap=True)
    used = _colours(out) - {(14, 13, 12), (240, 234, 216)}
    assert used and (used <= SLATE or used <= UMBER)  # never a slate/umber mix


def test_two_clear_materials_get_their_own_ramps():
    img = np.concatenate([_gradient((30, 60, 62), (120, 180, 175)),       # teal water
                          _gradient((60, 48, 38), (170, 145, 110))], 0)  # brown sand
    out = ramp.apply(img, PALETTE, 8, None, "none", 0.0, wrap=False)
    top, bottom = _colours(out[:32]), _colours(out[32:])
    assert top & TEAL and not top & UMBER
    assert bottom & UMBER and not bottom & TEAL


def test_ramp_caps_colours_and_one_hue_forced():
    img = np.concatenate([_gradient((30, 60, 62), (120, 180, 175)), _gradient((60, 48, 38), (170, 145, 110))], 0)
    assert len(_colours(ramp.apply(img, PALETTE, 4, 1, "bayer4", 0.6, wrap=True))) <= 4


def test_texture_standard_uses_ramp_from_client_palette():
    post = TextureRequest(prompt="x", post={"palette": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in PALETTE]}).post
    assert post.ramp == 8 and post.dither_strength == 0.6
    rng = np.random.default_rng(0)
    img = Image.fromarray(np.clip(rng.normal(95, 25, (192, 192, 3)), 0, 255).astype(np.uint8))
    res = postprocess.run(img, post, tileable=True)
    assert res.colors_used <= 8
    assert _colours(np.asarray(res.image)[..., :3]) <= {tuple(int(v) for v in c) for c in PALETTE}


def test_ramp_needs_a_palette():
    import pytest

    with pytest.raises(ValueError):
        PostOptions(ramp=8)
