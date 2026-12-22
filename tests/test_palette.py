import numpy as np
import pytest

from server.graphics import palette as pal

GPL = """GIMP Palette
Name: Test
Columns: 4
#
 14  13  12\tvoid
240 234 216\tbone-100
 79 133 133\ttide-500
168 130  58\tbrass-500
"""

PALETTE = np.array([[14, 13, 12], [240, 234, 216], [79, 133, 133], [168, 130, 58]], dtype=np.uint8)


def _gradient(h=32, w=32):
    y, x = np.mgrid[0:h, 0:w]
    return np.dstack([x * 8, y * 8, (x + y) * 4]).clip(0, 255).astype(np.uint8)


def _on_palette(img, palette):
    allowed = {tuple(c) for c in palette}
    return {tuple(c) for c in img.reshape(-1, 3)} <= allowed


def test_parse_gpl_matches_hex():
    assert (pal.parse_gpl(GPL) == PALETTE).all()
    assert (pal.parse_gpl("\ufeff" + GPL) == PALETTE).all()
    assert (pal.parse_hex(["#0e0d0c", "f0ead8", "#4F8585", "#a8823a"]) == PALETTE).all()


@pytest.mark.parametrize(
    "bad",
    ["Name: x\n1 2 3\n4 5 6", "GIMP Palette\n1 2\n", "GIMP Palette\n300 0 0\n0 0 0", "GIMP Palette\n1 2 3\n"],
)
def test_parse_gpl_rejects_bad_input(bad):
    with pytest.raises(pal.PaletteError):
        pal.parse_gpl(bad)


def test_parse_hex_rejects_and_dedupes():
    with pytest.raises(pal.PaletteError):
        pal.parse_hex(["#12345"])
    with pytest.raises(pal.PaletteError):  # one distinct colour is not a palette
        pal.parse_hex(["#000000", "#000000"])
    assert len(pal.parse_hex(["#000000", "#000000", "#ffffff"])) == 2


@pytest.mark.parametrize("dither", ["none", "bayer4", "bayer8", "fs"])
def test_quantize_only_uses_palette_colours(dither):
    out = pal.quantize(_gradient(), PALETTE, dither=dither, strength=1.0)
    assert out.shape == (32, 32, 3)
    assert _on_palette(out, PALETTE)


def test_nearest_picks_obvious_colour():
    img = np.array([[[0, 0, 0], [255, 255, 255], [80, 130, 130]]], dtype=np.uint8)
    out = pal.quantize(img, PALETTE)
    assert out.tolist() == [[[14, 13, 12], [240, 234, 216], [79, 133, 133]]]


def test_bayer_dither_tiles_when_size_is_multiple():
    # A flat mid-grey tile: the dither pattern must repeat cleanly when tiled.
    flat = np.full((16, 16, 3), 128, dtype=np.uint8)
    out = pal.quantize(flat, PALETTE, dither="bayer4", strength=1.0)
    big = pal.quantize(np.tile(flat, (2, 2, 1)), PALETTE, dither="bayer4", strength=1.0)
    assert (np.tile(out, (2, 2, 1)) == big).all()
    assert pal.colors_used(out) > 1  # it actually dithered


def test_bayer_matrix_is_a_permutation():
    m = pal.bayer_matrix(4)
    assert sorted((m * 16 - 0.5).round().astype(int).ravel().tolist()) == list(range(16))
