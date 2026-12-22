import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.api import app
from server.graphics import retro
from server.graphics.palette import srgb_to_oklab

client = TestClient(app)


def _b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _art(seed=0, size=96):
    """Two smooth ramps (skin-ish and stone-ish) so a palette has structure to find."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    skin = np.dstack([200 * x + 40, 140 * x + 30, 110 * x + 25])
    stone = np.dstack([90 * y + 40, 95 * y + 45, 110 * y + 55])
    a = np.where((x < 0.5)[..., None], skin, stone) + rng.normal(0, 3, (size, size, 3))
    return a.clip(0, 255).astype(np.uint8)


def test_oklab_round_trip():
    rgb = np.random.default_rng(1).integers(0, 256, (500, 3), dtype=np.uint8)
    back = retro.oklab_to_srgb(srgb_to_oklab(rgb))
    assert np.abs(back.astype(int) - rgb).max() <= 1


def test_extract_keeps_locked_and_is_deterministic():
    locked = np.array([[14, 13, 12], [240, 234, 216]], dtype=np.uint8)
    a = retro.extract([_art().reshape(-1, 3)], 16, locked)
    b = retro.extract([_art().reshape(-1, 3)], 16, locked)
    assert (a == b).all()
    assert (a[:2] == locked).all() and len(a) <= 16 and len(a) >= 10


def test_extract_reduces_error_versus_locked_only():
    art = _art()
    locked = np.array([[14, 13, 12], [240, 234, 216], [168, 130, 58], [79, 133, 133]], dtype=np.uint8)
    pal = retro.extract([art.reshape(-1, 3)], 32, locked)

    def err(p):
        lab, pl = srgb_to_oklab(art.reshape(-1, 3)), srgb_to_oklab(p)
        return ((lab[:, None] - pl[None]) ** 2).sum(axis=2).min(axis=1).mean()

    assert err(pal) < err(locked) * 0.2


def test_snap_bits_ecs():
    c = retro.snap_bits(np.array([[0, 8, 9], [250, 128, 255]], dtype=np.uint8), 4)
    assert (c % 17 == 0).all()
    assert c.tolist() == [[0, 0, 17], [255, 136, 255]]


def test_extract_with_4_bits_yields_12_bit_colours():
    pal = retro.extract([_art().reshape(-1, 3)], 16, bits=4)
    assert (pal % 17 == 0).all()


def test_cleanup_removes_isolated_pixels_but_keeps_checkerboard():
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    a[3, 3] = [255, 0, 0]                      # lone pixel -> removed
    checker = (np.indices((8, 8)).sum(axis=0) % 2 == 0)
    b = np.where(checker[..., None], [10, 10, 10], [200, 200, 200]).astype(np.uint8)
    out_a, n_a = retro.cleanup(a)
    out_b, n_b = retro.cleanup(b)
    assert n_a == 1 and (out_a == 0).all()
    assert n_b == 0 and (out_b == b).all()


def test_cleanup_wraps_for_tiles():
    a = np.zeros((6, 6, 3), dtype=np.uint8)
    a[0, 0] = a[5, 5] = [9, 9, 9]  # diagonal neighbours only across the wrap
    assert retro.cleanup(a, wrap=False)[1] == 2
    assert retro.cleanup(a, wrap=True)[1] == 0


def test_gpl_round_trips_through_parser():
    from server.graphics.palette import parse_gpl
    pal = np.array([[1, 2, 3], [250, 251, 252]], dtype=np.uint8)
    assert (parse_gpl(retro.to_gpl(pal)) == pal).all()


def test_palette_extract_endpoint():
    r = client.post("/v1/palettes/extract", json={
        "images_base64": [_b64(Image.fromarray(_art(0))), _b64(Image.fromarray(_art(1)))],
        "colors": 24, "palette": ["#0e0d0c", "#f0ead8"], "name": "test",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["colors"][:2] == ["#0e0d0c", "#f0ead8"] and body["locked"] == 2
    assert body["gpl"].startswith("GIMP Palette\nName: test")
    assert len(body["images_sha256"]) == 2


def test_palette_extract_rejects_too_many_locked():
    r = client.post("/v1/palettes/extract", json={
        "images_base64": [_b64(Image.fromarray(_art()))], "colors": 2,
        "palette": ["#000000", "#ffffff", "#ff0000"],
    })
    assert r.status_code == 422


def test_postprocess_palette_auto_with_locked_and_cleanup():
    r = client.post("/v1/images/postprocess", json={
        "image_base64": _b64(Image.fromarray(_art(size=256))),
        "post": {"size": [64, 64], "palette": ["#0e0d0c", "#f0ead8"], "palette_auto": 48,
                 "dither": "bayer4", "dither_strength": 0.3, "cleanup": True},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    pal = body["palette"]
    assert pal[:2] == ["#0e0d0c", "#f0ead8"] and 2 < len(pal) <= 48
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["variants"][0]["image_base64"]))).convert("RGB"))
    allowed = {tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in pal}
    assert {tuple(p) for p in img.reshape(-1, 3)} <= allowed
    assert body["recipe"]["inputs"]["palette"] == pal


@pytest.mark.parametrize("post", [{"cleanup": True}, {"palette": ["#000000", "#ffffff", "#ff0000"], "palette_auto": 2}])
def test_postprocess_retro_validation(post):
    r = client.post("/v1/images/postprocess", json={"image_base64": _b64(Image.fromarray(_art())), "post": post})
    assert r.status_code == 422
