"""Sprite cut-out, fitting, outline, crisp/bevel post and the sprite endpoint."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server.api as api
from server.graphics import crisp, runner, sprite
from server.graphics.schemas import PostOptions, TextureRequest
from server.graphics import postprocess

client = TestClient(api.app)


def _figure_mask(img):
    """Stand-in for rembg: a tall box in the lower middle plus one stray speck."""
    h, w = img.height, img.width
    m = np.zeros((h, w), bool)
    m[h // 4 : h - h // 10, w // 3 : 2 * w // 3] = True
    m[5:7, 5:7] = True
    return m


class _Loaded:
    model_id = "stub/sdxl"
    kind = "sdxl"
    ip_adapter = False


@pytest.fixture
def stub(monkeypatch):
    calls = []

    def fake_run(manager, loaded, spec, device):
        calls.append(spec)
        rng = np.random.default_rng(spec.seeds[0])
        imgs = [Image.fromarray(rng.integers(0, 256, (spec.height, spec.width, 3), dtype=np.uint8)) for _ in spec.seeds]
        return runner.Output(imgs, 12, 1, [], False, False)

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(api.manager, "get_image", lambda model=None: _Loaded())
    monkeypatch.setattr(sprite, "mask", _figure_mask)
    return calls


def test_cutout_drops_specks_and_fit_stands_figure_on_floor(monkeypatch):
    monkeypatch.setattr(sprite, "mask", _figure_mask)
    img = Image.new("RGB", (400, 600), (200, 200, 200))
    keyed = sprite.cutout(img)
    a = np.asarray(keyed)[..., 3]
    assert a[6, 6] == 0  # speck removed
    framed = sprite.fit(keyed, (96, 96), margin=2, anchor="bottom")
    small = framed.resize((96, 96), Image.Resampling.BOX)
    ys, xs = np.nonzero(np.asarray(small)[..., 3] > 127)
    assert ys.max() in (92, 93)  # feet on the floor, 2 px margin
    assert ys.min() <= 4  # figure fills the frame height
    assert abs((xs.min() + xs.max()) / 2 - 47.5) <= 1.5  # centred


def test_fit_never_upscales_a_small_figure():
    img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (10, 10, 30, 30))
    assert sprite.fit(img, (96, 96)).size == (96, 96)


def test_outline_rings_the_figure_in_four_neighbourhood():
    img = Image.new("RGBA", (5, 5), (0, 0, 0, 0))
    img.putpixel((2, 2), (255, 255, 255, 255))
    a = np.asarray(sprite.outline(img, (1, 2, 3)))
    assert [tuple(a[y, x]) for y, x in ((1, 2), (3, 2), (2, 1), (2, 3))] == [(1, 2, 3, 255)] * 4
    assert a[1, 1, 3] == 0  # no diagonal corners


def _periodic(size=192):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = 2 * np.pi / size
    r = 127 + 120 * np.sin(3 * x * t)
    g = 127 + 120 * np.cos(2 * y * t)
    b = 127 + 120 * np.sin((x + y) * t)
    return Image.fromarray(np.dstack([r, g, b]).astype(np.uint8), "RGB")


def test_crisp_and_bevel_keep_tiles_seamless():
    """Shifting a tile before post equals shifting after, so the edges wrap."""
    post = PostOptions(size=(48, 48), crisp=True, bevel=1.0)
    img = _periodic()
    out = np.asarray(postprocess.prepare(img, post, tileable=True)).astype(int)
    shifted = Image.fromarray(np.roll(np.asarray(img), 4 * 5, axis=1))
    out_shifted = np.asarray(postprocess.prepare(shifted, post, tileable=True)).astype(int)
    assert np.abs(np.roll(out, 5, axis=1) - out_shifted).max() <= 2


def test_bevel_lights_upper_left_edges():
    img = Image.new("RGB", (8, 8), (100, 100, 100))
    img.paste((150, 150, 150), (2, 2, 6, 6))  # raised block
    a = np.asarray(crisp.bevel(img, 1.0, wrap=False)).astype(int)
    assert a[2, 2, 0] > 150 and a[6, 6, 0] < 100


def test_texture_defaults_are_crisp_with_bevel_and_portraits_are_not():
    t = TextureRequest(prompt="wall").post
    assert t.crisp and t.bevel == 0.8
    t = TextureRequest(prompt="wall", post={"crisp": None, "bevel": None}).post
    assert not t.crisp and t.bevel == 0.0


def test_sprite_endpoint(stub):
    r = client.post("/v1/sprites/generate", json={
        "prompt": "a drowned bell-keeper", "seed": 3, "count": 2, "name": "drowned",
        "negative_prompt": "sunglasses", "post": {"outline": "#0e0d0c"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    spec = stub[0]
    assert (spec.width, spec.height) == (832, 1216)  # SDXL-native, never the sprite size
    assert spec.prompt.startswith("solo, single character") and "full body" in spec.prompt
    assert "a drowned bell-keeper" in spec.prompt
    assert "pedestal" in spec.negative and "character sheet" in spec.negative and spec.negative.endswith("sunglasses")
    for v in body["variants"]:
        img = Image.open(io.BytesIO(base64.b64decode(v["image_base64"])))
        a = np.asarray(img)
        assert img.size == (96, 96)
        assert set(np.unique(a[..., 3])) <= {0, 255}  # binary alpha
        assert a[0, 0, 3] == 0 and a[50, 48, 3] == 255  # transparent corner, opaque figure
        assert (a[..., 3] == 255).sum() < 96 * 96 * 0.6
    assert body["recipe"]["request"]["post"]["crisp"] is True
    assert body["warnings"] == []  # the stub figure has space around it


def test_sprite_warns_when_cutout_reaches_the_edge(stub, monkeypatch):
    monkeypatch.setattr(sprite, "mask", lambda img: np.ones((img.height, img.width), bool))
    r = client.post("/v1/sprites/generate", json={"prompt": "x", "seed": 9})
    assert r.status_code == 200 and "variant 0 (seed 9)" in r.json()["warnings"][0]


def test_sprite_requires_frame_size_and_native_render(stub):
    assert client.post("/v1/sprites/generate", json={"prompt": "x", "post": {"size": None}}).status_code == 422
    assert client.post("/v1/sprites/generate", json={"prompt": "x", "width": 256, "height": 384}).status_code == 422


def test_tiny_plain_image_warns(monkeypatch):
    class Pipe:
        tokenizer_2 = text_encoder_2 = object()

    class Loaded(_Loaded):
        pipe = Pipe()

    monkeypatch.setattr(api.manager, "get_image", lambda model=None: Loaded())
    monkeypatch.setattr(runner, "run", lambda m, l, spec, d: runner.Output(
        [Image.new("RGB", (spec.width, spec.height))], 10, 1, [], False, False))
    r = client.post("/v1/images/generate", json={"prompt": "x", "width": 256, "height": 384})
    assert r.status_code == 200 and "far below SDXL" in r.json()["warnings"][0]
    r = client.post("/v1/images/generate", json={"prompt": "x", "width": 1024, "height": 1024})
    assert r.json()["warnings"] == []
