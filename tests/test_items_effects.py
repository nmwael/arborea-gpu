"""Item and effect endpoints: framing, keying, frames."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

import server.api as api
from server.graphics import effect, runner, sprite

client = TestClient(api.app)


class _Loaded:
    model_id = "stub/sdxl"
    kind = "sdxl"
    ip_adapter = False


def _glow_on_black(spec):
    im = Image.new("RGB", (spec.width, spec.height), (0, 0, 0))
    ImageDraw.Draw(im).ellipse((300, 300, 700, 700), fill=(255, 190, 60))
    return im.filter(ImageFilter.GaussianBlur(8))


def _item_on_white(spec):
    im = Image.new("RGB", (spec.width, spec.height), (255, 255, 255))
    ImageDraw.Draw(im).rectangle((450, 150, 570, 850), fill=(90, 90, 100))
    return im


@pytest.fixture
def stub(monkeypatch):
    seen = []

    def fake_run(manager, loaded, spec, device):
        seen.append(spec)
        make = _glow_on_black if "black" in spec.prompt else _item_on_white
        return runner.Output([make(spec) for _ in spec.seeds], 12, 1, [], False, False)

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(api.manager, "get_image", lambda model=None: _Loaded())
    monkeypatch.setattr(sprite, "mask", lambda img: np.asarray(img.convert("L")) < 200)
    return seen


def _img(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")


def test_luma_key_turns_brightness_into_alpha():
    im = Image.new("RGB", (8, 8), (0, 0, 0))
    im.putpixel((4, 4), (255, 128, 0))
    im.putpixel((2, 2), (12, 6, 0))  # dim: background
    a = np.asarray(effect.luma_key(im))
    assert a[4, 4, 3] == 255 and tuple(a[4, 4, :3]) == (255, 128, 0)
    assert a[2, 2, 3] == 0 and a[0, 0, 3] == 0


def test_effect_frames_share_one_canvas_and_fade():
    im = Image.new("RGB", (400, 400), (0, 0, 0))
    ImageDraw.Draw(im).ellipse((100, 100, 300, 300), fill=(255, 255, 255))
    k = effect.luma_key(im)
    for motion in effect.MOTIONS:
        fr = effect.frames(k, 4, motion)
        assert [n for n, _ in fr] == ["fx0", "fx1", "fx2", "fx3"]
        assert len({f.size for _, f in fr}) == 1
        assert all(f.getbbox() for _, f in fr)


def test_item_endpoint_centres_the_item_in_the_frame(stub):
    r = client.post("/v1/items/generate", json={
        "prompt": "a steel longsword", "slot": "weapon", "post": {"size": [32, 32]}, "count": 2,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert "game inventory icon" in body["recipe"]["inputs"]["prompt_used"]
    assert "diagonally" in body["recipe"]["inputs"]["prompt_used"]
    assert "hand" in body["recipe"]["inputs"]["negative_prompt_used"]
    img = _img(body["variants"][0]["image_base64"])
    assert img.size == (32, 32)
    a = np.asarray(img)[..., 3]
    assert set(np.unique(a)) <= {0, 255}
    ys, xs = np.nonzero(a)
    assert abs((ys.min() + ys.max()) / 2 - 15.5) <= 2 and abs((xs.min() + xs.max()) / 2 - 15.5) <= 2
    assert stub[0].width == stub[0].height == 1024


def test_effect_endpoint_gives_transparent_frames(stub):
    r = client.post("/v1/effects/generate", json={
        "prompt": "a golden sword slash arc", "motion": "wipe", "frames": 4, "post": {"size": [64, 64]},
    })
    assert r.status_code == 200, r.text
    v = r.json()["variants"][0]
    assert "pure black background" in r.json()["recipe"]["inputs"]["prompt_used"]
    assert [f["name"] for f in v["frames"]] == ["fx0", "fx1", "fx2", "fx3"]
    imgs = [_img(f["image_base64"]) for f in v["frames"]]
    assert all(i.size == (64, 64) for i in imgs)
    assert all(np.asarray(i)[..., 3].max() == 255 and np.asarray(i)[..., 3].min() == 0 for i in imgs)
    assert not r.json()["warnings"]


def test_effect_warns_when_background_is_not_black(stub, monkeypatch):
    monkeypatch.setattr(effect, "luma_key", lambda im: Image.new("RGBA", im.size, (255, 255, 255, 255)))
    r = client.post("/v1/effects/generate", json={"prompt": "x", "frames": 1, "post": {"size": [48, 48]}})
    assert r.status_code == 200, r.text
    assert any("reaches the image edge" in w for w in r.json()["warnings"])


def test_humanoid_and_creature_prompts_ask_for_a_readable_face(stub):
    from server.graphics.schemas import sprite_prompt

    p, n = sprite_prompt("a drowned sailor", None, True, "humanoid")
    assert "face clearly visible" in p and "hands visible" in p and "hooded" in n and "hands hidden" in n
    assert p.startswith("solo, single character")
    p, n = sprite_prompt("a crab monster", None, True, "creature")
    assert "eyes clearly visible" in p and p.startswith("solo, single creature") and "one person" not in p
    p, n = sprite_prompt("a monster", None, True, "figure")
    assert "face clearly visible" not in p  # plain figure framing unchanged


def test_figure_prompts_put_the_brief_before_the_framing(stub):
    """CLIP encodes 75 tokens per chunk and weighs early tokens most: a long framing prefix pushed the brief
    into chunk 2 and it was ignored (a drowned wretch came back as a glowing woman or a cyborg)."""
    from server.graphics.schemas import sprite_prompt

    brief = "a drowned saltwater wretch holding a rusted hook"
    for kind in ("humanoid", "creature"):
        for framing in ("full", "upper"):
            p, _ = sprite_prompt(brief, None, True, kind, framing)
            assert brief in p
            assert p.index(brief) < p.index("bright rim light") and p.index(brief) < p.index("front view")
            assert len(p[: p.index(brief)].split()) <= 8  # only the short single-subject guard precedes it


def test_humanoid_sprite_is_brightened(stub):
    base = {"prompt": "a sailor", "seed": 1, "post": {"size": [64, 64]}}
    dark = client.post("/v1/sprites/generate", json={**base, "kind": "humanoid", "lift": 1.0}).json()
    bright = client.post("/v1/sprites/generate", json={**base, "kind": "humanoid", "lift": 0.5}).json()

    def mean(b):
        a = np.asarray(_img(b["variants"][0]["image_base64"])).astype(float)
        return a[a[..., 3] > 0][:, :3].mean()

    assert mean(bright) > mean(dark)


def test_texture_roll_adds_shifted_seamless_variants(stub):
    r = client.post("/v1/textures/generate", json={"prompt": "stone wall", "seed": 3, "count": 2,
                                                  "roll": ["x", "xy"], "post": {"size": [48, 48]}})
    assert r.status_code == 200, r.text
    v = r.json()["variants"]
    assert len(v) == 6  # 2 seeds x (tile, rolled x, rolled xy)
    assert [x["seed"] for x in v] == [3, 3, 3, 4, 4, 4]
    assert len({x["path"] for x in v}) == 6
    assert client.post("/v1/textures/generate", json={"prompt": "x", "roll": ["y"], "tiling": "x"}).status_code == 422
