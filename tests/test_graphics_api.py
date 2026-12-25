"""Portrait/texture endpoints with the GPU runner stubbed out."""
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server.api as api
from server.graphics import runner

client = TestClient(api.app)
HEX = ["#0e0d0c", "#3d4352", "#7e6c54", "#d8d2c2"]


def _b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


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
        imgs = [
            Image.fromarray(rng.integers(0, 256, (spec.height, spec.width, 3), dtype=np.uint8))
            for _ in spec.seeds
        ]
        return runner.Output(imgs, 12, 1, [], bool(spec.references), spec.structure is not None)

    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(api.manager, "get_image", lambda model=None: _Loaded())
    return calls


def test_portrait_bust_post_and_recipe(stub):
    r = client.post("/v1/portraits/generate", json={
        "prompt": "a keeper", "seed": 5, "count": 2, "return_master": True,
        "post": {"size": [64, 64], "palette": HEX, "dither": "fs", "dither_strength": 0.3},
        "name": "keeper",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert [v["seed"] for v in body["variants"]] == [5, 6]
    spec = stub[0]
    assert (spec.width, spec.height, spec.tileable) == (896, 1152, False)
    assert "plinth" in spec.negative  # endpoint default negative
    assert spec.prompt.startswith("solo, single character") and "a keeper" in spec.prompt
    assert "character sheet" in spec.negative and "multiple views" in spec.negative
    v = body["variants"][0]
    assert Image.open(v["path"]).size == (64, 64)
    assert Image.open(io.BytesIO(base64.b64decode(v["master_base64"]))).size == (896, 1152)
    rec = json.loads((Path(v["path"]).parent / "keeper.recipe.json").read_text(encoding="utf-8"))
    assert rec["inputs"]["seeds"] == [5, 6] and rec["endpoint"] == "/v1/portraits/generate"


def test_portrait_single_subject_guard(stub):
    # A client negative, even '', keeps the guard; single_subject=false drops it.
    for neg in ("sunglasses", ""):
        client.post("/v1/portraits/generate", json={"prompt": "a keeper", "negative_prompt": neg})
    off = client.post("/v1/portraits/generate", json={"prompt": "a keeper", "single_subject": False})
    assert off.status_code == 200, off.text
    custom, empty, plain = stub
    assert "character sheet" in custom.negative and custom.negative.endswith("sunglasses")
    assert "character sheet" in empty.negative and "plinth" not in empty.negative
    assert plain.prompt == "a keeper" and "character sheet" not in plain.negative
    assert off.json()["recipe"]["inputs"]["prompt_used"] == "a keeper"


def test_texture_structure_style_licence_and_attribution(stub):
    ref = {
        "image_base64": _b64(Image.new("RGB", (64, 64), (90, 80, 70))),
        "license": "cc-by", "source_url": "https://example.org/a", "author": "A. Painter", "title": "Rocks",
    }
    r = client.post("/v1/textures/generate", json={
        "prompt": "slate wall", "seed": 1, "seam_preview": True,
        "structure": {"template": "bricks", "rows": 6, "cols": 4, "strength": 0.5},
        "style": {"references": [ref], "scale": 0.5},
        "post": {"size": [64, 64], "palette": HEX, "dither": "bayer4"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    spec = stub[0]
    assert spec.tileable and spec.structure.size == (1088, 1088) and len(spec.references) == 1
    assert body["attributions"] == ['"Rocks" by A. Painter, https://example.org/a, licensed CC BY']
    refs = body["recipe"]["inputs"]["references"]
    assert refs[0]["license"] == "cc-by" and len(refs[0]["sha256"]) == 64
    assert "image_base64" not in json.dumps(body["recipe"])
    v = body["variants"][0]
    assert Image.open(io.BytesIO(base64.b64decode(v["seam_preview_base64"]))).size == (128, 128)


@pytest.mark.parametrize("ref,fragment", [
    ({"license": "public-domain"}, "source_url"),
    ({"license": "cc-by", "source_url": "https://x"}, "author"),
    ({"license": "all-rights-reserved", "source_url": "https://x"}, "license"),
    ({}, "license"),
])
def test_reference_licence_gate(stub, ref, fragment):
    ref = {"image_base64": _b64(Image.new("RGB", (8, 8))), **ref}
    r = client.post("/v1/portraits/generate", json={"prompt": "x", "style": {"references": [ref]}})
    assert r.status_code == 422 and fragment in r.text
    assert not stub  # never reached the GPU


def test_own_reference_needs_no_url(stub):
    ref = {"image_base64": _b64(Image.new("RGB", (8, 8))), "license": "own"}
    r = client.post("/v1/portraits/generate", json={"prompt": "x", "style": {"references": [ref]}})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("payload,fragment", [
    ({"post": {"size": [100, 100]}, "width": 1024, "height": 1024}, "integer factor"),  # 1024 % 100
    ({"post": {"size": [2048, 2048]}}, "larger"),
    ({"post": {"size": [1080, 1080], "palette": HEX, "dither": "fs"}}, "fs dither"),
    ({"post": {"palette": ["#000000"]}}, "palette"),
    ({"width": 1020}, "multiple of 8"),
])
def test_texture_rejects_before_gpu(stub, payload, fragment):
    r = client.post("/v1/textures/generate", json={"prompt": "x", **payload})
    assert r.status_code == 422 and fragment in r.text, r.text
    assert not stub


def test_runner_rejects_sdxl_features_on_other_models():
    class L:
        kind, model_id, pipe, ip_adapter = "sd", "other/model", None, False
    with pytest.raises(runner.RunnerError):
        runner.run(None, L(), runner.Spec("p", None, 512, 512, 1, 1.0, [1], tileable=True), "cpu")


def _palette_of(v):
    img = Image.open(io.BytesIO(base64.b64decode(v["image_base64"]))).convert("RGB")
    return {tuple(p) for p in np.asarray(img).reshape(-1, 3)}


def test_standard_post_is_aga_128_shared_216(stub):
    r = client.post("/v1/portraits/generate", json={"prompt": "a keeper", "seed": 1, "count": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    pal = body["palette"]
    assert 2 < len(pal) <= 128
    allowed = {tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in pal}
    for v in body["variants"]:
        assert (v["width"], v["height"]) == (216, 216)
        assert _palette_of(v) <= allowed  # every variant maps to the one shared palette
    post = body["recipe"]["request"]["post"]
    assert post["palette_auto"] == 128 and post["dither"] == "bayer4" and post["cleanup"] is True


def test_standard_texture_master_is_1080(stub):
    r = client.post("/v1/textures/generate", json={"prompt": "slate wall", "seed": 1})
    assert r.status_code == 200, r.text
    assert (stub[0].width, stub[0].height) == (1080, 1080)
    assert (r.json()["variants"][0]["width"]) == 216


def test_partial_post_keeps_standard_and_locks_client_palette(stub):
    r = client.post("/v1/portraits/generate", json={"prompt": "x", "seed": 2, "post": {"palette": HEX}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["palette"][:4] == HEX and len(body["palette"]) > 4
    assert body["variants"][0]["width"] == 216


def test_null_switches_standard_parts_off(stub):
    r = client.post("/v1/portraits/generate", json={"prompt": "x", "seed": 3, "post": {"palette_auto": None, "size": None}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["palette"] is None and body["variants"][0]["width"] == 896  # bust of the 896-wide master
    r = client.post("/v1/portraits/generate", json={"prompt": "x", "seed": 3, "post": {"size": [64, 64]}})
    assert r.json()["variants"][0]["width"] == 64
