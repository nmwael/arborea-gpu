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
    v = body["variants"][0]
    assert Image.open(v["path"]).size == (64, 64)
    assert Image.open(io.BytesIO(base64.b64decode(v["master_base64"]))).size == (896, 1152)
    rec = json.loads((Path(v["path"]).parent / "keeper.recipe.json").read_text(encoding="utf-8"))
    assert rec["inputs"]["seeds"] == [5, 6] and rec["endpoint"] == "/v1/portraits/generate"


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
    assert spec.tileable and spec.structure.size == (1024, 1024) and len(spec.references) == 1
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
    ({"post": {"size": [100, 100]}}, "integer factor"),          # 1024 % 100
    ({"post": {"size": [2048, 2048]}}, "larger"),
    ({"post": {"size": [1024, 1024], "palette": HEX, "dither": "fs"}}, "fs dither"),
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
