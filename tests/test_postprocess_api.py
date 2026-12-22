import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.api import app

client = TestClient(app)

HEX = ["#0e0d0c", "#3d4352", "#7e6c54", "#d8d2c2", "#2f4a35", "#a8823a"]


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _decode(s: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(s)))


def _noise(w=256, h=256, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


@pytest.mark.parametrize("dither", ["none", "bayer4", "fs"])
def test_postprocess_palette_and_size(dither):
    r = client.post(
        "/v1/images/postprocess",
        json={
            "image_base64": _b64(_noise()),
            "tileable": True,
            "post": {"size": [64, 64], "palette": HEX, "dither": dither},
            "name": f"test-{dither}",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    v = body["variants"][0]
    img = _decode(v["image_base64"]).convert("RGBA")
    assert img.size == (64, 64) == (v["width"], v["height"])
    allowed = {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in HEX}
    used = {tuple(p[:3]) for p in np.asarray(img).reshape(-1, 4)}
    assert used <= allowed
    assert v["colors_used"] == len(used)

    recipe_path = Path(v["path"]).with_suffix(".recipe.json")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert recipe == body["recipe"]
    assert "image_base64" not in recipe["request"]
    assert len(recipe["inputs"]["image_sha256"]) == 64


def test_postprocess_accepts_gpl_and_bust_crop():
    gpl = "GIMP Palette\nName: t\n#\n 14 13 12 void\n240 234 216 bone\n"
    r = client.post(
        "/v1/images/postprocess",
        json={
            "image_base64": _b64(_noise(896, 1152)),
            "crop": "bust",
            "post": {"size": [64, 64], "palette_gpl": gpl},
            "return_base64": False,
        },
    )
    assert r.status_code == 200, r.text
    v = r.json()["variants"][0]
    assert v["image_base64"] is None
    assert Image.open(v["path"]).size == (64, 64)
    assert v["colors_used"] <= 2


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"image_base64": "not base64!!"}, 400),
        ({"image_base64": base64.b64encode(b"hello").decode()}, 400),
        ({"post": {"size": [512, 512]}}, 422),               # bigger than the image
        ({"tileable": True, "post": {"size": [100, 100]}}, 422),  # 256 % 100 != 0
        ({"post": {"palette": ["#000000"]}}, 422),           # one colour
        ({"post": {"dither": "fs"}}, 422),                   # dither without palette
        ({"post": {"palette": HEX, "palette_gpl": "GIMP Palette\n"}}, 422),
    ],
)
def test_postprocess_rejects_bad_requests(payload, status):
    body = {"image_base64": _b64(_noise())}
    body.update(payload)
    r = client.post("/v1/images/postprocess", json=body)
    assert r.status_code == status, r.text
