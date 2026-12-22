#!/usr/bin/env python
"""End-to-end GPU smoke test against a running server (stdlib only).

  python scripts/gpu_smoke.py [--base http://127.0.0.1:8188] [--out DIR]

Checks: health; a long (>77 token) portrait prompt is chunked, not truncated;
the same seed reproduces the same image; an 'own' style reference and a
tileable brick texture run; the texture's wrap-around seam is no rougher than
its interior; /v1/images/generate still works with the IP-Adapter loaded.
Exits 1 on the first failed check.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PALETTE = ["#0e0d0c", "#28231e", "#5b4a3a", "#7e6c54", "#a8916c", "#d8d2c2",
           "#1f3a3d", "#4f8585", "#3d4352", "#7d8696", "#6b231c", "#a8823a"]

PORTRAIT = (
    "weathered middle-aged lighthouse keeper, broad shoulders, heavy dark teal sea coat with brass "
    "buttons, short grey beard, wind-flattened hair, salt-bleached eyebrows, a brass tide-needle pinned "
    "at the throat, three-quarter view, oil painting, head and shoulders portrait, painterly early 1990s "
    "VGA fantasy RPG character portrait, chiaroscuro light from upper left, dark muted background, "
    "earthy palette, visible brushstrokes, the last words of this long prompt mention a red scarf"
)
TEXTURE = (
    "flat front-on orthographic seamless game texture, even diffuse ambient lighting, no cast shadows, "
    "cold grey slate block wall with salt crust in the mortar, weathered hand-painted early-1990s VGA "
    "CRPG dungeon art, earthy muted colours"
)


def post(base, path, payload, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"FAIL {path} -> HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}") from None
    return body, time.time() - t


def png(b64):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def seam_ratio(img) -> float:
    """Colour jump across the wrap seam / largest jump between interior
    neighbouring rows/columns, worst axis. A structure guide can put a mortar
    line right on the edge, so a correct seam may jump as much as the sharpest
    mortar edge, but not more. Mortar edges are only ~1% of the rows at 1024 px,
    so a percentile reference misses them. Measured at 1024: correct tiles
    0.59-0.77, tiling switched off 1.53-2.19. <= 1.0 passes."""
    import numpy as np
    a = np.asarray(img.convert("RGB")).astype(float)
    ratios = []
    for axis in (0, 1):
        interior = np.abs(np.diff(a, axis=axis)).mean(axis=(1 - axis, 2))
        seam = np.abs(np.take(a, 0, axis=axis) - np.take(a, -1, axis=axis)).mean()
        ratios.append(seam / max(interior.max(), 1e-6))
    return max(ratios)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=os.getenv("VGI_API_BASE", "http://127.0.0.1:8188"))
    p.add_argument("--out", default="outputs/smoke")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--portrait-size", type=int, nargs=2, default=[896, 1152], metavar=("W", "H"))
    p.add_argument("--texture-size", type=int, default=1024, help="Must be a multiple of 64.")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        ok &= bool(cond)
        return cond

    with urllib.request.urlopen(args.base + "/health", timeout=10) as r:
        health = json.loads(r.read())
    check(health.get("ok"), f"health ({health.get('gpu', {}).get('name')}, low_vram={health.get('low_vram')})")

    portrait = {
        "prompt": PORTRAIT, "seed": 1234, "steps": args.steps, "return_master": True,
        "width": args.portrait_size[0], "height": args.portrait_size[1],
        "post": {"size": [64, 64], "palette": PALETTE, "dither": "fs", "dither_strength": 0.35},
        "name": "smoke-portrait",
    }
    a, ta = post(args.base, "/v1/portraits/generate", portrait)
    inputs = a["recipe"]["inputs"]
    check(inputs["prompt_chunks"] > 1 and not a["warnings"],
          f"long prompt chunked: {inputs['prompt_tokens']} tokens in {inputs['prompt_chunks']} chunks ({ta:.0f}s)")
    master_a = png(a["variants"][0]["master_base64"])
    master_a.save(out / "portrait-master.png")
    png(a["variants"][0]["image_base64"]).save(out / "portrait-64.png")

    b, _ = post(args.base, "/v1/portraits/generate", portrait)
    import numpy as np
    diff = np.abs(np.asarray(master_a).astype(int) - np.asarray(png(b["variants"][0]["master_base64"])).astype(int))
    check(diff.mean() < 1.0, f"same seed reproduces the master (mean abs diff {diff.mean():.3f})")

    buf = io.BytesIO()
    master_a.save(buf, format="PNG")
    ref = {"image_base64": base64.b64encode(buf.getvalue()).decode(), "license": "own", "title": "smoke portrait"}
    texture = {
        "prompt": TEXTURE, "seed": 7, "steps": args.steps, "count": 2, "tileable": True,
        "width": args.texture_size, "height": args.texture_size,
        "structure": {"template": "bricks", "rows": 6, "cols": 4, "strength": 0.5},
        "style": {"references": [ref], "scale": 0.5, "mode": "style"},
        "post": {"size": [64, 64], "palette": PALETTE, "dither": "bayer4", "dither_strength": 0.4},
        "return_master": True, "seam_preview": True, "name": "smoke-texture",
    }
    t, tt = post(args.base, "/v1/textures/generate", texture)
    models = t["recipe"]["inputs"]["models"]
    check("ip_adapter" in models and "t2i_adapter" in models, f"texture used style + structure ({tt:.0f}s for 2)")
    for i, v in enumerate(t["variants"]):
        m = png(v["master_base64"])
        m.save(out / f"texture-{i}-master.png")
        png(v["image_base64"]).save(out / f"texture-{i}-64.png")
        png(v["seam_preview_base64"]).save(out / f"texture-{i}-seams.png")
        r = seam_ratio(m)
        check(r <= 1.0, f"texture {i} seam ratio {r:.2f} (<= 1.0: seam no rougher than the roughest interior line)")

    g, tg = post(args.base, "/v1/images/generate", {
        "prompt": "a small brass bell on dark wood, painterly", "width": 768, "height": 768,
        "steps": args.steps, "seed": 3, "return_base64": True,
    })
    check(g.get("ok") and g.get("image_base64"), f"/v1/images/generate with IP-Adapter resident ({tg:.0f}s)")

    with urllib.request.urlopen(args.base + "/health", timeout=10) as r:
        gpu = json.loads(r.read()).get("gpu") or {}
    print(f"server VRAM now: {gpu.get('vram_allocated_mb')} MB allocated, {gpu.get('vram_reserved_mb')} MB reserved")
    print(f"\nimages in {out.resolve()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
