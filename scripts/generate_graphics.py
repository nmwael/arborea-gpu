#!/usr/bin/env python
"""CLI client for /v1/portraits/generate and /v1/textures/generate (stdlib only).

Writes every variant (final, optional master, optional seam preview) plus the
recipe next to --out-dir, so it works from inside a container that cannot see
the host's output paths.

  # Server standard: AGA 128-colour palette shared by the variants, 96x96, bayer4, cleanup.
  # palette.gpl colours stay locked inside the 128.
  python scripts/generate_graphics.py portrait --prompt-file brief.txt \\
      --palette-gpl palette.gpl --count 4 --out-dir out/

  python scripts/generate_graphics.py texture --prompt "slate block wall ..." \\
      --template bricks --rows 6 --cols 4 --palette-gpl palette.gpl \\
      --reference "golden.png|own" --seam-preview --out-dir out/

References: "PATH|LICENSE[|SOURCE_URL[|AUTHOR]]", LICENSE one of cc0, public-domain,
own, cc-by. Example: "rocks.png|public-domain|https://example.org/item/1"
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = os.getenv("VGI_API_BASE", "http://127.0.0.1:8188")


def b64file(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def parse_reference(spec: str) -> dict:
    """PATH|LICENSE[|SOURCE_URL[|AUTHOR]] ('|' because paths and URLs contain ':')."""
    parts = spec.split("|")
    ref = {
        "image_base64": b64file(parts[0]),
        "license": parts[1] if len(parts) > 1 and parts[1] else "own",
        "title": Path(parts[0]).name,
    }
    if len(parts) > 2 and parts[2]:
        ref["source_url"] = parts[2]
    if len(parts) > 3 and parts[3]:
        ref["author"] = parts[3]
    return ref


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["portrait", "texture"])
    p.add_argument("--prompt")
    p.add_argument("--prompt-file")
    p.add_argument("--negative", default=None, help="Override the endpoint's default negative prompt.")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--name", default=None)
    # post
    p.add_argument("--size", type=int, nargs="+", help="Final size: N or W H.")
    p.add_argument("--resample", choices=["box", "lanczos", "nearest"], default=None)
    p.add_argument("--palette-gpl", help="GIMP .gpl palette file.")
    p.add_argument("--palette", nargs="+", help="#rrggbb colours (instead of --palette-gpl).")
    p.add_argument("--dither", choices=["none", "bayer4", "bayer8", "fs"], default=None)
    p.add_argument("--strength", type=float, default=None, help="Dither strength 0..1.")
    p.add_argument("--alpha", choices=["keep", "opaque", "binary"], default=None)
    p.add_argument("--palette-auto", type=int, default=None,
                   help="Shared N-colour palette from this call's images; --palette/--palette-gpl colours stay locked.")
    p.add_argument("--channel-bits", type=int, choices=[8, 4], default=None, help="8 = AGA 24-bit, 4 = OCS/ECS 12-bit.")
    p.add_argument("--cleanup", action=argparse.BooleanOptionalAction, default=None,
                   help="Remove isolated stray pixels (keeps checkerboard dither).")
    p.add_argument("--no-standard", action="store_true",
                   help="Switch off the server's standard post (AGA 128 shared, 96x96) except what you set.")
    # style
    p.add_argument("--reference", action="append", default=[], help="PATH|LICENSE[|URL[|AUTHOR]] (repeatable, max 3).")
    p.add_argument("--style-scale", type=float, default=0.6)
    p.add_argument("--style-mode", choices=["style", "full"], default="style")
    # portrait
    p.add_argument("--crop", choices=["bust", "none"], default="bust")
    # texture
    p.add_argument("--no-tile", action="store_true", help="Texture: disable seamless tiling (e.g. doors).")
    p.add_argument("--template", choices=["bricks", "flagstones", "planks", "none"], default="none")
    p.add_argument("--template-file", help="Own edge map (white lines on black) instead of --template.")
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--jitter", type=float, default=0.15)
    p.add_argument("--template-seed", type=int, default=0)
    p.add_argument("--structure-strength", type=float, default=0.5)
    p.add_argument("--seam-preview", action="store_true")
    # output
    p.add_argument("--out-dir", default=".")
    p.add_argument("--master", action="store_true", help="Also download the full-size master images.")
    p.add_argument("--url", default=None)
    args = p.parse_args()

    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt
    if not prompt:
        print("error: --prompt or --prompt-file is required", file=sys.stderr)
        return 2

    # Only fields set here are sent; the server merges them over its standard post.
    post: dict = {}
    if args.no_standard:
        post = {"size": None, "palette_auto": None, "dither": None, "dither_strength": None, "cleanup": None}
    for key, val in (("resample", args.resample), ("dither", args.dither), ("dither_strength", args.strength),
                     ("alpha", args.alpha), ("channel_bits", args.channel_bits), ("cleanup", args.cleanup),
                     ("palette_auto", args.palette_auto)):
        if val is not None:
            post[key] = val
    if args.size:
        post["size"] = args.size * 2 if len(args.size) == 1 else args.size[:2]
    if args.palette_gpl:
        post["palette_gpl"] = Path(args.palette_gpl).read_text(encoding="utf-8")
    elif args.palette:
        post["palette"] = args.palette

    payload: dict = {"prompt": prompt, "count": args.count, "seed": args.seed, "steps": args.steps,
                     "model": args.model, "name": args.name, "post": post, "return_base64": True,
                     "return_master": args.master}
    for key, val in (("negative_prompt", args.negative), ("guidance_scale", args.guidance),
                     ("width", args.width), ("height", args.height)):
        if val is not None:
            payload[key] = val
    if args.reference:
        payload["style"] = {"references": [parse_reference(r) for r in args.reference],
                            "scale": args.style_scale, "mode": args.style_mode}
    if args.kind == "portrait":
        payload["crop"] = args.crop
    else:
        payload["tileable"] = not args.no_tile
        payload["seam_preview"] = args.seam_preview
        structure = {"rows": args.rows, "cols": args.cols, "jitter": args.jitter,
                     "template_seed": args.template_seed, "strength": args.structure_strength}
        if args.template_file:
            structure["template_base64"] = b64file(args.template_file)
        else:
            structure["template"] = args.template
        payload["structure"] = structure

    url = args.url or f"{API_BASE}/v1/{args.kind}s/generate"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"error: HTTP {e.code}: {e.read().decode(errors='replace')}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = args.name or args.kind
    written = []
    for i, v in enumerate(body["variants"]):
        for key, suffix in (("image_base64", ""), ("master_base64", ".master"), ("seam_preview_base64", ".seams")):
            if v.get(key):
                path = out / f"{stem}-{i}{suffix}.png"
                path.write_bytes(base64.b64decode(v.pop(key)))
                written.append(str(path.resolve()))
            v.pop(key, None)
    (out / f"{stem}.recipe.json").write_text(json.dumps(body["recipe"], indent=2), encoding="utf-8")
    body["written"] = written
    body.pop("recipe")
    print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
