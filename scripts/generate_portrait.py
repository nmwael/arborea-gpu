#!/usr/bin/env python
"""Simple CLI client for the local Visual GPU Inference server.

Usage:
  python scripts/generate_portrait.py --name brannoc-tull --prompt "..."
  python scripts/generate_portrait.py --name brannoc-tull --prompt-file prompt.txt

Inside the Arborea devcontainer, set:
  VGI_API_URL=http://host.docker.internal:8188/v1/images/generate
and add --out /workspaces/arborea/art/generated/<name>.png to write locally.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

API_BASE = os.getenv("VGI_API_BASE", "http://127.0.0.1:8188")
DEFAULT_URL = (
    os.getenv("VGI_IMAGE_URL")
    or os.getenv("VGI_API_URL")
    or f"{API_BASE}/v1/images/generate"
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", help="Prompt text")
    p.add_argument("--prompt-file", help="Read prompt from a file")
    p.add_argument("--name", help="Output name (file stem)")
    p.add_argument("--out", help="Local output path (writes base64 response; works inside devcontainer)")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--negative", default=None)
    p.add_argument("--url", default=DEFAULT_URL)
    args = p.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        print("error: --prompt or --prompt-file is required", file=sys.stderr)
        return 2

    payload = {
        "prompt": prompt,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "seed": args.seed,
        "model": args.model,
        "name": args.name,
        "return_base64": bool(args.out),
    }
    if args.negative:
        payload["negative_prompt"] = args.negative

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(args.url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.out:
        encoded = body.get("image_base64")
        if not encoded:
            print("error: server did not return image_base64", file=sys.stderr)
            return 1
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(encoded))
        body = {**body, "local_path": str(out.resolve())}
        body.pop("image_base64", None)

    print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
