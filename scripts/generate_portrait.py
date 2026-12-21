#!/usr/bin/env python
"""Simple CLI client for the local Visual GPU Inference server.

Usage:
  python scripts/generate_portrait.py --name brannoc-tull --prompt "..."
  python scripts/generate_portrait.py --name brannoc-tull --prompt-file prompt.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8188/v1/images/generate"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", help="Prompt text")
    p.add_argument("--prompt-file", help="Read prompt from a file")
    p.add_argument("--name", help="Output name (file stem)")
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
        prompt = open(args.prompt_file, "r", encoding="utf-8").read().strip()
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
    }
    if args.negative:
        payload["negative_prompt"] = args.negative

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(args.url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
