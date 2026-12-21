#!/usr/bin/env python
"""Simple CLI client for audio generation."""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

API_BASE = os.getenv("VGI_API_BASE", "http://127.0.0.1:8188")
DEFAULT_URL = os.getenv("VGI_AUDIO_URL") or f"{API_BASE}/v1/audio/generate"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--name", help="Output name (file stem)")
    p.add_argument("--out", help="Local output path (writes base64 response; works inside devcontainer)")
    p.add_argument("--duration", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--url", default=DEFAULT_URL)
    args = p.parse_args()

    payload = {
        "prompt": args.prompt,
        "duration": args.duration,
        "seed": args.seed,
        "model": args.model,
        "name": args.name,
        "return_base64": bool(args.out),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(args.url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.out:
        encoded = body.get("audio_base64")
        if not encoded:
            print("error: server did not return audio_base64", file=sys.stderr)
            return 1
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(encoded))
        body = {**body, "local_path": str(out.resolve())}
        body.pop("audio_base64", None)

    print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
