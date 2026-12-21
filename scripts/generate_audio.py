#!/usr/bin/env python
"""Simple CLI client for audio generation."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8188/v1/audio/generate"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--name", help="Output name (file stem)")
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
    }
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
