#!/usr/bin/env python
"""CLI client for /v1/audio/generate (music or SFX, Amiga 8-bit standard by default)."""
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
DEFAULT_URL = os.getenv("VGI_AUDIO_URL") or f"{API_BASE}/v1/audio/generate"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--name", help="Output name (file stem)")
    p.add_argument("--out", help="Local output path (writes base64 response; works inside devcontainer)")
    p.add_argument("--duration", type=float, default=None, help="seconds (server default 8; with --reference it follows the reference)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--engine", choices=["music", "sfx"], default="music",
                   help="music = MusicGen (max 30 s), sfx = Stable Audio Open (max 47 s, gated licence)")
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--lyrics", default=None, help="ACE-Step: lyrics (omit for instrumental)")
    p.add_argument("--vocal-language", default=None, help='ACE-Step: language code of the lyrics, e.g. "da", "de", "ja" (server default en)')
    p.add_argument("--bpm", type=int, default=None, help="ACE-Step: tempo hint")
    p.add_argument("--keyscale", default=None, help='ACE-Step: key hint, e.g. "D minor"')
    p.add_argument("--timesignature", choices=["2", "3", "4", "6"], default=None, help="ACE-Step: beats per bar")
    p.add_argument("--reference", default=None, help="ACE-Step cover mode: audio file to re-render in the prompt's style")
    p.add_argument("--cover-strength", type=float, default=None, help="cover mode: 0..1, higher stays closer (server default 0.7)")
    p.add_argument("--steps", type=int, default=None, help="sfx engine diffusion steps")
    p.add_argument("--loop", action="store_true", help="seamless loop (equal-power crossfade)")
    p.add_argument("--format", choices=["wav", "ogg"], default=None)
    p.add_argument("--bits", type=int, choices=[8, 16], default=None)
    p.add_argument("--sample-rate", type=int, default=None)
    p.add_argument("--amiga-filter", action="store_true", help="3.3 kHz Amiga LED low-pass")
    p.add_argument("--mono", action="store_true")
    p.add_argument("--fade-in", type=float, default=None)
    p.add_argument("--fade-out", type=float, default=None)
    p.add_argument("--raw", action="store_true", help="skip the Amiga standard post; return the raw master")
    p.add_argument("--url", default=DEFAULT_URL)
    args = p.parse_args()

    payload = {
        "prompt": args.prompt,
        "engine": args.engine,
        "return_base64": bool(args.out),
    }
    for key, val in (("seed", args.seed), ("model", args.model), ("name", args.name),
                     ("negative_prompt", args.negative_prompt), ("steps", args.steps), ("duration", args.duration),
                     ("lyrics", args.lyrics), ("vocal_language", args.vocal_language), ("bpm", args.bpm), ("keyscale", args.keyscale), ("timesignature", args.timesignature),
                     ("cover_strength", args.cover_strength)):
        if val is not None:
            payload[key] = val
    if args.reference:
        payload["reference_audio_base64"] = base64.b64encode(Path(args.reference).read_bytes()).decode("ascii")
    if args.raw:
        payload["post"] = None
    else:
        post = {}
        for key, val in (("format", args.format), ("bits", args.bits), ("sample_rate", args.sample_rate),
                         ("fade_in_s", args.fade_in), ("fade_out_s", args.fade_out)):
            if val is not None:
                post[key] = val
        if args.loop:
            post["loop"] = True
        if args.amiga_filter:
            post["amiga_filter"] = True
        if args.mono:
            post["channels"] = "mono"
        if post:
            payload["post"] = post
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(args.url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"error: HTTP {e.code}: {e.read().decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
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
