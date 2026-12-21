#!/usr/bin/env python
"""Generate an Arborea companion portrait using the local GPU API.

Reads a character brief from an Arborea checkout and writes the generated PNG
into that checkout. Designed to run from inside the Arborea devcontainer with:

  VGI_API_URL=http://host.docker.internal:8188/v1/images/generate

Example:
  python scripts/arborea_portrait.py \
    --repo /workspaces/arborea \
    --character saltwatch/brannoc-tull \
    --out art/generated/portraits/brannoc-tull.png
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

API_BASE = os.getenv("VGI_API_BASE", "http://127.0.0.1:8188")
DEFAULT_URL = (
    os.getenv("VGI_IMAGE_URL")
    or os.getenv("VGI_API_URL")
    or f"{API_BASE}/v1/images/generate"
)

STYLE_TEMPLATE = (
    "Painterly dark-fantasy RPG companion portrait bust, three-quarter framing, "
    "dramatic chiaroscuro lighting from the upper left, rich saturated 256-colour "
    "palette, highly detailed face, original character design in the spirit of "
    "classic 1990s computer-RPG companion portraits but entirely original artwork, "
    "dark muted background, no text, no watermark."
)


def portrait_section(markdown: str) -> str:
    lines = markdown.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "## portrait":
            start = i + 1
            break
    if start is None:
        raise ValueError("character file has no ## Portrait section")
    collected: list[str] = []
    for line in lines[start:]:
        if line.startswith("## "):
            break
        if line.strip():
            collected.append(line.strip())
    return "\n".join(collected)


def clean_brief(section: str) -> str:
    # Soften markdown-only syntax for the image model.
    section = section.replace("**", "").replace("`", "")
    section = re.sub(r"^-\s+", "• ", section, flags=re.MULTILINE)
    section = re.sub(r"^\s*•\s*", "• ", section, flags=re.MULTILINE)
    return section.strip()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=os.getenv("ARBOREA_ROOT", "/workspaces/arborea"))
    p.add_argument("--character", required=True, help="Path under docs/lore/characters, e.g. saltwatch/brannoc-tull")
    p.add_argument("--out", help="Output PNG path inside the repo (default: art/generated/portraits/<slug>.png)")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", default=None)
    args = p.parse_args()

    repo = Path(args.repo).resolve()
    rel = args.character.strip().replace("\\", "/")
    if not rel.endswith(".md"):
        rel += ".md"
    char_file = repo / "docs" / "lore" / "characters" / rel
    if not char_file.exists():
        print(f"error: character file not found: {char_file}", file=sys.stderr)
        return 2

    markdown = char_file.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", markdown, flags=re.MULTILINE)
    character_name = title_match.group(1).strip() if title_match else char_file.stem
    brief = clean_brief(portrait_section(markdown))
    prompt = (
        f"{character_name}. {STYLE_TEMPLATE}\n\n"
        f"Character portrait brief (follow it closely):\n{brief}"
    )

    slug = char_file.stem
    if not args.out:
        args.out = str(repo / "art" / "generated" / "portraits" / f"{slug}.png")
    out = Path(args.out)
    if not out.is_absolute():
        out = repo / out

    payload = {
        "prompt": prompt,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "seed": args.seed,
        "model": args.model,
        "name": f"arborea-{slug}",
        "return_base64": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(args.url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    encoded = body.get("image_base64")
    if not encoded:
        print(f"error: no image_base64 in response: {body}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(encoded))

    body.pop("image_base64", None)
    print(json.dumps({**body, "local_path": str(out.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
