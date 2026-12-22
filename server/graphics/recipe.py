"""Reproducibility record written next to every graphics output."""
from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

_PACKAGES = ("numpy", "pillow", "torch", "diffusers", "transformers")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def scrub(obj):
    """Drop base64 payloads (``*_base64`` keys) from a dumped request."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if not k.endswith("_base64")}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj


def build(endpoint: str, request: dict, inputs: dict | None = None) -> dict:
    """``request`` must already be stripped of base64 blobs."""
    return {
        "endpoint": endpoint,
        "request": request,
        "inputs": inputs or {},
        "versions": versions(),
    }


def write(path: Path, recipe: dict) -> None:
    path.write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8")
