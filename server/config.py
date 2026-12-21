from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    host: str = _env("VGI_HOST", "127.0.0.1")
    port: int = int(_env("VGI_PORT", "8188"))
    device: str = _env("VGI_DEVICE", "cuda")

    # Model defaults chosen to fit an RTX 5070 (12 GB).
    image_model: str = _env("VGI_IMAGE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
    image_variant: str = _env("VGI_IMAGE_VARIANT", "")
    # CPU offload crashes the Windows CPU allocator during SDXL VAE decode; keep images on GPU.
    image_cpu_offload: bool = _env("VGI_IMAGE_CPU_OFFLOAD", "0") in ("1", "true", "True")
    audio_model: str = _env("VGI_AUDIO_MODEL", "facebook/musicgen-small")

    root: Path = Path(_env("VGI_ROOT", str(Path(__file__).resolve().parents[1])))
    hf_home: Path = Path(_env("VGI_HF_HOME", str(Path(__file__).resolve().parents[1] / "models")))
    output_dir: Path = Path(_env("VGI_OUTPUT_DIR", str(Path(__file__).resolve().parents[1] / "outputs")))

    # Keep both fp16 SDXL and MusicGen-small resident by default. Reloading a
    # pipeline after unload is unstable on Windows; both fit in 12 GB VRAM.
    keep_one_loaded: bool = _env("VGI_KEEP_ONE_LOADED", "0") in ("1", "true", "True")

    # Safety: local-only by default. Set to 1 to skip the localhost bind check.
    allow_nonlocal: bool = _env("VGI_ALLOW_NONLOCAL", "0") in ("1", "true", "True")


settings = Settings()

# Make sure Hugging Face caches land on E: (not the system drive).
# Use direct assignment (not setdefault) so the E: path always wins over
# any pre-existing HF_HOME / HUGGINGFACE_HUB_CACHE in the environment.
os.environ["HF_HOME"] = str(settings.hf_home)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(settings.hf_home / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(settings.hf_home / "transformers")

settings.output_dir.mkdir(parents=True, exist_ok=True)
(settings.output_dir / "images").mkdir(parents=True, exist_ok=True)
(settings.output_dir / "audio").mkdir(parents=True, exist_ok=True)
settings.hf_home.mkdir(parents=True, exist_ok=True)
