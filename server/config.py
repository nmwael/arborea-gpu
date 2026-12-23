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
    # Sound effects / ambience. Gated on Hugging Face (Stability AI Community License):
    # accept it on the model page and log in (`hf auth login`) before first use.
    sfx_model: str = _env("VGI_SFX_MODEL", "stabilityai/stable-audio-open-1.0")

    # Low-VRAM mode: SDXL text encoders (~1.6 GB) and the IP-Adapter image
    # encoder (~1.3 GB) live in system RAM and visit the GPU only while they
    # encode, so they never share VRAM with denoising. Costs <1 s per request.
    low_vram: bool = _env("VGI_LOW_VRAM", "0") in ("1", "true", "True")

    # fp16-safe SDXL VAE (no fp32 upcast on decode). Set to "none" to keep the stock VAE.
    sdxl_vae: str = _env("VGI_SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix")

    # Graphics adapters (SDXL). ViT-H IP-Adapter: its encoder is ~1/3 the size of ViT-bigG.
    ip_adapter_repo: str = _env("VGI_IP_ADAPTER_REPO", "h94/IP-Adapter")
    ip_adapter_subfolder: str = _env("VGI_IP_ADAPTER_SUBFOLDER", "sdxl_models")
    ip_adapter_weight: str = _env("VGI_IP_ADAPTER_WEIGHT", "ip-adapter-plus_sdxl_vit-h.safetensors")
    ip_adapter_encoder: str = _env("VGI_IP_ADAPTER_ENCODER", "models/image_encoder")
    t2i_adapter: str = _env("VGI_T2I_ADAPTER", "TencentARC/t2i-adapter-canny-sdxl-1.0")
    t2i_adapter_variant: str = _env("VGI_T2I_ADAPTER_VARIANT", "fp16")
    # Sprite cut-out: rembg model (MIT, ONNX on CPU, ~1 s per image), stored under models/rembg.
    cutout_model: str = _env("VGI_CUTOUT_MODEL", "isnet-general-use")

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
os.environ["U2NET_HOME"] = str(settings.hf_home / "rembg")

settings.output_dir.mkdir(parents=True, exist_ok=True)
(settings.output_dir / "images").mkdir(parents=True, exist_ok=True)
(settings.output_dir / "audio").mkdir(parents=True, exist_ok=True)
for _sub in ("portraits", "textures", "sprites", "postprocess"):
    (settings.output_dir / _sub).mkdir(parents=True, exist_ok=True)
settings.hf_home.mkdir(parents=True, exist_ok=True)
