from __future__ import annotations

import gc
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from .config import settings


def _device() -> str:
    if settings.device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _dtype():
    return torch.float16 if _device() == "cuda" else torch.float32


@dataclass
class LoadedImage:
    model_id: str
    pipe: Any
    kind: str  # "sdxl" | "sd15"


@dataclass
class LoadedAudio:
    model_id: str
    model: Any
    processor: Any


class ModelManager:
    """Lazy-loads pipelines and keeps VRAM use predictable (12 GB target)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._image: Optional[LoadedImage] = None
        self._audio: Optional[LoadedAudio] = None

    def status(self) -> dict:
        gpu = None
        if torch.cuda.is_available():
            gpu = {
                "name": torch.cuda.get_device_name(0),
                "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024),
                "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 / 1024),
                "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 / 1024),
            }
        return {
            "device": _device(),
            "dtype": str(_dtype()).replace("torch.", ""),
            "gpu": gpu,
            "image_model_loaded": self._image.model_id if self._image else None,
            "audio_model_loaded": self._audio.model_id if self._audio else None,
            "defaults": {
                "image": settings.image_model,
                "audio": settings.audio_model,
            },
            "output_dir": str(settings.output_dir),
            "hf_home": str(settings.hf_home),
        }

    def _flush(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_image(self) -> None:
        if self._image is None:
            return
        del self._image
        self._image = None
        self._flush()

    def unload_audio(self) -> None:
        if self._audio is None:
            return
        del self._audio
        self._audio = None
        self._flush()

    def get_image(self, model_id: Optional[str] = None) -> LoadedImage:
        model_id = model_id or settings.image_model
        with self._lock:
            if self._image and self._image.model_id == model_id:
                return self._image
            if settings.keep_one_loaded:
                self.unload_audio()
            self.unload_image()
            self._image = self._load_image(model_id)
            return self._image

    def get_audio(self, model_id: Optional[str] = None) -> LoadedAudio:
        model_id = model_id or settings.audio_model
        with self._lock:
            if self._audio and self._audio.model_id == model_id:
                return self._audio
            if settings.keep_one_loaded:
                self.unload_image()
            self.unload_audio()
            self._audio = self._load_audio(model_id)
            return self._audio

    def _load_image(self, model_id: str) -> LoadedImage:
        from diffusers import AutoPipelineForText2Image

        device = _device()
        dtype = _dtype()

        # AutoPipeline picks SDXL vs SD1/2 etc. based on the model.
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            use_safetensors=True,
        )

        # Memory savers that matter on 12 GB.
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass

        # Offload keeps peak VRAM down; slight speed cost, worth it on 12 GB.
        offloaded = False
        if device == "cuda":
            try:
                pipe.enable_model_cpu_offload()
                offloaded = True
            except Exception:
                offloaded = False
        if not offloaded:
            pipe = pipe.to(device)

        kind = "sdxl" if "xl" in model_id.lower() else "sd"
        return LoadedImage(model_id=model_id, pipe=pipe, kind=kind)

    def _load_audio(self, model_id: str) -> LoadedAudio:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        device = _device()
        dtype = _dtype()
        processor = AutoProcessor.from_pretrained(model_id)
        model = MusicgenForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
        return LoadedAudio(model_id=model_id, model=model, processor=processor)


manager = ModelManager()
