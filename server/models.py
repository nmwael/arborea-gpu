from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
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
    kind: str  # "sdxl" | "sd"
    ip_adapter: bool = False
    adapter_pipe: Any = None  # StableDiffusionXLAdapterPipeline sharing pipe's modules


@dataclass
class LoadedAudio:
    model_id: str
    model: Any  # MusicGen model, or a StableAudioPipeline for sfx
    processor: Any
    kind: str = "music"  # "music" | "sfx" | "ace"


class ModelManager:
    """Lazy-loads pipelines and keeps VRAM use predictable (12 GB target)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._image: Optional[LoadedImage] = None
        self._audio: Optional[LoadedAudio] = None

    @property
    def low_vram(self) -> bool:
        return settings.low_vram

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
            "low_vram": settings.low_vram,
            "ip_adapter_loaded": bool(self._image and self._image.ip_adapter),
            "t2i_adapter_loaded": bool(self._image and self._image.adapter_pipe is not None),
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
        # Release accelerate CPU-offload hooks before deleting the pipeline.
        pipe = getattr(self._image, "pipe", None)
        try:
            if pipe is not None and hasattr(pipe, "maybe_free_model_hooks"):
                pipe.maybe_free_model_hooks()
        except Exception:
            pass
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

    def ensure_ip_adapter(self, loaded: LoadedImage) -> None:
        """Load the IP-Adapter into the base pipeline once; it stays resident."""
        if loaded.ip_adapter:
            return
        with self._lock:
            if loaded.ip_adapter:
                return
            from transformers import CLIPVisionModelWithProjection

            pipe = loaded.pipe
            # load_ip_adapter re-instantiates the current attention processor
            # classes without arguments, which fails for SlicedAttnProcessor.
            # Slicing isn't needed with PyTorch SDPA, so drop it first.
            try:
                pipe.disable_attention_slicing()
            except Exception:
                pass
            # Register the image encoder ourselves, in fp16. diffusers' own path
            # materializes it in fp32 in CPU RAM first, which exhausts the
            # Windows commit limit with SDXL already loaded.
            if getattr(pipe, "image_encoder", None) is None:
                pipe.register_modules(image_encoder=self._load_image_encoder(CLIPVisionModelWithProjection))
            pipe.load_ip_adapter(
                settings.ip_adapter_repo,
                subfolder=settings.ip_adapter_subfolder,
                weight_name=settings.ip_adapter_weight,
            )
            if loaded.adapter_pipe is not None:
                loaded.adapter_pipe.register_modules(image_encoder=pipe.image_encoder,
                                                     feature_extractor=pipe.feature_extractor)
            loaded.ip_adapter = True

    @staticmethod
    def _load_image_encoder(cls):
        """fp16 image encoder. The upstream file is fp32 (2.5 GB); convert it once
        to an fp16 copy (1.3 GB) under the model cache so later loads map half
        as much memory. Lives in RAM in low-VRAM mode, else on the GPU."""
        target = "cpu" if settings.low_vram or _device() != "cuda" else "cuda"
        derived = settings.hf_home / "vgi-derived" / "ip-image-encoder-fp16"
        if (derived / "config.json").exists():
            enc = cls.from_pretrained(str(derived), dtype=_dtype(), device_map=target)
        else:
            stream = "cuda" if _device() == "cuda" else "cpu"
            enc = cls.from_pretrained(
                settings.ip_adapter_repo, subfolder=settings.ip_adapter_encoder, dtype=_dtype(), device_map=stream
            )
            try:
                derived.mkdir(parents=True, exist_ok=True)
                enc.save_pretrained(str(derived), safe_serialization=True)
            except Exception:
                pass  # the copy is an optimisation only
        return enc.to(target)

    @contextmanager
    def on_gpu(self, *modules):
        """In low-VRAM mode, move ``modules`` to the GPU for the block, then back."""
        mods = [m for m in modules if m is not None]
        if not settings.low_vram or _device() != "cuda" or not mods:
            yield
            return
        for m in mods:
            m.to("cuda")
        try:
            yield
        finally:
            for m in mods:
                m.to("cpu")
            torch.cuda.empty_cache()  # hand the memory back to other GPU apps

    def get_adapter_pipe(self, loaded: LoadedImage):
        """SDXL T2I-Adapter pipeline built from the loaded modules (no second UNet)."""
        if loaded.adapter_pipe is not None:
            return loaded.adapter_pipe
        with self._lock:
            if loaded.adapter_pipe is None:
                from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter

                adapter = T2IAdapter.from_pretrained(
                    settings.t2i_adapter, torch_dtype=_dtype(), variant=settings.t2i_adapter_variant or None
                ).to(_device())
                components = {
                    k: v
                    for k, v in loaded.pipe.components.items()
                    if k in ("vae", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "unet",
                             "scheduler", "feature_extractor", "image_encoder")
                }
                loaded.adapter_pipe = StableDiffusionXLAdapterPipeline(**components, adapter=adapter)
        return loaded.adapter_pipe

    def _load_image(self, model_id: str) -> LoadedImage:
        from diffusers import AutoPipelineForText2Image

        device = _device()
        dtype = _dtype()

        # fp16 variants keep the SDXL load under the host's RAM; loading SDXL's
        # fp32 files crashes natively on Windows. With no variant configured,
        # try fp16 first and fall back for models without one (e.g. PixArt).
        variants = [settings.image_variant] if settings.image_variant else ["fp16", None]
        pipe = None
        streamed = False
        for i, variant in enumerate(variants):
            # AutoPipeline picks SDXL vs SD1/2 etc. based on the model.
            kwargs = {"torch_dtype": dtype, "use_safetensors": True}
            if variant:
                kwargs["variant"] = variant
            try:
                pipe, streamed = self._from_pretrained(AutoPipelineForText2Image, model_id, kwargs, device)
                break
            except Exception:
                if i == len(variants) - 1:
                    raise

        kind = "sdxl" if getattr(pipe, "text_encoder_2", None) is not None else "sd"
        if kind == "sdxl" and settings.sdxl_vae.lower() != "none":
            pipe = self._swap_vae(pipe, device, dtype)
        if kind == "sdxl" and settings.low_vram and device == "cuda":
            for name in ("text_encoder", "text_encoder_2"):
                getattr(pipe, name).to("cpu")
            self._flush()

        # Memory saver that matters on 12 GB. (No attention slicing: PyTorch
        # SDPA is already memory-efficient, slicing only costs speed, and the
        # IP-Adapter loader has to remove it again, changing seeded output.)
        try:
            pipe.enable_vae_tiling()
        except Exception:
            pass

        if settings.image_cpu_offload and device == "cuda":
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe = pipe.to(device)
        elif not streamed:
            pipe = pipe.to(device)

        return LoadedImage(model_id=model_id, pipe=pipe, kind=kind)

    @staticmethod
    def _swap_vae(pipe, device: str, dtype):
        """Replace SDXL's VAE with the fp16-safe one. The stock VAE overflows in
        fp16, so diffusers upcasts it to fp32 for every decode, which roughly
        doubles decode VRAM (a full 1024^2 decode peaked at 11.7 GB of 12)."""
        from diffusers import AutoencoderKL

        kwargs = {"torch_dtype": dtype, "use_safetensors": True}
        if device == "cuda" and not settings.image_cpu_offload:
            kwargs["device_map"] = "cuda"
        try:
            vae = AutoencoderKL.from_pretrained(settings.sdxl_vae, **kwargs)
        except Exception:
            return pipe  # keep the stock VAE if the download/load fails
        old = pipe.vae
        pipe.register_modules(vae=vae.to(device))
        del old
        gc.collect()
        return pipe

    @staticmethod
    def _from_pretrained(cls, model_id: str, kwargs: dict, device: str):
        # Stream weights straight to VRAM on Windows. Materializing SDXL in CPU
        # RAM first can exhaust the allocator or crash torch_cpu.dll.
        if device == "cuda" and not settings.image_cpu_offload:
            try:
                return cls.from_pretrained(model_id, **kwargs, device_map="cuda"), True
            except Exception:
                pass
        return cls.from_pretrained(model_id, **kwargs), False

    def _load_audio(self, model_id: str) -> LoadedAudio:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        import torch

        from .sound.engines import is_ace_model, is_sfx_model

        device = _device()
        dtype = _dtype()
        if is_sfx_model(model_id):
            from diffusers import StableAudioPipeline

            kwargs = {"torch_dtype": dtype}
            pipe, streamed = self._from_pretrained(StableAudioPipeline, model_id, kwargs, device)
            if not streamed:
                pipe = pipe.to(device)
            return LoadedAudio(model_id=model_id, model=pipe, processor=None, kind="sfx")
        if is_ace_model(model_id):
            from diffusers import AceStepPipeline

            # Stream weights to VRAM first: materializing them in CPU RAM crashed torch_cpu.dll on Windows.
            pipe, streamed = self._from_pretrained(
                AceStepPipeline, model_id, {"torch_dtype": torch.bfloat16 if device == "cuda" else dtype}, device
            )
            pipe.vae.use_tiling = True  # decode long pieces in chunks; a full 4 min decode does not fit 12 GB
            if device == "cuda" and settings.low_vram:
                pipe.enable_model_cpu_offload()  # the XL DiT does not fit next to a game on 12 GB
            elif not streamed:
                pipe = pipe.to(device)
            return LoadedAudio(model_id=model_id, model=pipe, processor=None, kind="ace")
        processor = AutoProcessor.from_pretrained(model_id)
        model = MusicgenForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
        return LoadedAudio(model_id=model_id, model=model, processor=processor)


manager = ModelManager()
