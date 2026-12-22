from __future__ import annotations

import base64
import io
import secrets
import threading
import time
from functools import wraps
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .graphics.schemas import GraphicsResponse, PostprocessRequest, Variant
from .models import manager

app = FastAPI(
    title="Visual GPU Inference",
    version="0.1.0",
    description="Local GPU inference API for image and audio generation (Arborea companion).",
)

# Only one generation can safely run at a time: switching models unloads the
# other pipeline, so concurrent image/audio requests can crash native torch.
_generation_lock = threading.Lock()


def serialized(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _generation_lock:
            return fn(*args, **kwargs)

    return wrapper


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="What to generate.")
    negative_prompt: Optional[str] = Field(
        default="blurry, lowres, bad anatomy, deformed, watermark, text, logo, signature, extra limbs",
        description="What to avoid.",
    )
    width: int = Field(default=768, ge=256, le=1536)
    height: int = Field(default=1024, ge=256, le=1536)
    steps: int = Field(default=30, ge=1, le=80)
    guidance_scale: float = Field(default=7.5, ge=0.0, le=20.0)
    seed: Optional[int] = Field(default=None, description="Random seed; omit for random.")
    model: Optional[str] = Field(default=None, description="HF model id override.")
    name: Optional[str] = Field(default=None, description="Output file stem (no extension).")
    return_base64: bool = Field(default=False, description="Include base64 PNG in response.")


class ImageResponse(BaseModel):
    ok: bool
    path: str
    model: str
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    seconds: float
    image_base64: Optional[str] = None


class AudioRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="What to generate (music/sfx/ambience).")
    duration: float = Field(default=8.0, gt=0.5, le=30.0, description="Seconds of audio (approx).")
    model: Optional[str] = Field(default=None, description="HF model id override.")
    name: Optional[str] = Field(default=None, description="Output file stem (no extension).")
    seed: Optional[int] = Field(default=None, description="Random seed; omit for random.")
    return_base64: bool = Field(default=False, description="Include base64 WAV in response.")


class AudioResponse(BaseModel):
    ok: bool
    path: str
    model: str
    duration: float
    sample_rate: int
    seed: int
    seconds: float
    audio_base64: Optional[str] = None


@app.get("/health")
def health():
    return {"ok": True, **manager.status()}


@app.get("/v1/models")
def models():
    return {
        "image": {
            "default": settings.image_model,
            "loaded": manager.status()["image_model_loaded"],
            "suggested": [
                "stabilityai/stable-diffusion-xl-base-1.0",
                "Lykon/dreamshaper-xl-1-0",
            ],
        },
        "audio": {
            "default": settings.audio_model,
            "loaded": manager.status()["audio_model_loaded"],
            "suggested": [
                "facebook/musicgen-small",
                "facebook/musicgen-medium",
            ],
        },
    }


def _safe_stem(name: Optional[str], prefix: str) -> str:
    if not name:
        return f"{prefix}-{int(time.time())}-{secrets.token_hex(3)}"
    # keep it filename-safe
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "-" for ch in name).strip("-._")
    return cleaned[:80] or f"{prefix}-{secrets.token_hex(3)}"


@app.post("/v1/images/generate", response_model=ImageResponse)
@serialized
def generate_image(req: ImageRequest):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1)
    started = time.time()
    try:
        import torch

        loaded = manager.get_image(req.model)
        generator = torch.Generator(device=manager.status()["device"]).manual_seed(seed)
        result = loaded.pipe(
            prompt=prompt,
            negative_prompt=req.negative_prompt,
            width=req.width,
            height=req.height,
            num_inference_steps=req.steps,
            guidance_scale=req.guidance_scale,
            generator=generator,
        )
        image = result.images[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"image generation failed: {e}") from e

    out_dir = settings.output_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, "image")
    path = out_dir / f"{stem}.png"
    # avoid overwrite by suffixing if exists
    if path.exists() and not req.name:
        path = out_dir / f"{stem}-{secrets.token_hex(2)}.png"
    image.save(path)

    b64 = None
    if req.return_base64:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return ImageResponse(
        ok=True,
        path=str(path),
        model=loaded.model_id,
        seed=seed,
        width=req.width,
        height=req.height,
        steps=req.steps,
        guidance_scale=req.guidance_scale,
        seconds=round(time.time() - started, 2),
        image_base64=b64,
    )


@app.post("/v1/audio/generate", response_model=AudioResponse)
@serialized
def generate_audio(req: AudioRequest):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1)
    started = time.time()
    try:
        import numpy as np
        import scipy.io.wavfile
        import torch

        loaded = manager.get_audio(req.model)
        device = manager.status()["device"]
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)

        inputs = loaded.processor(text=[prompt], padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # MusicGen uses tokens ~ 50 per second of audio (model-dependent).
        max_new_tokens = max(16, min(int(req.duration * 50), 1500))
        with torch.inference_mode():
            audio_values = loaded.model.generate(**inputs, max_new_tokens=max_new_tokens)

        # audio_values: (batch, channels, samples) or (batch, samples)
        audio = audio_values[0].detach().cpu()
        if audio.dim() > 1:
            audio = audio[0]
        audio = audio.numpy().astype(np.float32)
        # normalize to int16 wav
        peak = float(np.max(np.abs(audio))) or 1.0
        audio_i16 = (audio / peak * 32767).astype(np.int16)

        sample_rate = getattr(loaded.model.config, "audio_encoder", None)
        # MusicGenConfig stores sampling rate at model.config.audio_encoder.sampling_rate
        sr = 32000
        enc = getattr(loaded.model.config, "audio_encoder", None)
        if enc is not None and getattr(enc, "sampling_rate", None):
            sr = int(enc.sampling_rate)
        elif getattr(loaded.model.config, "sampling_rate", None):
            sr = int(loaded.model.config.sampling_rate)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"audio generation failed: {e}") from e

    out_dir = settings.output_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, "audio")
    path = out_dir / f"{stem}.wav"
    if path.exists() and not req.name:
        path = out_dir / f"{stem}-{secrets.token_hex(2)}.wav"

    scipy.io.wavfile.write(str(path), rate=sr, data=audio_i16)

    actual_duration = round(len(audio_i16) / sr, 3)
    audio_b64 = None
    if req.return_base64:
        audio_b64 = base64.b64encode(path.read_bytes()).decode("ascii")

    return AudioResponse(
        ok=True,
        path=str(path),
        model=loaded.model_id,
        duration=actual_duration,
        sample_rate=sr,
        seed=seed,
        seconds=round(time.time() - started, 2),
        audio_base64=audio_b64,
    )


def _decode_image(encoded: str):
    import binascii

    from PIL import Image, UnidentifiedImageError

    from .graphics.schemas import MAX_SIDE

    if "," in encoded[:100] and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"image_base64 is not valid base64: {e}") from e
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(status_code=400, detail=f"image_base64 is not a readable image: {e}") from e
    if max(img.size) > MAX_SIDE:
        raise HTTPException(status_code=400, detail=f"image larger than {MAX_SIDE}px per side")
    return img, raw


def _png_b64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# CPU only: deliberately not @serialized, so it never waits on a GPU job.
@app.post("/v1/images/postprocess", response_model=GraphicsResponse)
def postprocess_image(req: PostprocessRequest):
    from .graphics import postprocess, recipe

    started = time.time()
    img, raw = _decode_image(req.image_base64)
    try:
        result = postprocess.run(img, req.post, tileable=req.tileable, crop=req.crop)
    except postprocess.PostprocessError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    out_dir = settings.output_dir / "postprocess"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, "post")
    path = out_dir / f"{stem}.png"
    if path.exists() and not req.name:
        path = out_dir / f"{stem}-{secrets.token_hex(2)}.png"
    result.image.save(path)

    rec = recipe.build(
        "/v1/images/postprocess",
        req.model_dump(exclude={"image_base64", "return_base64"}),
        {"image_sha256": recipe.sha256(raw), "image_size": list(img.size)},
    )
    recipe.write(path.with_suffix(".recipe.json"), rec)

    return GraphicsResponse(
        ok=True,
        variants=[
            Variant(
                path=str(path),
                image_base64=_png_b64(result.image) if req.return_base64 else None,
                width=result.image.width,
                height=result.image.height,
                colors_used=result.colors_used,
            )
        ],
        recipe=rec,
        seconds=round(time.time() - started, 3),
    )


@app.post("/v1/admin/unload")
def unload(which: str = "all"):
    if which in ("all", "image"):
        manager.unload_image()
    if which in ("all", "audio"):
        manager.unload_audio()
    return {"ok": True, **manager.status()}
