from __future__ import annotations

import base64
import io
import secrets
import threading
import time
from functools import wraps
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .graphics.schemas import (
    PORTRAIT_NEGATIVE,
    TEXTURE_NEGATIVE,
    GraphicsResponse,
    PaletteExtractRequest,
    PaletteExtractResponse,
    PortraitRequest,
    PostprocessRequest,
    TextureRequest,
    Variant,
)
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
    warnings: list[str] = Field(default_factory=list)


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
        "graphics": {
            "endpoints": ["/v1/portraits/generate", "/v1/textures/generate", "/v1/images/postprocess",
                          "/v1/palettes/extract"],
            "sdxl_vae": settings.sdxl_vae,
            "ip_adapter": f"{settings.ip_adapter_repo}/{settings.ip_adapter_subfolder}/{settings.ip_adapter_weight}",
            "t2i_adapter": settings.t2i_adapter,
            "structure_templates": ["bricks", "flagstones", "planks"],
            "reference_licenses": ["cc0", "public-domain", "own", "cc-by"],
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

    from .graphics import runner

    seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1)
    started = time.time()
    try:
        loaded = manager.get_image(req.model)
        out = runner.run(
            manager,
            loaded,
            runner.Spec(
                prompt=prompt,
                negative=req.negative_prompt,
                width=req.width,
                height=req.height,
                steps=req.steps,
                guidance=req.guidance_scale,
                seeds=[seed],
            ),
            manager.status()["device"],
        )
        image = out.images[0]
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
        warnings=out.warnings,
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
    from .graphics import postprocess, recipe, retro

    started = time.time()
    img, raw = _decode_image(req.image_base64)
    try:
        prepared = postprocess.prepare(img, req.post, req.tileable, req.crop)
        palette = postprocess.resolve_palette(req.post, [prepared])
        result = postprocess.finish(prepared, req.post, palette, req.tileable)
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
        recipe.scrub(req.model_dump(exclude={"return_base64"})),
        {"image_sha256": recipe.sha256(raw), "image_size": list(img.size),
         "palette": retro.to_hex(palette) if palette is not None else None},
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
                pixels_cleaned=result.cleaned,
            )
        ],
        recipe=rec,
        seconds=round(time.time() - started, 3),
        palette=retro.to_hex(palette) if palette is not None else None,
    )


# CPU only, like postprocess.
@app.post("/v1/palettes/extract", response_model=PaletteExtractResponse)
def extract_palette(req: PaletteExtractRequest):
    """Build an N-colour palette (AGA: up to 256 from 24 bits) from approved art.
    Locked colours (e.g. a game's master palette) are kept; the rest are added
    where the art needs them. Deterministic for the same inputs."""
    from PIL import Image

    from .graphics import postprocess, recipe, retro
    from .graphics.schemas import PostOptions

    try:
        locked = postprocess.load_palette(PostOptions(palette=req.palette, palette_gpl=req.palette_gpl))
    except postprocess.PostprocessError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if locked is not None and len(locked) > req.colors:
        raise HTTPException(status_code=422, detail=f"colors={req.colors} is fewer than the {len(locked)} locked colours")

    pixels, hashes = [], []
    for encoded in req.images_base64:
        img, raw = _decode_image(encoded)
        hashes.append(recipe.sha256(raw))
        img = img.convert("RGBA")
        img.thumbnail((req.working_size, req.working_size), Image.Resampling.BOX)
        a = np.asarray(img)
        pixels.append(a[..., :3][a[..., 3] > 0])
    try:
        colours = retro.extract(pixels, req.colors, locked, req.channel_bits)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PaletteExtractResponse(
        ok=True,
        colors=retro.to_hex(colours),
        gpl=retro.to_gpl(colours, req.name),
        locked=0 if locked is None else len(locked),
        images_sha256=hashes,
    )


def _references(req) -> tuple[list, list[dict], list[str]]:
    """Decode style references -> (runner refs, recipe records, attributions)."""
    from .graphics import recipe, runner

    if req.style is None:
        return [], [], []
    refs, records, attributions = [], [], []
    for i, r in enumerate(req.style.references):
        img, raw = _decode_image(r.image_base64)
        sha = recipe.sha256(raw)
        refs.append(runner.Reference(image=img, sha256=sha, weight=r.weight))
        records.append({
            "sha256": sha, "license": r.license, "source_url": r.source_url,
            "author": r.author, "title": r.title, "weight": r.weight, "size": list(img.size),
        })
        if r.license == "cc-by":
            attributions.append(f'"{r.title or "Untitled"}" by {r.author}, {r.source_url}, licensed CC BY')
    return refs, records, attributions


def _structure(req) -> tuple[Optional[object], Optional[dict]]:
    from .graphics import recipe, templates

    s = getattr(req, "structure", None)
    if s is None or not s.active:
        return None, None
    if s.template_base64:
        img, raw = _decode_image(s.template_base64)
        return img, {"template_sha256": recipe.sha256(raw)}
    img = templates.render(
        s.template, req.width, req.height, rows=s.rows, cols=s.cols, jitter=s.jitter, seed=s.template_seed
    )
    return img, {"template": s.template}


def _generate_graphics(req, endpoint: str, kind: str, default_negative: str, tileable: bool, crop: str):
    from .graphics import postprocess, recipe, retro, runner
    from .graphics.tiling import seam_preview

    started = time.time()
    # Validate the post block before spending GPU time on it.
    try:
        postprocess.load_palette(req.post)
        postprocess.check_size(req.post, (req.width, req.height), tileable, crop)
    except postprocess.PostprocessError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    refs, ref_records, attributions = _references(req)
    structure_img, structure_record = _structure(req)
    base_seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1 - req.count)
    seeds = [base_seed + i for i in range(req.count)]
    negative = default_negative if req.negative_prompt is None else req.negative_prompt

    try:
        loaded = manager.get_image(req.model)
        out = runner.run(
            manager,
            loaded,
            runner.Spec(
                prompt=req.prompt.strip(),
                negative=negative,
                width=req.width,
                height=req.height,
                steps=req.steps,
                guidance=req.guidance_scale,
                seeds=seeds,
                references=refs,
                style_scale=req.style.scale if req.style else 0.0,
                style_mode=req.style.mode if req.style else "style",
                structure=structure_img,
                structure_strength=req.structure.strength if structure_img is not None else 0.0,
                tileable=tileable,
            ),
            manager.status()["device"],
        )
    except runner.RunnerError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{kind} generation failed: {e}") from e

    out_dir = settings.output_dir / f"{kind}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, kind)
    if not req.name and (out_dir / f"{stem}-0.png").exists():
        stem = f"{stem}-{secrets.token_hex(2)}"

    try:
        prepared = [postprocess.prepare(m, req.post, tileable, crop) for m in out.images]
        palette = postprocess.resolve_palette(req.post, prepared)
        results = [postprocess.finish(p, req.post, palette, tileable) for p in prepared]
    except postprocess.PostprocessError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    variants = []
    for i, (seed, master, result) in enumerate(zip(seeds, out.images, results)):
        path = out_dir / f"{stem}-{i}.png"
        master_path = out_dir / f"{stem}-{i}.master.png"
        master.save(master_path)
        result.image.save(path)
        variants.append(Variant(
            seed=seed,
            path=str(path),
            master_path=str(master_path),
            image_base64=_png_b64(result.image) if req.return_base64 else None,
            master_base64=_png_b64(master) if req.return_base64 and req.return_master else None,
            seam_preview_base64=(
                _png_b64(seam_preview(result.image))
                if getattr(req, "seam_preview", False) and req.return_base64 else None
            ),
            width=result.image.width,
            height=result.image.height,
            colors_used=result.colors_used,
            pixels_cleaned=result.cleaned,
        ))

    models_used = {"base": loaded.model_id}
    if out.used_ip_adapter:
        models_used["ip_adapter"] = f"{settings.ip_adapter_repo}/{settings.ip_adapter_subfolder}/{settings.ip_adapter_weight}"
    if out.used_t2i_adapter:
        models_used["t2i_adapter"] = settings.t2i_adapter
    rec = recipe.build(
        endpoint,
        recipe.scrub(req.model_dump(exclude={"return_base64", "return_master"})),
        {
            "seeds": seeds,
            "negative_prompt_used": negative,
            "models": models_used,
            "references": ref_records,
            "structure": structure_record,
            "prompt_tokens": out.prompt_tokens,
            "prompt_chunks": out.prompt_chunks,
            "palette": retro.to_hex(palette) if palette is not None else None,
        },
    )
    recipe.write(out_dir / f"{stem}.recipe.json", rec)

    return GraphicsResponse(
        ok=True,
        variants=variants,
        recipe=rec,
        seconds=round(time.time() - started, 2),
        warnings=out.warnings,
        attributions=attributions,
        palette=retro.to_hex(palette) if palette is not None else None,
    )


@app.post("/v1/portraits/generate", response_model=GraphicsResponse)
@serialized
def generate_portrait(req: PortraitRequest):
    return _generate_graphics(req, "/v1/portraits/generate", "portrait", PORTRAIT_NEGATIVE, False, req.crop)


@app.post("/v1/textures/generate", response_model=GraphicsResponse)
@serialized
def generate_texture(req: TextureRequest):
    return _generate_graphics(req, "/v1/textures/generate", "texture", TEXTURE_NEGATIVE, req.tileable, "none")


@app.post("/v1/admin/unload")
def unload(which: str = "all"):
    if which in ("all", "image"):
        manager.unload_image()
    if which in ("all", "audio"):
        manager.unload_audio()
    return {"ok": True, **manager.status()}
