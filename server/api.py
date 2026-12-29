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
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .config import settings
from .graphics.schemas import (
    PORTRAIT_NEGATIVE,
    single_subject,
    sprite_prompt,
    item_prompt,
    FIGURE_LIFT,
    effect_prompt,
    ItemRequest,
    EffectRequest,
    TEXTURE_NEGATIVE,
    BAND_NEGATIVE,
    GraphicsResponse,
    PaletteExtractRequest,
    PaletteExtractResponse,
    PortraitRequest,
    PostprocessRequest,
    SpriteRequest,
    TextureRequest,
    Variant,
)
from .models import manager
from .sound.post import STANDARD_AUDIO_POST, AudioPost
from .sound.post import merge_standard as merge_audio_post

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
    steps: int = Field(default=45, ge=1, le=80)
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


def _standard_audio_post():
    return AudioPost(**STANDARD_AUDIO_POST)


class AudioRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="What to generate (music/sfx/ambience).")
    engine: Literal["music", "sfx"] = Field(
        default="music", description="music = MusicGen (VGI_AUDIO_MODEL); sfx = Stable Audio Open (VGI_SFX_MODEL)."
    )
    negative_prompt: Optional[str] = Field(default=None, description="sfx only; omit for the default.")
    lyrics: Optional[str] = Field(default=None, description="ACE-Step music only; omit for instrumental.")
    vocal_language: Optional[str] = Field(
        default=None, pattern=r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$",
        description='ACE-Step music only: language code of the lyrics, e.g. "en", "da", "de", "ja" (server default "en").')
    bpm: Optional[int] = Field(default=None, ge=30, le=300, description="ACE-Step music only: tempo hint.")
    keyscale: Optional[str] = Field(default=None, max_length=24, description='ACE-Step music only: key hint, e.g. "D minor".')
    timesignature: Optional[Literal["2", "3", "4", "6"]] = Field(default=None, description="ACE-Step music only: beats per bar.")
    reference_audio_base64: Optional[str] = Field(
        default=None,
        description="Cover mode (ACE-Step music only): base64 of a wav/ogg/flac, up to 240 s. ACE-Step re-renders it in the "
                    "prompt's style while following its melody and harmony, e.g. a plain synth render of a score. "
                    "When duration is omitted it matches the reference.",
    )
    cover_strength: float = Field(default=0.7, ge=0.0, le=1.0, description="Cover mode: 1 stays close to the reference.")
    duration: float = Field(default=8.0, gt=0.5, le=240.0, description="Seconds (MusicGen up to 30, sfx up to 47, ACE-Step up to 240).")
    steps: int = Field(default=100, ge=10, le=250, description="sfx only: diffusion steps.")
    model: Optional[str] = Field(default=None, description="HF model id override.")
    name: Optional[str] = Field(default=None, description="Output file stem (no extension).")
    seed: Optional[int] = Field(default=None, description="Random seed; omit for random.")
    post: Optional[AudioPost] = Field(
        default_factory=_standard_audio_post,
        description="Merged over STANDARD_AUDIO_POST (Amiga-era 8-bit, 22.05 kHz); null = raw master only.",
    )
    return_base64: bool = Field(default=False, description="Include the final file as base64.")
    return_master: bool = Field(default=False, description="Also include the raw master WAV as base64.")

    @model_validator(mode="before")
    @classmethod
    def _merge_post(cls, data):
        if isinstance(data, dict) and "post" in data:
            data = {**data, "post": merge_audio_post(data["post"])}
        return data


class AudioPostprocessRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1, description="WAV, FLAC or OGG.")
    post: AudioPost = Field(default_factory=_standard_audio_post, description="Merged over STANDARD_AUDIO_POST.")
    name: Optional[str] = None
    return_base64: bool = True

    @model_validator(mode="before")
    @classmethod
    def _merge_post(cls, data):
        if isinstance(data, dict) and data.get("post") is not None:
            data = {**data, "post": merge_audio_post(data["post"])}
        return data


class AudioResponse(BaseModel):
    ok: bool
    path: str
    model: str
    duration: float
    sample_rate: int
    seed: int
    seconds: float
    audio_base64: Optional[str] = None
    format: str = "wav"
    bits: int = 16
    master_path: Optional[str] = None
    master_base64: Optional[str] = None
    loop_seam: Optional[float] = Field(default=None, description="~1 = continuous loop point (loop only).")
    recipe: dict = Field(default_factory=dict)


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
            "endpoints": ["/v1/portraits/generate", "/v1/textures/generate", "/v1/sprites/generate", "/v1/items/generate", "/v1/effects/generate",
                          "/v1/images/postprocess",
                          "/v1/palettes/extract"],
            "sdxl_vae": settings.sdxl_vae,
            "ip_adapter": f"{settings.ip_adapter_repo}/{settings.ip_adapter_subfolder}/{settings.ip_adapter_weight}",
            "t2i_adapter": settings.t2i_adapter,
            "structure_templates": ["bricks", "flagstones", "planks"],
            "reference_licenses": ["cc0", "public-domain", "own", "cc-by"],
        },
        "audio": {
            "default": settings.audio_model,
            "sfx": settings.sfx_model,
            "endpoints": ["/v1/audio/generate", "/v1/audio/postprocess"],
            "standard_post": STANDARD_AUDIO_POST,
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
        warnings=out.warnings + _size_warnings(loaded, req.width, req.height),
    )


# SDXL was trained around 1024x1024 and breaks down well below that: tiny
# requests come back as repeated, oversaturated fragments instead of a subject.
SDXL_MIN_PIXELS = 640 * 640


def _save_frames(out_dir, stem: str, group, results, return_base64: bool) -> dict:
    """Write each frame as <stem>.<name>.png plus a side-by-side sheet."""
    from PIL import Image

    from .graphics.schemas import Frame

    out = []
    for (name, _), res in zip(group, results):
        path = out_dir / f"{stem}.{name}.png"
        res.image.save(path)
        out.append(Frame(name=name, path=str(path), image_base64=_png_b64(res.image) if return_base64 else None))
    w, h = results[0].image.size
    sheet = Image.new("RGBA", (w * len(results), h), (0, 0, 0, 0))
    for k, res in enumerate(results):
        sheet.paste(res.image, (k * w, 0))
    sheet_path = out_dir / f"{stem}.sheet.png"
    sheet.save(sheet_path)
    return {"frames": out, "sheet_path": str(sheet_path)}


def _size_warnings(loaded, width: int, height: int) -> list[str]:
    from .graphics import prompts

    if getattr(loaded, "pipe", None) is None or not prompts.is_sdxl(loaded.pipe):
        return []
    if width * height >= SDXL_MIN_PIXELS:
        return []
    return [
        f"{width}x{height} is far below SDXL's native ~1024x1024; expect broken, repeated images. "
        "Generate at an SDXL size and downscale: /v1/sprites/generate for figures, "
        "/v1/textures/generate for tiles, /v1/portraits/generate for faces."
    ]


def _write_audio_outputs(stem: str, master, master_sr: int, post: Optional[AudioPost], seed: int):
    """Save the 16-bit master and (if post) the processed file. Returns
    (path, master_path, final_bytes, master_bytes, final_audio, final_sr, fmt, bits)."""
    from .sound import post as audio_post

    out_dir = settings.output_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    master_bytes, _ = audio_post.encode(master, master_sr, "wav", 16)
    master_path = out_dir / f"{stem}.master.wav"
    master_path.write_bytes(master_bytes)
    if post is None:
        return master_path, master_path, master_bytes, master_bytes, master, master_sr, "wav", 16
    final, sr = audio_post.process(master, master_sr, post, seed)
    data, ext = audio_post.encode(final, sr, post.format, post.bits)
    path = out_dir / f"{stem}.{ext}"
    path.write_bytes(data)
    return path, master_path, data, master_bytes, final, sr, ext, post.bits


@app.post("/v1/audio/generate", response_model=AudioResponse)
@serialized
def generate_audio(req: AudioRequest):
    from .graphics import recipe
    from .sound import engines
    from .sound import post as audio_post

    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")
    model_id = req.model or (settings.sfx_model if req.engine == "sfx" else settings.audio_model)
    if engines.is_sfx_model(model_id) != (req.engine == "sfx"):
        raise HTTPException(status_code=422, detail=f"model {model_id} does not fit engine {req.engine!r}")
    limit = engines.SFX_MAX_S if req.engine == "sfx" else engines.music_limit(model_id)
    if req.duration > limit:
        raise HTTPException(status_code=422, detail=f"{req.engine} audio is limited to {limit:.0f} s")
    # A loop crossfade folds the tail into the head; generate that much extra.
    extra = req.post.loop_crossfade_s if req.post is not None and req.post.loop else 0.0
    reference = None
    ref_raw = None
    duration = req.duration
    if req.reference_audio_base64 is not None:
        import binascii

        import numpy as np

        if req.engine != "music" or not engines.is_ace_model(model_id):
            raise HTTPException(status_code=422, detail="reference_audio_base64 (cover mode) needs engine 'music' with an ACE-Step model")
        encoded = req.reference_audio_base64
        if encoded.startswith("data:") and "," in encoded[:100]:
            encoded = encoded.split(",", 1)[1]
        try:
            ref_raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"reference_audio_base64 is not valid base64: {e}") from e
        try:
            ref, ref_sr = audio_post.decode(ref_raw)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"reference_audio_base64 is not readable audio: {e}") from e
        if ref.shape[-1] / ref_sr > engines.ACE_MAX_S:
            raise HTTPException(status_code=400, detail=f"reference audio longer than {engines.ACE_MAX_S:.0f} s")
        ref = audio_post.resample(ref, ref_sr, engines.ACE_SR) if ref_sr != engines.ACE_SR else ref
        ref = ref.mean(axis=0, keepdims=True) if ref.shape[0] > 2 else ref
        reference = np.repeat(ref, 2, axis=0) if ref.shape[0] == 1 else ref
        if "duration" not in req.model_fields_set:
            duration = reference.shape[-1] / engines.ACE_SR
    gen_duration = min(limit, duration + extra)

    seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1)
    started = time.time()
    try:
        loaded = manager.get_audio(model_id)
        device = manager.status()["device"]
        if req.engine == "sfx":
            negative = engines.SFX_NEGATIVE if req.negative_prompt is None else req.negative_prompt
            master, sr = engines.generate_sfx(loaded, prompt, negative, gen_duration, req.steps, seed, device)
        elif loaded.kind == "ace":
            negative = None
            master, sr = engines.generate_ace(
                loaded, prompt, req.lyrics or "", gen_duration, seed, device, bpm=req.bpm, keyscale=req.keyscale,
                timesignature=req.timesignature, vocal_language=req.vocal_language, reference=reference, cover_strength=req.cover_strength,
            )
        else:
            negative = None
            master, sr = engines.generate_music(loaded, prompt, gen_duration, seed, device)
    except Exception as e:
        text = str(e)
        if "gated" in text.lower() or "401" in text or "403" in text:
            raise HTTPException(status_code=403, detail=(
                f"{model_id} is gated on Hugging Face: accept its licence on the model page and log in "
                f"with `hf auth login` (HF_HOME={settings.hf_home}). Original error: {text[:300]}"
            )) from e
        raise HTTPException(status_code=500, detail=f"audio generation failed: {e}") from e
    finally:
        if manager.low_vram and settings.device == "cuda":
            import torch

            torch.cuda.empty_cache()  # give cached VRAM back to other GPU apps between requests

    stem = _safe_stem(req.name, "audio")
    if not req.name and (settings.output_dir / "audio" / f"{stem}.master.wav").exists():
        stem = f"{stem}-{secrets.token_hex(2)}"
    path, master_path, data, master_bytes, final, final_sr, fmt, bits = _write_audio_outputs(
        stem, master, sr, req.post, seed
    )
    seam = audio_post.loop_seam(final, final_sr) if req.post is not None and req.post.loop else None
    rec = recipe.build(
        "/v1/audio/generate",
        recipe.scrub(req.model_dump(exclude={"return_base64", "return_master"})),
        {"model": loaded.model_id, "engine": req.engine, "seed": seed, "negative_prompt_used": negative,
         "generated_seconds": round(master.shape[-1] / sr, 3), "master_sample_rate": sr,
         **({"reference_audio_sha256": recipe.sha256(ref_raw)} if ref_raw is not None else {})},
    )
    recipe.write(path.with_name(f"{stem}.recipe.json"), rec)

    return AudioResponse(
        ok=True,
        path=str(path),
        model=loaded.model_id,
        duration=round(final.shape[-1] / final_sr, 3),
        sample_rate=final_sr,
        seed=seed,
        seconds=round(time.time() - started, 2),
        audio_base64=base64.b64encode(data).decode("ascii") if req.return_base64 else None,
        format=fmt,
        bits=bits,
        master_path=str(master_path),
        master_base64=base64.b64encode(master_bytes).decode("ascii") if req.return_master else None,
        loop_seam=None if seam is None else round(seam, 2),
        recipe=rec,
    )


# CPU only, like the image postprocess.
@app.post("/v1/audio/postprocess", response_model=AudioResponse)
def postprocess_audio(req: AudioPostprocessRequest):
    import binascii

    from .graphics import recipe
    from .sound import post as audio_post

    started = time.time()
    try:
        raw = base64.b64decode(req.audio_base64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"audio_base64 is not valid base64: {e}") from e
    try:
        audio, sr = audio_post.decode(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"audio_base64 is not readable audio: {e}") from e
    if audio.shape[-1] / sr > 120:
        raise HTTPException(status_code=400, detail="audio longer than 120 s")

    final, final_sr = audio_post.process(audio, sr, req.post)
    data, ext = audio_post.encode(final, final_sr, req.post.format, req.post.bits)
    out_dir = settings.output_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, "audio-post")
    if not req.name and (out_dir / f"{stem}.{ext}").exists():
        stem = f"{stem}-{secrets.token_hex(2)}"
    path = out_dir / f"{stem}.{ext}"
    path.write_bytes(data)
    rec = recipe.build("/v1/audio/postprocess", recipe.scrub(req.model_dump(exclude={"return_base64"})),
                       {"audio_sha256": recipe.sha256(raw), "source_sample_rate": sr})
    recipe.write(out_dir / f"{stem}.recipe.json", rec)
    return AudioResponse(
        ok=True, path=str(path), model="postprocess", duration=round(final.shape[-1] / final_sr, 3),
        sample_rate=final_sr, seed=0, seconds=round(time.time() - started, 3),
        audio_base64=base64.b64encode(data).decode("ascii") if req.return_base64 else None,
        format=ext, bits=req.post.bits,
        loop_seam=round(audio_post.loop_seam(final, final_sr), 2) if req.post.loop else None,
        recipe=rec,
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


def _roll_variants(images, seeds, rolls):
    """Each master followed by copies rolled by half its size (same material, still seamless)."""
    from PIL import ImageChops

    out_images, out_seeds = [], []
    for img, seed in zip(images, seeds):
        out_images.append(img)
        out_seeds.append(seed)
        for r in rolls:
            dx = img.width // 2 if "x" in r else 0
            dy = img.height // 2 if "y" in r else 0
            out_images.append(ImageChops.offset(img, dx, dy))
            out_seeds.append(seed)
    return out_images, out_seeds


def _generate_graphics(req, endpoint: str, kind: str, default_negative: str, tileable: bool, crop: str,
                       guard=None, cut=None, frames=None, rolls=None):
    from .graphics import postprocess, recipe, retro, runner
    from .graphics.tiling import seam_preview

    started = time.time()
    # Validate the post block before spending GPU time on it.
    try:
        postprocess.load_palette(req.post)
        if cut is None:  # a cut-out's size is only known after generation
            postprocess.check_size(req.post, (req.width, req.height), tileable, crop)
    except postprocess.PostprocessError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    refs, ref_records, attributions = _references(req)
    structure_img, structure_record = _structure(req)
    base_seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1 - req.count)
    seeds = [base_seed + i for i in range(req.count)]
    negative = default_negative if req.negative_prompt is None else req.negative_prompt
    prompt = req.prompt.strip()
    if guard is not None:
        prompt, negative = guard(prompt, negative)

    try:
        loaded = manager.get_image(req.model)
        out = runner.run(
            manager,
            loaded,
            runner.Spec(
                prompt=prompt,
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

    if rolls:
        out.images, seeds = _roll_variants(out.images, seeds, rolls)

    out_dir = settings.output_dir / f"{kind}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(req.name, kind)
    if not req.name and (out_dir / f"{stem}-0.png").exists():
        stem = f"{stem}-{secrets.token_hex(2)}"

    try:
        # ``frames`` turns one cut-out into named frames (sprite animation);
        # every frame of every variant shares the one palette.
        sources = [cut(m) for m in out.images] if cut is not None else list(out.images)
        groups = [frames(s) if frames is not None else [("", s)] for s in sources]
        prepared = [[postprocess.prepare(img, req.post, tileable, crop) for _, img in g] for g in groups]
        palette = postprocess.resolve_palette(req.post, [p for g in prepared for p in g])
        finished = [[postprocess.finish(p, req.post, palette, tileable) for p in g] for g in prepared]
        results = [g[0] for g in finished]
    except (postprocess.PostprocessError, ValueError) as e:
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
                _png_b64(seam_preview(result.image, tileable))
                if getattr(req, "seam_preview", False) and req.return_base64 else None
            ),
            width=result.image.width,
            height=result.image.height,
            colors_used=result.colors_used,
            pixels_cleaned=result.cleaned,
            **(_save_frames(out_dir, f"{stem}-{i}", groups[i], finished[i], req.return_base64)
               if frames is not None else {}),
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
            "prompt_used": prompt,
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
    return _generate_graphics(req, "/v1/portraits/generate", "portrait", PORTRAIT_NEGATIVE, False, req.crop,
                              guard=single_subject if req.single_subject else None)


@app.post("/v1/textures/generate", response_model=GraphicsResponse)
@serialized
def generate_texture(req: TextureRequest):
    wrap = req.wrap
    default_negative = TEXTURE_NEGATIVE if wrap is True else BAND_NEGATIVE
    return _generate_graphics(req, "/v1/textures/generate", "texture", default_negative, wrap, "none",
                              rolls=req.roll or None)


@app.post("/v1/sprites/generate", response_model=GraphicsResponse)
@serialized
def generate_sprite(req: SpriteRequest):
    from .graphics import sprite

    from .graphics import animate
    from .graphics.palette import parse_colour

    size = (int(req.post.size[0]), int(req.post.size[1]))
    edge_hits = []
    plan = [(name, p) for name, n in (req.animation or {}).items()
            for p in animate.poses(name, n)] if req.animation else []

    def cut(img):
        keyed = sprite.cutout(img, white=req.kind == "object")
        edge_hits.append(sprite.touches_edge(keyed, ignore_bottom=req.framing == "upper"))
        gamma = req.lift if req.lift is not None else FIGURE_LIFT.get(req.kind)
        if gamma:
            keyed = sprite.lift(keyed, gamma)
        return keyed if plan else sprite.fit(keyed, size, req.margin, req.anchor)

    def frames(keyed):
        # Source pixels per final pixel, from the figure's fit at rest.
        box = keyed.getbbox()
        inner = (max(size[0] - 2 * req.margin, 1), max(size[1] - 2 * req.margin, 1))
        px = max((box[2] - box[0]) / inner[0], (box[3] - box[1]) / inner[1], 1.0)
        poses = [p for _, p in plan]
        base = animate.pad_for(keyed, poses, px)
        warped = animate.union_crop([animate.warp(base, p, px, parse_colour(req.flash)) for p in poses])
        counters: dict[str, int] = {}
        named = []
        for (name, _), img in zip(plan, warped):
            k = counters.get(name, 0)
            counters[name] = k + 1
            named.append((f"{name}{k}", sprite.fit(img, size, req.margin, req.anchor, trim=False)))
        return named

    res = _generate_graphics(
        req, "/v1/sprites/generate", "sprite", None, False, "none",
        guard=lambda p, n: sprite_prompt(p, n, req.single_subject, req.kind, req.framing), cut=cut,
        frames=frames if plan else None,
    )
    for i, hit in enumerate(edge_hits):
        if hit:
            res.warnings.append(
                f"variant {i} (seed {res.variants[i].seed}): the cut-out reaches the image edge, so it likely "
                "kept a painted backdrop or the figure is cut off; prefer another variant"
            )
    return res


@app.post("/v1/items/generate", response_model=GraphicsResponse)
@serialized
def generate_item(req: ItemRequest):
    from .graphics import sprite

    size = (int(req.post.size[0]), int(req.post.size[1]))
    edge_hits = []

    def cut(img):
        keyed = sprite.cutout(img, white=True)
        edge_hits.append(sprite.touches_edge(keyed))
        return sprite.fit(keyed, size, req.margin, "center")

    res = _generate_graphics(
        req, "/v1/items/generate", "item", None, False, "none",
        guard=lambda p, n: item_prompt(p, n, req.single_subject, req.slot), cut=cut,
    )
    for i, hit in enumerate(edge_hits):
        if hit:
            res.warnings.append(
                f"variant {i} (seed {res.variants[i].seed}): the cut-out reaches the image edge, so it likely "
                "kept a painted backdrop or the item is cut off; prefer another variant"
            )
    return res


@app.post("/v1/effects/generate", response_model=GraphicsResponse)
@serialized
def generate_effect(req: EffectRequest):
    from .graphics import effect, sprite

    size = (int(req.post.size[0]), int(req.post.size[1]))
    edge_hits = []

    def cut(img):
        keyed = effect.luma_key(img)
        edge_hits.append(effect.touches_edge(keyed))
        return keyed

    def frames(keyed):
        return [(name, sprite.fit(img, size, req.margin, "center", trim=False))
                for name, img in effect.frames(keyed, req.frames, req.motion)]

    res = _generate_graphics(
        req, "/v1/effects/generate", "effect", None, False, "none",
        guard=effect_prompt, cut=cut, frames=frames,
    )
    for i, hit in enumerate(edge_hits):
        if hit:
            res.warnings.append(
                f"variant {i} (seed {res.variants[i].seed}): the effect reaches the image edge, so the background "
                "is probably not black or the effect is cut off; prefer another variant"
            )
    return res


@app.post("/v1/admin/unload")
def unload(which: str = "all"):
    if which in ("all", "image"):
        manager.unload_image()
    if which in ("all", "audio"):
        manager.unload_audio()
    return {"ok": True, **manager.status()}
