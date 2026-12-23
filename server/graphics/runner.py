"""One generation path for every image endpoint (plain, portrait, texture).

Centralised because a loaded IP-Adapter changes what the UNet requires on
every call, and tiling must be switched on and off around exactly one call.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Optional, Union

from PIL import Image

from . import prompts, style
from .tiling import circular_padding, vae_tiling_off

CLIP_LIMIT = 77


class RunnerError(ValueError):
    """Request is valid JSON but cannot run on this model (maps to 422)."""


@dataclass
class Reference:
    image: Image.Image
    sha256: str
    weight: float = 1.0


@dataclass
class Spec:
    prompt: str
    negative: Optional[str]
    width: int
    height: int
    steps: int
    guidance: float
    seeds: list[int]
    references: list[Reference] = field(default_factory=list)
    style_scale: float = 0.6
    style_mode: str = "style"
    structure: Optional[Image.Image] = None
    structure_strength: float = 0.5
    tileable: Union[bool, str] = False  # True, "x" (left/right only) or False


@dataclass
class Output:
    images: list[Image.Image]
    prompt_tokens: Optional[int]
    prompt_chunks: int
    warnings: list[str]
    used_ip_adapter: bool
    used_t2i_adapter: bool


def run(manager, loaded, spec: Spec, device: str) -> Output:
    import torch

    pipe = loaded.pipe
    sdxl = loaded.kind == "sdxl"
    wants = [n for n, on in (("style", spec.references), ("structure", spec.structure is not None),
                             ("tileable", spec.tileable)) if on]
    if wants and not sdxl:
        raise RunnerError(f"{', '.join(wants)} need an SDXL model; {loaded.model_id} is not one")

    warnings: list[str] = []
    extra: dict = {}
    call = pipe

    if spec.structure is not None:
        call = manager.get_adapter_pipe(loaded)
        mode = "L" if call.adapter.config.in_channels == 1 else "RGB"
        extra["image"] = spec.structure.convert(mode).resize((spec.width, spec.height), Image.Resampling.NEAREST)
        extra["adapter_conditioning_scale"] = spec.structure_strength

    def image_encoder_on_gpu():
        return manager.on_gpu(pipe.image_encoder)

    if spec.references:
        manager.ensure_ip_adapter(loaded)
        embeds = [style.embed(pipe, r.sha256, r.image, device, image_encoder_on_gpu) for r in spec.references]
        extra["ip_adapter_image_embeds"] = [style.combine(embeds, [r.weight for r in spec.references])]
        style.set_scale(pipe, spec.style_scale, spec.style_mode)
    elif loaded.ip_adapter:
        extra["ip_adapter_image_embeds"] = [style.neutral(pipe, device, image_encoder_on_gpu)]
        style.set_scale(pipe, 0.0, "full")

    tokens, chunks = None, 1
    if sdxl:
        with manager.on_gpu(pipe.text_encoder, pipe.text_encoder_2):
            enc = prompts.encode_sdxl(pipe, spec.prompt, spec.negative, device)
        text = enc.kwargs
        tokens, chunks = enc.prompt_tokens, enc.chunks
        warnings += enc.warnings
    else:
        text = {"prompt": spec.prompt, "negative_prompt": spec.negative}
        tok = getattr(pipe, "tokenizer", None)
        limit = getattr(tok, "model_max_length", CLIP_LIMIT) if tok is not None else None
        if tok is not None and limit and limit < 10000:
            tokens = prompts.count_tokens(tok, spec.prompt)
            if tokens > limit - 2:
                warnings.append(f"prompt has {tokens} tokens; this model reads only the first {limit - 2}")

    images = []
    for seed in spec.seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        with ExitStack() as stack:
            if spec.tileable:
                stack.enter_context(circular_padding(pipe.unet, pipe.vae, getattr(call, "adapter", None),
                                                     wrap=spec.tileable))
                stack.enter_context(vae_tiling_off(pipe.vae))
            out = call(
                **text,
                width=spec.width,
                height=spec.height,
                num_inference_steps=spec.steps,
                guidance_scale=spec.guidance,
                generator=generator,
                **extra,
            )
        images.append(out.images[0])

    if getattr(manager, "low_vram", False) and device == "cuda":
        torch.cuda.empty_cache()  # give cached VRAM back to other GPU apps between requests

    return Output(
        images=images,
        prompt_tokens=tokens,
        prompt_chunks=chunks,
        warnings=warnings,
        used_ip_adapter=bool(spec.references),
        used_t2i_adapter=spec.structure is not None,
    )
