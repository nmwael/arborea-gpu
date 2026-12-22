"""IP-Adapter style references: preparation, embedding cache, scale modes."""
from __future__ import annotations

from collections import OrderedDict

from PIL import Image

ENCODER_SIZE = 224
_CACHE_MAX = 32
_cache: "OrderedDict[str, object]" = OrderedDict()


def prepare(img: Image.Image) -> Image.Image:
    """Centre square crop; small pixel art is enlarged with nearest-neighbour
    so the encoder sees crisp texels instead of a bicubic blur."""
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    if side < ENCODER_SIZE:
        img = img.resize((ENCODER_SIZE, ENCODER_SIZE), Image.Resampling.NEAREST)
    return img


def embed(pipe, key: str, img: Image.Image, device, on_miss=None):
    """IP-Adapter embeds for one image, (2, 1, tokens, dim) with the CFG
    negative half first. Cached by ``key`` (sha256 of the source bytes).
    ``on_miss`` is a context manager factory run around encoding (low-VRAM
    mode uses it to bring the image encoder onto the GPU only when needed)."""
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    from contextlib import nullcontext

    import torch

    with (on_miss() if on_miss else nullcontext()), torch.inference_mode():
        out = pipe.prepare_ip_adapter_image_embeds(
            ip_adapter_image=[prepare(img)],
            ip_adapter_image_embeds=None,
            device=pipe.image_encoder.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )[0].to(device)
    _cache[key] = out
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return out


def combine(embeds: list, weights: list[float]):
    total = sum(weights)
    out = embeds[0] * (weights[0] / total)
    for e, w in zip(embeds[1:], weights[1:]):
        out = out + e * (w / total)
    return out


def neutral(pipe, device, on_miss=None):
    """Embeds for requests without a style while the adapter is loaded: the
    UNet then requires image embeds, so pass these at scale 0."""
    return embed(pipe, "__neutral__", Image.new("RGB", (ENCODER_SIZE, ENCODER_SIZE), (0, 0, 0)), device, on_miss)


def set_scale(pipe, scale: float, mode: str) -> None:
    if mode == "style":
        # InstantStyle: inject only into the SDXL block that carries style,
        # not layout, so references don't dictate composition.
        pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, scale, 0.0]}})
    else:
        pipe.set_ip_adapter_scale(scale)


def clear_cache() -> None:
    _cache.clear()
