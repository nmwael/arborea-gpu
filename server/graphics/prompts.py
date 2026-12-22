"""SDXL prompt encoding without CLIP's 77-token truncation.

Long prompts are split into 75-token chunks, each encoded separately by both
SDXL text encoders and concatenated along the sequence axis. Pooled embeds
come from the first chunk, as in diffusers' own encode_prompt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

CHUNK = 75
MAX_CHUNKS = 4  # 300 tokens; beyond that SDXL attention gets diluted anyway


@dataclass
class Encoded:
    kwargs: dict
    prompt_tokens: int
    chunks: int
    warnings: list[str] = field(default_factory=list)


def is_sdxl(pipe) -> bool:
    return getattr(pipe, "tokenizer_2", None) is not None and getattr(pipe, "text_encoder_2", None) is not None


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def _split(ids: list[int]) -> list[list[int]]:
    return [ids[i : i + CHUNK] for i in range(0, len(ids), CHUNK)] or [[]]


def _encode(tok, enc, chunks: list[list[int]], device):
    bos, eos = tok.bos_token_id, tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    hidden, pooled = [], None
    for c in chunks:
        ids = [bos] + c + [eos]
        ids += [pad] * (CHUNK + 2 - len(ids))
        out = enc(torch.tensor([ids], device=enc.device), output_hidden_states=True)
        hidden.append(out.hidden_states[-2])
        if pooled is None:
            pooled = out[0]
    return torch.cat(hidden, dim=1), pooled


@torch.inference_mode()
def encode_sdxl(pipe, prompt: str, negative: str | None, device) -> Encoded:
    toks = (pipe.tokenizer, pipe.tokenizer_2)
    encs = (pipe.text_encoder, pipe.text_encoder_2)
    warnings: list[str] = []

    pos_ids = [t(prompt, add_special_tokens=False).input_ids for t in toks]
    neg_ids = [t(negative or "", add_special_tokens=False).input_ids for t in toks]
    n = max(len(_split(i)) for i in pos_ids + neg_ids)
    if n > MAX_CHUNKS:
        warnings.append(
            f"prompt or negative prompt is longer than {CHUNK * MAX_CHUNKS} tokens; "
            f"text after token {CHUNK * MAX_CHUNKS} was ignored"
        )
        n = MAX_CHUNKS

    def chunks(ids):
        c = _split(ids)[:n]
        return c + [[]] * (n - len(c))

    pos_h, neg_h = [], []
    pooled = neg_pooled = None
    for tok, enc, p, q in zip(toks, encs, pos_ids, neg_ids):
        h, pooled = _encode(tok, enc, chunks(p), device)
        pos_h.append(h)
        h, neg_pooled = _encode(tok, enc, chunks(q), device)
        neg_h.append(h)
    prompt_embeds = torch.cat(pos_h, dim=-1)
    negative_embeds = torch.cat(neg_h, dim=-1)

    if not negative and getattr(pipe.config, "force_zeros_for_empty_prompt", False):
        negative_embeds = torch.zeros_like(prompt_embeds)
        neg_pooled = torch.zeros_like(pooled)

    # Encoders may sit on another device (low-VRAM mode); results go to ``device``.
    dtype = pipe.text_encoder_2.dtype
    return Encoded(
        kwargs={
            "prompt_embeds": prompt_embeds.to(device=device, dtype=dtype),
            "negative_prompt_embeds": negative_embeds.to(device=device, dtype=dtype),
            "pooled_prompt_embeds": pooled.to(device=device, dtype=dtype),
            "negative_pooled_prompt_embeds": neg_pooled.to(device=device, dtype=dtype),
        },
        prompt_tokens=len(pos_ids[0]),
        chunks=n,
        warnings=warnings,
    )
