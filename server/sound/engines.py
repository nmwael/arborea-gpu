"""Audio engines. Each returns (audio as (channels, samples) float32 in -1..1, sample rate)."""
from __future__ import annotations

import numpy as np

MUSIC_MAX_S = 30.0
ACE_MAX_S = 240.0  # 4 min; the request field allows this much, each engine enforces its own limit
ACE_STEPS = 8  # the turbo checkpoint is distilled for 8 steps
SFX_MAX_S = 47.0  # Stable Audio Open's limit (~47.5 s)
SFX_NEGATIVE = "low quality, distorted, muffled, noise, music"


def is_sfx_model(model_id: str) -> bool:
    return "stable-audio" in model_id.lower()


def is_ace_model(model_id: str) -> bool:
    return "ace-step" in model_id.lower() or "acestep" in model_id.lower()


def music_limit(model_id: str) -> float:
    return ACE_MAX_S if is_ace_model(model_id) else MUSIC_MAX_S


def generate_music(loaded, prompt: str, duration: float, seed: int, device: str):
    """MusicGen: ~50 tokens per second of audio, mono, 32 kHz."""
    import torch

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    inputs = loaded.processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    max_new_tokens = max(16, min(int(duration * 50), 1500))
    with torch.inference_mode():
        values = loaded.model.generate(**inputs, max_new_tokens=max_new_tokens)
    audio = values[0].detach().float().cpu().numpy()
    if audio.ndim == 1:
        audio = audio[None, :]
    sr = 32000
    enc = getattr(loaded.model.config, "audio_encoder", None)
    if enc is not None and getattr(enc, "sampling_rate", None):
        sr = int(enc.sampling_rate)
    elif getattr(loaded.model.config, "sampling_rate", None):
        sr = int(loaded.model.config.sampling_rate)
    return _peak(audio), sr


ACE_SR = 48000


def generate_ace(loaded, prompt: str, lyrics: str, duration: float, seed: int, device: str, *,
                 bpm: int | None = None, keyscale: str | None = None, timesignature: str | None = None, vocal_language: str | None = None,
                 reference: np.ndarray | None = None, cover_strength: float = 0.7):
    """ACE-Step 1.5 (diffusers AceStepPipeline): stereo, 48 kHz. Empty lyrics make it instrumental.

    `reference` is (2, samples) float32 at 48 kHz: cover mode re-renders it in the prompt's style while
    following its melody and harmony. `cover_strength` is how closely (1 = stay on the reference)."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    extra: dict = {}
    if bpm:
        extra["bpm"] = bpm
    if keyscale:
        extra["keyscale"] = keyscale
    if timesignature:
        extra["timesignature"] = timesignature
    if vocal_language:
        extra["vocal_language"] = vocal_language
    if reference is not None:
        extra.update(task_type="cover", src_audio=torch.from_numpy(np.ascontiguousarray(reference)).float(),
                     audio_cover_strength=cover_strength)
    with torch.inference_mode():
        out = loaded.model(
            prompt=prompt,
            lyrics=lyrics or "[instrumental]",
            audio_duration=duration,
            num_inference_steps=ACE_STEPS,
            generator=generator,
            **extra,
        )
    audio = out.audios[0].detach().float().cpu().numpy()
    if audio.ndim == 1:
        audio = audio[None, :]
    return _peak(audio), int(getattr(loaded.model, "sample_rate", 48000))


def generate_sfx(loaded, prompt: str, negative: str | None, duration: float, steps: int, seed: int, device: str):
    """Stable Audio Open: stereo, 44.1 kHz, up to ~47 s; good for effects and ambience."""
    import torch

    pipe = loaded.model
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.inference_mode():
        out = pipe(
            prompt=prompt,
            negative_prompt=negative or None,
            num_inference_steps=steps,
            audio_end_in_s=duration,
            num_waveforms_per_prompt=1,
            generator=generator,
        )
    audio = out.audios[0].float().cpu().numpy()
    return _peak(audio), int(pipe.vae.sampling_rate)


def _peak(audio: np.ndarray) -> np.ndarray:
    """Scale into -1..1 (models can overshoot); silence stays silence."""
    peak = float(np.abs(audio).max())
    return (audio / peak).astype(np.float32) if peak > 1.0 else audio.astype(np.float32)
