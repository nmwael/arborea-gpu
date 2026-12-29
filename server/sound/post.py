"""Audio post-processing: seamless loops and the Amiga-era sound.

The Amiga's Paula chip played 8-bit samples on four hardware channels, at up
to ~28.8 kHz (PAL); game sound was typically sampled around 8-22 kHz. A 2-pole
low-pass ("LED filter", ~3.3 kHz) could be switched on. The 8-bit noise floor
and the reduced bandwidth are much of what makes that sound recognisable.
"""
from __future__ import annotations

import io
from math import gcd
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

AMIGA_LED_HZ = 3275.0

# Standard sound: Amiga-era 8-bit at 22.05 kHz, peak-normalised to -1 dBFS.
# Merged field by field into the request's ``post``; ``null`` switches a field off.
STANDARD_AUDIO_POST = {
    "sample_rate": 22050,
    "bits": 8,
    "normalize_db": -1.0,
    "format": "wav",
}


class AudioPost(BaseModel):
    sample_rate: Optional[int] = Field(default=None, ge=4000, le=48000, description="Resample to this rate.")
    bits: Literal[8, 16] = Field(default=16, description="Sample depth; 8 = Amiga Paula.")
    dither: bool = Field(default=True, description="TPDF dither when reducing to 8 bits.")
    channels: Literal["keep", "mono"] = "keep"
    lowpass_hz: Optional[float] = Field(default=None, ge=200.0, le=20000.0)
    amiga_filter: bool = Field(default=False, description=f"2-pole low-pass at {AMIGA_LED_HZ:.0f} Hz (Amiga LED filter).")
    loop: bool = Field(default=False, description="Make the clip loop seamlessly (equal-power crossfade).")
    loop_crossfade_s: float = Field(default=0.5, ge=0.01, le=5.0)
    fade_in_s: float = Field(default=0.0, ge=0.0, le=10.0, description="Ignored when loop is on.")
    fade_out_s: float = Field(default=0.0, ge=0.0, le=10.0, description="Ignored when loop is on.")
    normalize_db: Optional[float] = Field(default=None, ge=-30.0, le=0.0, description="Peak normalise to dBFS.")
    format: Literal["wav", "ogg"] = Field(default="wav", description="ogg = Vorbis, small files for the browser.")


def merge_standard(given) -> Optional[dict]:
    """``None`` (JSON null) means raw master only: no post at all."""
    if given is None:
        return None
    merged = dict(STANDARD_AUDIO_POST)
    for k, v in dict(given).items():
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    return merged


def _as_2d(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    return a[None, :] if a.ndim == 1 else a


def make_loop(audio: np.ndarray, sr: int, crossfade_s: float) -> np.ndarray:
    """Fold the tail into the head with an equal-power crossfade.

    The result is ``crossfade`` samples shorter; its last sample is followed,
    when looped, by original sample n - crossfade, so playback is continuous.
    """
    a = _as_2d(audio)
    n = a.shape[1]
    f = int(round(crossfade_s * sr))
    f = max(1, min(f, n // 3))
    t = np.linspace(0.0, 1.0, f, endpoint=False, dtype=np.float32)
    fade_in, fade_out = np.sin(t * np.pi / 2), np.cos(t * np.pi / 2)
    out = a[:, : n - f].copy()
    out[:, :f] = a[:, :f] * fade_in + a[:, n - f :] * fade_out
    return out


def lowpass(audio: np.ndarray, sr: int, hz: float, wrap: bool = False) -> np.ndarray:
    """2-pole Butterworth, causal like the Amiga's analogue filter. With
    ``wrap`` (loops) the clip's tail is run through first as filter history,
    so the loop point stays continuous."""
    from scipy.signal import butter, sosfilt

    if hz >= sr / 2 * 0.98:
        return audio
    sos = butter(2, hz, btype="low", fs=sr, output="sos")
    a = _as_2d(audio)
    if not wrap:
        return sosfilt(sos, a, axis=-1).astype(np.float32)
    k = min(a.shape[1], int(0.05 * sr))  # 50 ms settles a 2-pole filter above ~100 Hz
    out = sosfilt(sos, np.concatenate([a[:, -k:], a], axis=1), axis=-1)
    return out[:, k:].astype(np.float32)


def resample(audio: np.ndarray, sr: int, target: int, wrap: bool = False) -> np.ndarray:
    """Polyphase resampling. With ``wrap`` (loops) the filter sees the clip as
    periodic, so the loop point isn't smeared by zero padding."""
    from scipy.signal import resample_poly

    if target == sr:
        return audio
    g = gcd(sr, target)
    up, down = target // g, sr // g
    a = _as_2d(audio)
    if not wrap:
        return resample_poly(a, up, down, axis=-1).astype(np.float32)
    n = a.shape[1]
    k = min(n, int(0.05 * sr))
    padded = np.concatenate([a[:, -k:], a, a[:, :k]], axis=1)
    out = resample_poly(padded, up, down, axis=-1)
    start = int(round(k * up / down))
    length = int(round(n * up / down))
    return out[:, start : start + length].astype(np.float32)


def quantize8(audio: np.ndarray, dither: bool, seed: int = 0) -> np.ndarray:
    """Round to 8-bit steps (256 levels) in float, optionally with TPDF dither."""
    step = 2.0 / 255.0
    a = audio
    if dither:
        rng = np.random.default_rng(seed)
        a = a + (rng.random(a.shape) - rng.random(a.shape)).astype(np.float32) * step
    return np.clip(np.round(a / step) * step, -1.0, 1.0).astype(np.float32)


def process(audio: np.ndarray, sr: int, post: AudioPost, seed: int = 0) -> tuple[np.ndarray, int]:
    """Returns (audio as (channels, samples) float32 in -1..1, sample rate)."""
    a = _as_2d(audio)
    if post.channels == "mono" and a.shape[0] > 1:
        a = a.mean(axis=0, keepdims=True)
    if post.loop:
        a = make_loop(a, sr, post.loop_crossfade_s)
    if post.amiga_filter:
        a = lowpass(a, sr, AMIGA_LED_HZ, wrap=post.loop)
    if post.lowpass_hz:
        a = lowpass(a, sr, post.lowpass_hz, wrap=post.loop)
    if post.sample_rate and post.sample_rate != sr:
        a = resample(a, sr, post.sample_rate, wrap=post.loop)
        sr = post.sample_rate
    if post.normalize_db is not None:
        peak = float(np.abs(a).max()) or 1.0
        a = a * (10 ** (post.normalize_db / 20) / peak)
    if not post.loop:
        n = a.shape[1]
        if post.fade_in_s:
            k = min(n, int(post.fade_in_s * sr))
            a[:, :k] *= np.linspace(0, 1, k, dtype=np.float32)
        if post.fade_out_s:
            k = min(n, int(post.fade_out_s * sr))
            a[:, n - k :] *= np.linspace(1, 0, k, dtype=np.float32)
    a = np.clip(a, -1.0, 1.0)
    if post.bits == 8:
        a = quantize8(a, post.dither, seed)
    return a.astype(np.float32), sr


def encode(audio: np.ndarray, sr: int, fmt: str = "wav", bits: int = 16) -> tuple[bytes, str]:
    """Encode (channels, samples) float audio. Returns (bytes, file extension)."""
    import soundfile as sf

    data = _as_2d(audio).T
    buf = io.BytesIO()
    if fmt == "ogg":
        # One big write crashes libsndfile's Vorbis encoder natively on Windows (stack overflow, exit
        # -1073741571) for long 48 kHz clips, so feed it in blocks.
        with sf.SoundFile(buf, "w", samplerate=sr, channels=data.shape[1], format="OGG", subtype="VORBIS") as f:
            for i in range(0, len(data), 16384):
                f.write(data[i:i + 16384])
        return buf.getvalue(), "ogg"
    sf.write(buf, data, sr, format="WAV", subtype="PCM_U8" if bits == 8 else "PCM_16")
    return buf.getvalue(), "wav"


def decode(raw: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return data.T, int(sr)


def loop_seam(audio: np.ndarray, sr: int, window_s: float = 0.01) -> float:
    """How badly the loop point breaks the waveform: the error of predicting
    the first sample by extrapolating the last two (second difference across
    the seam), relative to the 95th percentile of that error near the seam.
    <= ~1 is continuous; a click scores far higher. Used by tests and checks."""
    a = _as_2d(audio).mean(axis=0).astype(np.float64)
    w = max(8, int(window_s * sr))
    joined = np.concatenate([a[-w:], a[:w]])  # seam sits between index w-1 and w
    d2 = np.abs(joined[2:] - 2 * joined[1:-1] + joined[:-2])
    seam = max(d2[w - 2], d2[w - 1])  # the two second differences that span the seam
    others = np.delete(d2, [w - 2, w - 1])
    return float(seam / (np.percentile(others, 95) or 1e-12))
