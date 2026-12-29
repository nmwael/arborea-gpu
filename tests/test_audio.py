import base64
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import server.api as api
from server.sound import engines
from server.sound import post as ap

client = TestClient(api.app)
SR = 32000


def _tone(seconds=3.0, sr=SR, freq=220.0, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    # Slightly detuned so the clip's end does NOT line up with its start.
    a = 0.6 * np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(2 * np.pi * freq * 1.37 * t + 1.0)
    return np.repeat(a[None, :], channels, axis=0).astype(np.float32)


def test_loop_crossfade_makes_the_seam_continuous():
    a = _tone()
    assert ap.loop_seam(a, SR) > 5  # raw clip clicks when looped
    looped = ap.make_loop(a, SR, 0.25)
    assert looped.shape[1] == a.shape[1] - int(0.25 * SR)
    assert ap.loop_seam(looped, SR) < 1.5


def test_loop_stays_continuous_through_filter_and_resample():
    post = ap.AudioPost(loop=True, amiga_filter=True, sample_rate=22050, bits=16)
    out, sr = ap.process(_tone(), SR, post)
    assert ap.loop_seam(out, sr) < 1.5


def test_amiga_standard_is_8bit_22k():
    post = ap.AudioPost(**ap.STANDARD_AUDIO_POST)
    out, sr = ap.process(_tone(), SR, post, seed=1)
    assert sr == 22050 and out.shape[1] == int(3.0 * 22050)
    levels = np.unique(np.round((out + 1) / 2 * 255))
    assert len(levels) <= 256
    assert abs(np.abs(out).max() - 10 ** (-1 / 20)) < 0.02  # -1 dBFS peak
    data, ext = ap.encode(out, sr, "wav", 8)
    info = sf.info(io.BytesIO(data))
    assert ext == "wav" and info.subtype == "PCM_U8" and info.samplerate == 22050


def test_amiga_filter_cuts_highs():
    t = np.arange(SR) / SR
    hiss = np.sin(2 * np.pi * 9000 * t).astype(np.float32)[None, :]
    out, _ = ap.process(hiss, SR, ap.AudioPost(amiga_filter=True))
    assert np.abs(out[:, SR // 100:]).max() < 0.15  # steady state, after the filter settles (~10 ms)


def test_ogg_encode_round_trip():
    data, ext = ap.encode(_tone(channels=2), SR, "ogg")
    audio, sr = ap.decode(data)
    assert ext == "ogg" and sr == SR and audio.shape[0] == 2


def test_merge_standard_and_null():
    assert ap.merge_standard(None) is None
    m = ap.merge_standard({"loop": True, "bits": None})
    assert m["loop"] is True and "bits" not in m and m["sample_rate"] == 22050


class _LoadedAudio:
    def __init__(self, model_id, kind):
        self.model_id, self.kind = model_id, kind


@pytest.fixture
def stub(monkeypatch):
    calls = []

    def fake_music(loaded, prompt, duration, seed, device):
        calls.append(("music", duration))
        return _tone(duration), SR

    def fake_sfx(loaded, prompt, negative, duration, steps, seed, device):
        calls.append(("sfx", duration, negative, steps))
        return _tone(duration, sr=44100, channels=2), 44100

    monkeypatch.setattr(engines, "generate_music", fake_music)
    monkeypatch.setattr(engines, "generate_sfx", fake_sfx)
    monkeypatch.setattr(api.manager, "get_audio",
                        lambda m=None: _LoadedAudio(m, "sfx" if engines.is_sfx_model(m) else "music"))
    return calls


def test_music_default_is_amiga_standard_and_keeps_old_fields(stub):
    r = client.post("/v1/audio/generate", json={"prompt": "drone", "duration": 4, "seed": 1, "return_base64": True})
    assert r.status_code == 200, r.text
    body = r.json()
    for key in ("ok", "path", "model", "duration", "sample_rate", "seed", "seconds", "audio_base64"):
        assert key in body  # response shape existing clients rely on
    assert body["sample_rate"] == 22050 and body["bits"] == 8 and body["format"] == "wav"
    assert sf.info(io.BytesIO(base64.b64decode(body["audio_base64"]))).subtype == "PCM_U8"
    assert body["master_path"].endswith(".master.wav")


def test_loop_generates_extra_for_the_crossfade(stub):
    r = client.post("/v1/audio/generate", json={
        "prompt": "drone", "duration": 4, "seed": 1, "post": {"loop": True, "loop_crossfade_s": 0.5, "format": "ogg"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert stub[0] == ("music", 4.5)
    assert abs(body["duration"] - 4.0) < 0.01 and body["format"] == "ogg" and body["path"].endswith(".ogg")
    assert body["loop_seam"] < 3  # ogg + 8-bit dither noise raise the floor a little


def test_sfx_engine_routes_to_stable_audio(stub):
    r = client.post("/v1/audio/generate", json={"prompt": "door creak", "engine": "sfx", "duration": 2, "steps": 50})
    assert r.status_code == 200, r.text
    assert stub[0] == ("sfx", 2.0, engines.SFX_NEGATIVE, 50)
    assert "stable-audio" in r.json()["model"]


def test_raw_master_with_null_post(stub):
    r = client.post("/v1/audio/generate", json={"prompt": "x", "duration": 2, "post": None})
    body = r.json()
    assert r.status_code == 200 and body["sample_rate"] == SR and body["bits"] == 16
    assert body["path"] == body["master_path"]


@pytest.mark.parametrize("payload,status", [
    ({"engine": "music", "duration": 40}, 422),
    ({"engine": "sfx", "model": "facebook/musicgen-small"}, 422),
    ({"engine": "music", "model": "stabilityai/stable-audio-open-1.0"}, 422),
])
def test_audio_rejects(stub, payload, status):
    r = client.post("/v1/audio/generate", json={"prompt": "x", **payload})
    assert r.status_code == status, r.text
    assert not stub


def test_gated_model_error_is_explained(monkeypatch):
    def boom(m=None):
        raise OSError("401 Client Error: gated repo")
    monkeypatch.setattr(api.manager, "get_audio", boom)
    r = client.post("/v1/audio/generate", json={"prompt": "x", "engine": "sfx", "duration": 2})
    assert r.status_code == 403 and "hf auth login" in r.text


def test_audio_postprocess_endpoint():
    data, _ = ap.encode(_tone(), SR, "wav", 16)
    r = client.post("/v1/audio/postprocess", json={
        "audio_base64": base64.b64encode(data).decode(), "post": {"loop": True, "amiga_filter": True},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sample_rate"] == 22050 and body["bits"] == 8 and body["loop_seam"] < 3


@pytest.fixture
def ace_stub(monkeypatch):
    seen = {}

    def fake_ace(loaded, prompt, lyrics, duration, seed, device, **kw):
        seen.update(duration=duration, lyrics=lyrics, **kw)
        return _tone(duration, sr=48000, channels=2), 48000

    monkeypatch.setattr(engines, "generate_ace", fake_ace)
    monkeypatch.setattr(api.manager, "get_audio", lambda m=None: _LoadedAudio(m, "ace"))
    return seen


def _wav_b64(seconds, sr=22050, channels=1):
    buf = io.BytesIO()
    sf.write(buf, _tone(seconds, sr=sr, channels=channels).T, sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_ogg_encode_long_48k_stereo_does_not_crash():
    # A single sf.write of ~20 s at 48 kHz killed the process natively; encode() writes in blocks.
    audio = _tone(20.0, sr=48000, channels=2)
    raw, ext = ap.encode(audio, 48000, "ogg", 16)
    back, sr = ap.decode(raw)
    assert ext == "ogg" and sr == 48000 and abs(back.shape[1] / sr - 20.0) < 0.1


def test_ace_vocals_pass_language(ace_stub):
    r = client.post("/v1/audio/generate", json={
        "prompt": "folk", "model": "ace-step-1.5-turbo-diffusers", "duration": 4,
        "lyrics": "[verse]\nHej verden", "vocal_language": "da", "post": None})
    assert r.status_code == 200, r.text
    assert ace_stub["vocal_language"] == "da" and "Hej" in ace_stub["lyrics"]
    bad = client.post("/v1/audio/generate", json={"prompt": "x", "vocal_language": "Danish!"})
    assert bad.status_code == 422


def test_ace_cover_mode_resamples_reference_and_defaults_duration(ace_stub):
    r = client.post("/v1/audio/generate", json={
        "prompt": "western score", "model": "ace-step-1.5-turbo-diffusers", "reference_audio_base64": _wav_b64(5.0),
        "cover_strength": 0.6, "bpm": 66, "keyscale": "D minor", "timesignature": "4", "post": None,
    })
    assert r.status_code == 200, r.text
    ref = ace_stub["reference"]
    assert ref.shape == (2, 5 * 48000) and ace_stub["cover_strength"] == 0.6
    assert abs(ace_stub["duration"] - 5.0) < 0.01  # duration omitted: follows the reference
    assert ace_stub["bpm"] == 66 and ace_stub["keyscale"] == "D minor" and ace_stub["timesignature"] == "4"
    assert "reference_audio_sha256" in r.json()["recipe"]["inputs"]
    assert "reference_audio_base64" not in r.json()["recipe"]["request"]


def test_ace_long_duration_allowed_and_explicit_duration_wins(ace_stub):
    r = client.post("/v1/audio/generate", json={"prompt": "x", "model": "ace-step-1.5-turbo-diffusers",
                                                "duration": 200, "post": None})
    assert r.status_code == 200, r.text
    assert ace_stub["duration"] == 200 and ace_stub["reference"] is None
    r = client.post("/v1/audio/generate", json={"prompt": "x", "model": "ace-step-1.5-turbo-diffusers", "duration": 241})
    assert r.status_code == 422


@pytest.mark.parametrize("payload,status", [
    ({"model": "facebook/musicgen-small"}, 422),  # cover needs ACE-Step
    ({"model": "ace-step-1.5-turbo-diffusers", "reference_audio_base64": "!!!"}, 400),
    ({"model": "ace-step-1.5-turbo-diffusers", "reference_audio_base64": base64.b64encode(b"not audio").decode()}, 400),
])
def test_cover_rejects(ace_stub, payload, status):
    payload = {"reference_audio_base64": _wav_b64(1.0), **payload}
    r = client.post("/v1/audio/generate", json={"prompt": "x", **payload})
    assert r.status_code == status, r.text
