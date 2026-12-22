# Visual GPU Inference — Arborea integration

This machine now has a local GPU inference API that complements `arborea`.

- **Arborea repo (local clone for reference):** `C:\Users\ninom\AppData\Local\Temp\opencode\arborea`
- **Arborea remote:** https://github.com/nmwael/arborea
- **Inference server:** `E:\visualgpuinferance` (this folder), API at `http://127.0.0.1:8188`

## How this fits Arborea

Arborea is a browser dungeon-crawler (Vite + TS). It needs generated assets:

- **Portraits** (40 companions) — see `arborea/docs/assets/ai-portraits.md` and `arborea/docs/lore/characters/**/<slug>.md`.
  - Style: painterly dark-fantasy RPG companion portrait bust, 3/4 framing, dramatic chiaroscuro upper-left, rich saturated 256-color look, original (not Ishar).
  - Generate at 768x1024 (or 1024x1024), then downscale/quantize to 256px for the game.
- **Sprites / scene graphics** — concept art / textures / item icons can be generated, then hand-finished and packed with `npm run sprites:export` in arborea.
- **Audio** — ambience/music via MusicGen and SFX via Stable Audio Open, delivered by default as Amiga-style 8-bit 22.05 kHz WAV (or OGG, optionally a seamless loop). Arborea currently uses procedural WebAudio (`src/audio/*`); generated WAVs can be used as reference or imported as assets.

## Use with OpenCode

This API is plain HTTP, so you can call it from OpenCode terminal commands or scripts:

```powershell
# 1) start the server (once)
cd E:\visualgpuinferance
.\.venv\Scripts\Activate.ps1
python -m server.main

# 2) generate a portrait (from another terminal / OpenCode shell)
python E:\visualgpuinferance\scripts\generate_portrait.py --name brannoc-tull --prompt "<prompt from arborea character file + style template>"

# 3) generate audio
python E:\visualgpuinferance\scripts\generate_audio.py --name saltwatch-ambience --duration 10 --loop --format ogg --prompt "dark ambient coastal dungeon drone, low bell, distant tide"
python E:\visualgpuinferance\scripts\generate_audio.py --engine sfx --name door-creak --duration 3 --prompt "heavy wooden door creaking open, stone dungeon"
```

## Endpoints

- `GET /health` — status + loaded models + VRAM
- `POST /v1/images/generate` — `{prompt, width, height, steps, guidance_scale, seed, name, model}` -> PNG path
- `POST /v1/portraits/generate` — portrait masters + bust crop + palette-locked game size, style references
- `POST /v1/textures/generate` — seamless textures, structure guides (bricks/flagstones/planks), palette lock
- `POST /v1/images/postprocess` — crop/downscale/palette-quantize an existing image (CPU only)
- Full request format: `GRAPHICS-ENDPOINTS.md`; CLI client: `scripts/generate_graphics.py`
- `POST /v1/audio/generate` — `{prompt, engine: music|sfx, duration, name, model, seed, post}` -> WAV/OGG path + 16-bit master + recipe
- `POST /v1/audio/postprocess` — `{audio_base64, post}` -> Amiga-standard clip (CPU)
- `POST /v1/admin/unload?which=all|image|audio` — free VRAM
- Add `"return_base64": true` to image/audio requests when generating from inside the devcontainer; clients then write the file into the mounted repo.

The Arborea checkout at `D:\dev\Arborea` already includes `.opencode/skills/gpu-inference/SKILL.md` and `.devcontainer/gpu-api.py` / `.devcontainer/arborea-portrait.py` helpers. The devcontainer config defines `VGI_API_BASE=http://host.docker.internal:8188` for both audio and visual endpoints, plus `VGI_IMAGE_URL`, `VGI_AUDIO_URL`, and the legacy `VGI_API_URL` alias for images.

## Recommended models (RTX 5070 12GB)

- Image (default): `stabilityai/stable-diffusion-xl-base-1.0` (SDXL, fp16, streamed directly to GPU)
- Audio (default): `facebook/musicgen-small` (music), `stabilityai/stable-audio-open-1.0` (sfx, gated)

You can swap models per-request via `model` or globally via `VGI_IMAGE_MODEL` / `VGI_AUDIO_MODEL` / `VGI_SFX_MODEL`.

## Notes

- First run downloads models into `E:\visualgpuinferance\models` (large).
- The server lazy-loads models and keeps both default fp16 pipelines loaded to avoid unstable reloads on Windows. Change `VGI_KEEP_ONE_LOADED=1` only if you switch to larger models.
- Bind is localhost-only by default.
