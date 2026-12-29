# Onboarding: arborea-gpu (VGI)

VGI is a local GPU inference server, a FastAPI app on `127.0.0.1:8188`. It generates retro-style **graphics**
(portraits and seamless textures) and **audio** (music, ambience and sound effects) for
[Arborea](https://github.com/nmwael/arborea), a 90s-style grid-based browser RPG in the spirit of *Ishar 2*.
It runs on one RTX 5070 (12 GB) under Windows 11, often while a game is running next to it.

## 1. The one rule: endpoints only

VGI is **stateless and generic**. It takes a prompt and options and returns pixels or samples, plus a recipe.

| VGI owns | Arborea owns |
|---|---|
| Endpoints, models, post-processing (palette lock, dithering, downscale, tiling, 8-bit audio) | Prompts, lore, character and location data |
| Recipes (how an asset was made: seed, model, versions) | The game palette (`arborea.gpl`), style references, provenance |
| Licence checks on references that are passed in | Choosing which assets ship and where they go in the repo |

Don't add Arborea-specific data, character lists or "generate the game's assets" logic here. If a feature needs
to know what Arborea *is*, it belongs in Arborea's client scripts (`.devcontainer/gpu-api.py`,
`.opencode/skills/gpu-inference`), not in this repo.

## 2. Setup

```powershell
cd E:\arborea-gpu
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128   # needed for sm_120
pip install -r requirements.txt -r requirements-dev.txt
```

- Models download on first use to `E:\arborea-gpu\models` (`VGI_HF_HOME`). Budget about 30 GB.
- **Music engine:** choose with `.\vgi.ps1 music musicgen|musicgen-medium|ace-step`. Only ACE-Step sings; leave `lyrics` out for instrumental.
- **Hugging Face token:** Stable Audio Open (SFX) is gated. Accept the licence at
  https://huggingface.co/stabilityai/stable-audio-open-1.0. Then set a User environment variable `HF_TOKEN`.
  A fine-grained token needs "read access to public gated repos". Never commit or print the token.
- Windows tip: a small page file causes `OSError 1455` / "paging file too small" while models load. 16–32 GB helps.

## 3. Run

| Command | When |
|---|---|
| `.\vgi.ps1 setup` | Once: `.venv`, CUDA PyTorch, requirements, login autostart. |
| `.\vgi.ps1 start` | Everyday use. A watchdog restarts on crash with backoff, binds `0.0.0.0` so the devcontainer reaches `host.docker.internal:8188`, defaults to `VGI_LOW_VRAM=1`, one instance per port. Logs: `server.err.log`, `supervisor.log`. |
| `.\vgi.ps1 start -Foreground -Full` | Development: this console, full VRAM mode. |
| `.\vgi.ps1 restart` / `stop` / `status` / `logs` | After changing server code (`status` warns when the running server is older than `server\*.py`). |

Check it: `curl http://127.0.0.1:8188/health` shows the loaded models and VRAM. Free VRAM with
`POST /v1/admin/unload?which=all|image|audio`.

**Low-VRAM mode** (`VGI_LOW_VRAM=1`) keeps the text and image encoders in RAM, moves them to the GPU only
while encoding, and empties the CUDA cache after each request. Use it when a game shares the GPU.

## 4. Endpoints

| Endpoint | What it does | GPU |
|---|---|---|
| `POST /v1/portraits/generate` | SDXL portrait, bust crop, downscale, palette | yes |
| `POST /v1/textures/generate` | Seamless SDXL texture: `tiling` both (floors, walls) or x (sky panoramas, forest edges), optional structure guide (bricks/flagstones/planks or a canny image) and style references | yes |
| `POST /v1/sprites/generate` | `kind` figure (creatures) or object (trees, rocks): SDXL render, background removed (rembg, plus a white key for objects), trimmed and fitted into a transparent frame | yes |
| `POST /v1/images/generate` | General-purpose single image (warns below 640x640 on SDXL) | yes |
| `POST /v1/images/postprocess` | Crop, downscale and palette-quantize an existing image | no |
| `POST /v1/palettes/extract` | Build a palette of N colours (up to 256) from approved art, keeping locked colours | no |
| `POST /v1/audio/generate` | `engine: music` (MusicGen ≤30 s, or ACE-Step ≤240 s with optional `lyrics` for vocals plus `vocal_language`, `bpm`, `keyscale`, `timesignature` and cover mode via `reference_audio_base64`) or `sfx` (Stable Audio Open, ≤47 s) | yes |
| `POST /v1/audio/postprocess` | Resample, loop, filter, convert to 8-bit | no |
| `GET /v1/models`, `GET /health` | Configured models, standards, status | – |

The full graphics contract and design are in [GRAPHICS-ENDPOINTS.md](GRAPHICS-ENDPOINTS.md). Request examples are in
[README.md](README.md).

### House standards (applied unless the caller overrides them)

- **Graphics:** "AGA 128 shared, 216 px". Output is 216×216, with an automatic 128-colour palette shared across the
  batch, Bayer 4×4 dither at 0.25, and stray-pixel cleanup. Masters are ~1080² (textures, a whole multiple of the final size) and 896×1152 (portraits).
  In `post`, a field set to `null` removes that part of the standard.
- **Audio:** "Amiga Paula". 8-bit at 22.05 kHz, peaks normalized to -1 dBFS, WAV by default (`format: ogg` for the browser).
  `post.loop` makes a seamless equal-power loop, and `amiga_filter` applies the 3.3 kHz LED low-pass. `"post": null`
  returns the raw master. A 16-bit master and a recipe are always saved.

Every generated asset writes `<name>.recipe.json`. It holds the request (base64 removed), seed, model and library
versions, so the asset can be reproduced. Style references must declare a licence: `cc0`, `public-domain`,
`own` or `cc-by` (with author). Anything else is rejected.

### Audio from the command line (samples)

Two clients wrap `POST /v1/audio/generate`. The server must be running (`.\vgi.ps1 start`). Without `--out` the server
saves the file under `outputs\audio\` and returns its `path`. With `--out` the Python client also writes a local copy.

**`scripts\generate_audio.py`** (full option set; `--help` lists everything):

```powershell
# Sound effect (Stable Audio Open, ≤47 s, gated licence + HF_TOKEN)
.\.venv\Scripts\python scripts\generate_audio.py --engine sfx --prompt "wooden door creak, dungeon" --duration 3 --out outputs\door.wav

# Instrumental music bed, seamless loop (MusicGen or ACE-Step, whichever the server runs)
.\.venv\Scripts\python scripts\generate_audio.py --prompt "slow dungeon ambience, low drones" --duration 20 --loop --out outputs\dungeon.wav

# Sung music with lyrics (ACE-Step only); tags go on their own lines
.\.venv\Scripts\python scripts\generate_audio.py --prompt "warm nordic folk ballad, female vocals, acoustic guitar" `
  --lyrics "[verse]`nSolen går ned bag de gamle træer`n[chorus]`nGå med mig hjem" `
  --vocal-language da --bpm 84 --keyscale "D minor" --timesignature 4 --duration 30 --seed 7 --out outputs\ballad.wav

# Cover mode (ACE-Step only): re-render a plain synth render of a score in a produced style
.\.venv\Scripts\python scripts\generate_audio.py --prompt "orchestral western theme" --reference score.wav --cover-strength 0.7 --duration 30 --out outputs\cover.wav

# Full-quality master instead of the Amiga 8-bit standard, ogg for the browser
.\.venv\Scripts\python scripts\generate_audio.py --prompt "calm village theme" --raw --out outputs\village.wav
.\.venv\Scripts\python scripts\generate_audio.py --prompt "calm village theme" --format ogg --bits 16 --out outputs\village.ogg
```

**`scripts\generate-audio.ps1`** (small PowerShell client with no dependencies; prints the JSON response, so read `path`
for the file. It has `-Seed`, `-Out` (copy the result next to you), `-Raw` and `-Format ogg` (compressed Vorbis at 16-bit 48 kHz, not the 8-bit Amiga sound), but no loop, format or fade options: use the
Python client for those. Its flags are PowerShell style (`-Prompt`), not `--prompt`):

```powershell
.\scripts\generate-audio.ps1 -Prompt "sword clash, metal" -Engine sfx -Duration 2 -Name sword-clash
.\scripts\generate-audio.ps1 -Prompt "calm village theme" -Seed 7 -Out .\village.wav
.\scripts\generate-audio.ps1 -Prompt "calm village theme" -Seed 7 -Format ogg -Out .\village.ogg   # compressed, full quality
.\scripts\generate-audio.ps1 -Prompt "tavern fiddle jig" -Duration 20 -Name tavern
.\scripts\generate-audio.ps1 -Prompt "nordic folk ballad, female vocals" -Lyrics "[verse]`nHej verden" `
  -VocalLanguage da -Bpm 84 -Keyscale "D minor" -TimeSignature 4 -Duration 30 -Name ballad
```

A complete song, end to end: Danish lyrics in a here-string (one lyric line per line, tags on their own lines),
2 minutes, reproducible, compressed to OGG and copied next to you:

```powershell
$lyrics = @"
[verse]
Skærmen lyser op, vi er klar til vores spil,
i en verden fuld af blokke, hvor vi gør, hvad vi vil.

[chorus]
Vi er et hold i Minecraft, sammen er vi bedst,
hver en lille firkant bliver til en kæmpe fest!

[verse]
Med tårne, broer og haver i alle regnbuens farver,
vi skaber hele byer, som hele verden arver.

[chorus]
Vi er et hold i Minecraft, sammen er vi bedst,
hver en lille firkant bliver til en kæmpe fest!
"@

.\scripts\generate-audio.ps1 -Name minecraft_song -Duration 120 -Seed 7 -Format ogg -Out .\minecraft_song.ogg `
  -Prompt "upbeat acoustic pop, warm family song, acoustic guitar, cheerful vocals" `
  -Lyrics $lyrics -VocalLanguage da -Bpm 110 -Keyscale "C major" -TimeSignature 4
```

It needs the ACE-Step engine and takes a few minutes. Drop `-Format ogg` for the 8-bit Amiga WAV, or use `-Raw` for the 48 kHz WAV master
(about 11x the size of the OGG). The server also keeps its own copy in `outputs\audio\`.

Rules of thumb:

- Vocals, `vocal_language`, `bpm`, `keyscale`, `timesignature` and cover mode only work when the server music engine is
  ACE-Step (`.\vgi.ps1 music ace-step`, then `.\vgi.ps1 restart`). With MusicGen they are ignored. `sfx` ignores them too.
- In PowerShell, line breaks in lyrics are `` `n `` inside double quotes (or a here-string). `generate-audio.ps1` also turns a typed `\n` into a line break. Danish and other non-ASCII lyrics work in both clients. Long songs take a while (about 2 minutes of audio is several minutes of generation), and the script waits up to 30 minutes.
- Omit `--lyrics` for instrumental. Without `--vocal-language` the lyrics are treated as English.
- Default output is the Amiga standard (8-bit, 22.05 kHz, -1 dBFS WAV). Use `--raw` for the untouched master.
- The same `--seed` with the same prompt reproduces a clip. The response's `recipe` field records how a clip was made.
- From the devcontainer or from Arborea use `python3 .devcontainer/gpu-api.py audio ...`, which has the same music options.

## 5. Code map

```
server/
  main.py         uvicorn entry
  api.py          all routes, request/response schemas for images and audio, serialization lock
  config.py       settings from VGI_* env vars (empty value means default)
  models.py       ModelManager: lazy load/unload of SDXL, IP-Adapter, T2I-Adapter, MusicGen, Stable Audio; on_gpu()
  graphics/
    runner.py     one SDXL run (tile, style, structure, long prompts); used by all image endpoints
    prompts.py    long-prompt encoding in 75-token CLIP chunks
    style.py      IP-Adapter InstantStyle (style-only) embeddings, cached by sha
    tiling.py     circular padding (both axes or x only), wrap axes, seam preview
    templates.py  bricks / flagstones / planks structure guides
    resample.py   bust crop, wrap-aware downscale
    crisp.py      crisp (median at 2x, then sharpen) and bevel post steps
    ramp.py       hue-coherent ramps: group hues, one palette ramp per material
    sprite.py     rembg cut-out, trim and fit into a frame, outline, edge-touch check
    animate.py    procedural sprite frames: idle sway/breathe, attack lunge, hurt flash
    palette.py    OKLab quantize, Bayer / Floyd–Steinberg dither
    retro.py      k-means palette extraction, bit snapping (OCS/ECS), pixel cleanup, GPL export
    postprocess.py  prepare, resolve palette, finish (shared by generate and postprocess)
    schemas.py    graphics request models, STANDARD_POST, negative prompts, licence gate
    recipe.py     recipe JSON
  sound/
    engines.py    MusicGen, ACE-Step and Stable Audio Open generation
    post.py       Amiga post chain, loop crossfade, loop_seam metric, WAV/OGG encode
scripts/          CLI clients (generate_graphics.py, generate_audio.py, ...), gpu_smoke.py, supervisor
tests/            pytest: CPU-only, stub pipelines, no model downloads
```

## 6. Testing

```powershell
.\.venv\Scripts\python -m pytest -q          # about 20 s, CPU only, must stay green
.\.venv\Scripts\python scripts\gpu_smoke.py   # real GPU end-to-end against a running server
```

`gpu_smoke.py` checks reproducibility with the same seed, texture seams (ratio ≤ 1.0 against the roughest
interior line) and VRAM. Use `--steps 12 --portrait-size 640 832 --texture-size 768` for a quick run while gaming.
Audio loops report `loop_seam`: about 1 or below is clean, and raw clips measure about 8.

## 7. Gotchas we hit

- **SDXL must load as fp16.** Loading the fp32 weights crashes natively on Windows. `_load_image` tries `fp16` first.
- **Use the fp16-fix VAE** (`madebyollin/sdxl-vae-fp16-fix`). The stock VAE upcasts to fp32 and nearly doubles decode VRAM.
- **No attention slicing** while the IP-Adapter is loaded (it breaks its attention processors).
- **CPU offload is unstable on Windows.** Weights stream straight to CUDA with `device_map="cuda"`.
- **Requests are serialized.** One GPU job runs at a time, and later calls queue.
- **Floyd–Steinberg is capped at 512×512.** Dither after the downscale, not on the master.
- **VRAM is shared with games.** With SDXL, Stable Audio and a game all loaded, usage reaches about 11.7 GB and steps slow
  to a third of normal speed. Unload what you're not using.
- **Git Bash path mangling:** use `MSYS_NO_PATHCONV=1` for `git show origin/main:.devcontainer/...`.

## 8. Workflow

- Work happens on `main`. Commits are made unsigned with `--no-gpg-sign`.
- Keep the tests CPU-only and fast. Add a test with every post-processing change.
- Update `README.md` / `GRAPHICS-ENDPOINTS.md` when a request or response contract changes. Arborea's client scripts depend on them.
