# Visual GPU Inference

Local GPU inference server for image and audio generation, built for use with OpenCode and the Arborea project.

- **GPU target:** NVIDIA RTX 5070 (12 GB)
- **Install root:** `E:\arborea-gpu`
- **API:** FastAPI on `http://127.0.0.1:8188` (default)

## What it provides

- `POST /v1/images/generate` — generate a single image from a prompt (general purpose)
- `POST /v1/portraits/generate` — portraits: bust crop, downscale, palette lock, style references
- `POST /v1/textures/generate` — seamless textures: tiling, structure guides, palette lock, style references
- `POST /v1/sprites/generate` — figures cut out of the background (rembg) and fitted into a transparent frame
- `POST /v1/images/postprocess` — crop/downscale/palette-quantize an existing image (CPU only)
- `POST /v1/palettes/extract` — build an N-colour palette (up to 256) from approved art, keeping locked colours
- `POST /v1/audio/generate` — music/ambience (MusicGen) or SFX (Stable Audio Open), Amiga 8-bit standard post
- `POST /v1/audio/postprocess` — resample/loop/filter/8-bit an existing clip (CPU only)
- `GET /health` — health + loaded models
- `GET /v1/models` — configured models

Outputs are saved to `outputs/` and also returned as file paths.

## Setup and run (Windows / PowerShell)

One script does everything: `vgi.ps1`.

```powershell
cd E:\arborea-gpu
.\vgi.ps1 setup      # .venv, CUDA 12.8 PyTorch (RTX 50-series / sm_120), requirements, login autostart
.\vgi.ps1 start      # server under a watchdog, hidden; reachable from the devcontainer
.\vgi.ps1 status     # health, listeners, watchdog, autostart, and whether the running server is stale
.\vgi.ps1 restart    # after changing server code
.\vgi.ps1 stop
.\vgi.ps1 logs       # follow server.err.log (or: logs supervisor)
```

| Option | Effect |
| --- | --- |
| `setup -Dev` | also installs `requirements-dev.txt` (tests) |
| `setup -NoAutostart` | skip the Startup entry (`.\vgi.ps1 autostart on\|off\|status` any time) |
| `start -Foreground` | run in this console, no watchdog (development; Ctrl+C stops it) |
| `start -Full` | use all VRAM (`VGI_LOW_VRAM=0`); the default shares the GPU with a game |
| `start -LocalOnly` | bind `127.0.0.1` instead of `0.0.0.0` |
| `-Port N` | any command, for a second server on another port |
| `stop -WhatIf` | show what would be stopped |

`start` does nothing if a server already answers on the port; use `restart` to load new code. Any `VGI_*`
variable already set in the environment wins over the defaults. The server listens on `0.0.0.0:8188`, which the
Arborea devcontainer reaches as `http://host.docker.internal:8188` (allow inbound TCP 8188 in Windows Firewall if
asked). Run `python -m server.main` by hand only for debugging.

Then, inside the devcontainer:

```bash
curl -fsS http://host.docker.internal:8188/health | python3 -m json.tool
```

Allow inbound TCP 8188 through Windows Firewall if prompted. See `DEVCONTAINER.md`.

## Quick test

```powershell
# health
curl http://127.0.0.1:8188/health

# image
curl -X POST http://127.0.0.1:8188/v1/images/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Painterly dark-fantasy RPG companion portrait bust, hooded tide-gauge keeper, three-quarter framing, dramatic chiaroscuro lighting from the upper left, rich saturated 256-colour palette, highly detailed face, original character design in the spirit of classic 1990s computer-RPG companion portraits but entirely original artwork, dark muted background, no text, no watermark\",\"width\":768,\"height\":1024,\"steps\":30}"

# audio
curl -X POST http://127.0.0.1:8188/v1/audio/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"dark ambient dungeon drone, low bell, distant tide, ominous, loopable game ambience\",\"duration\":8}"
```

## API

### POST /v1/images/generate

```json
{
  "prompt": "string (required)",
  "negative_prompt": "string (optional)",
  "width": 768,
  "height": 1024,
  "steps": 45,
  "guidance_scale": 7.5,
  "seed": null,
  "model": null,
  "name": "optional-output-name",
  "return_base64": false
}
```

Returns JSON with `path` (saved PNG on the host), `seed`, `model`, `width`, `height`, and optionally `image_base64`.

Set `return_base64: true` when calling from inside a container so the image can be written into the mounted repo instead of relying on the Windows host path.

### POST /v1/audio/generate

```json
{
  "prompt": "string (required)",
  "engine": "music",
  "negative_prompt": null,
  "duration": 8,
  "steps": 100,
  "lyrics": null, "vocal_language": null, "bpm": null, "keyscale": null, "timesignature": null,
  "reference_audio_base64": null, "cover_strength": 0.7,
  "model": null,
  "name": "optional-output-name",
  "seed": null,
  "post": {"loop": true, "format": "ogg"},
  "return_base64": false,
  "return_master": false
}
```

- `engine`: `music` = MusicGen (max 30 s) or ACE-Step (max 240 s), `sfx` = Stable Audio Open 1.0 (max 47 s; `steps` applies). Stable Audio
  Open is gated: accept the licence at https://huggingface.co/stabilityai/stable-audio-open-1.0 and give the server an
  `HF_TOKEN` that may read gated repos. Without that the endpoint returns 403.
- ACE-Step only (`VGI_AUDIO_MODEL` / `.\vgi.ps1 music ace-step`): `lyrics` (omit for instrumental), `vocal_language` (code such as `"da"`, default `"en"`), `bpm`, `keyscale` (for example
  `"D minor"`) and `timesignature` (`"2"|"3"|"4"|"6"`) are hints. Output is stereo 48 kHz up to 240 s.
- **Cover mode**: send `reference_audio_base64` (wav/ogg/flac, up to 240 s) and ACE-Step re-renders it in the prompt's
  style while following its melody and harmony. Use it to turn a plain synth render of a score (for example Arborea's
  `src/audio/scores.ts` cues) into a produced track. `cover_strength` 0..1 sets how closely it follows (default 0.7; raise it
  if the tune drifts). When `duration` is omitted it matches the reference. MusicGen and Stable Audio reject a reference
  with 422. Roughly 15-25 s for a 20 s cue once the model is loaded.
  CLI: `python scripts/generate_audio.py --prompt "..." --reference theme.wav --keyscale "D minor" --bpm 66 --raw --out theme.wav`.
- `post` is merged over the Amiga standard `{"sample_rate":22050,"bits":8,"normalize_db":-1,"format":"wav"}`.
  A field set to `null` removes it, and `"post": null` returns the raw master. Fields: `sample_rate`, `bits` (8|16),
  `dither`, `channels` (keep|mono), `lowpass_hz`, `amiga_filter` (3.3 kHz LED filter), `loop`, `loop_crossfade_s`,
  `fade_in_s`, `fade_out_s`, `normalize_db`, `format` (wav|ogg).
- For a loop, the server generates duration plus the crossfade and folds the tail onto the head, so the clip loops
  without a click. `loop_seam` in the response measures the jump at the seam (about 1 or below is clean; raw clips
  measure around 8).
- Every request also saves the 16-bit master (`*.master.wav`) and a recipe for regenerating it.

Returns JSON with `path`, `master_path`, `model`, `duration`, `sample_rate`, `bits`, `format`, `seed`, `loop_seam`,
`recipe`, and optionally `audio_base64` / `master_base64`.

### POST /v1/audio/postprocess

`{"audio_base64": "...", "post": {...}, "name": null, "return_base64": true}`. Applies the same post chain (with the
same standard merge) to a WAV/FLAC/OGG clip of up to 120 s. CPU only.

## Models (defaults)

| Kind  | Default model | Notes |
|-------|---------------|-------|
| image | `stabilityai/stable-diffusion-xl-base-1.0` | SDXL base, fp16, fits 12GB. Good for portraits/graphics. |
| audio | `facebook/musicgen-small` | Music/ambience, about 1.2 GB VRAM. |
| sfx   | `stabilityai/stable-audio-open-1.0` | Sound effects, gated (Stability AI Community License). |

Override via environment variables:

- `VGI_IMAGE_MODEL` — HF model id for images
- `VGI_IMAGE_VARIANT` — HF weight variant for images. Default empty: try `fp16`, fall back to the default
  weights for models without an fp16 variant. Loading SDXL's fp32 weights crashes natively on Windows.
- `VGI_LOW_VRAM` — `1` keeps the SDXL text encoders (~1.6 GB) and the IP-Adapter image encoder (~1.3 GB)
  in system RAM and moves them to the GPU only while encoding, then hands cached VRAM back to Windows after
  each request. Leaves room for a game running alongside; costs well under a second per request. The
  supervisor (autostart) defaults this to `1`; a manual `python -m server.main` defaults to `0`.
- `VGI_SDXL_VAE` — fp16-safe SDXL VAE (default `madebyollin/sdxl-vae-fp16-fix`; `none` keeps the stock VAE,
  which decodes in fp32 and nearly doubles decode VRAM)
- `VGI_IP_ADAPTER_*`, `VGI_T2I_ADAPTER` — adapter repos/weights (defaults: `h94/IP-Adapter` ViT-H SDXL plus,
  `TencentARC/t2i-adapter-canny-sdxl-1.0`); downloaded on first use
- `VGI_IMAGE_CPU_OFFLOAD` — default `0`; weights stream directly to GPU. CPU offload is unstable on Windows and can crash during VAE decode.
- `VGI_AUDIO_MODEL` — HF model id for the music engine
- `VGI_SFX_MODEL` — HF model id for the sfx engine (default `stabilityai/stable-audio-open-1.0`)
- `HF_TOKEN` — Hugging Face token for gated models (the supervisor passes on the user environment)
- `VGI_KEEP_ONE_LOADED` — default `0`; keep both default fp16 pipelines resident. Pipeline reloads are unstable on Windows; set to `1` only with larger models.
- `VGI_HF_HOME` — model cache (default: `E:\arborea-gpu\models`)
- `VGI_DEVICE` — `cuda` (default) or `cpu`
- `VGI_HOST` / `VGI_PORT` — bind address (default `127.0.0.1:8188`)

Container clients also use:

- `VGI_API_BASE` — shared base URL (`http://host.docker.internal:8188`)
- `VGI_IMAGE_URL` — image endpoint (falls back to legacy `VGI_API_URL`)
- `VGI_AUDIO_URL` — audio endpoint

## Graphics endpoints

Full contract and design: [GRAPHICS-ENDPOINTS.md](GRAPHICS-ENDPOINTS.md). In short:

- **Standard look (both endpoints): AGA 128 shared, 216x216.** Unless the request overrides it, `post` is
  `{size: [216, 216], palette_auto: 128, dither: bayer4, dither_strength: 0.25, cleanup: true}`: one
  128-colour palette shared by all variants of the call, light ordered dither, stray pixels removed.
  A `palette`/`palette_gpl` you send stays locked inside the 128. Fields merge one by one; `null`
  switches one off (e.g. `"size": null` returns full size). To keep a whole set on one palette across
  calls, build it once with `/v1/palettes/extract` and send that `.gpl` as `palette_gpl` with
  `"palette_auto": null`.
- **Portraits** (`/v1/portraits/generate`) render an SDXL master (default 896x1152), crop a square bust,
  then downscale and palette-lock it (`post.palette` hex list or `post.palette_gpl` GIMP text).
- **Textures** (`/v1/textures/generate`) render seamless masters of `post.size` x a whole factor near 1080 px (216 -> 1080x1080; circular padding), optionally
  guided by a generated `bricks` / `flagstones` / `planks` edge map (T2I-Adapter), and downscale with
  wrap-around filtering so the final tile still tiles. Their standard post adds `crisp` (simplify detail
  under one final pixel, then restore edges), `bevel 0.8` (lit upper-left rims) and `ramp 8` with
  `dither_strength 0.6`: each material uses at most 8 same-hue shades of your palette, with visible
  ordered dither between them, the AGA-era wall look.
- **Outdoor areas**: sky panoramas and forest/cliff wall faces with `"tiling": "x"` (wraps left/right only;
  the horizon is allowed), ground tiles with the default `"tiling": "both"`, and trees, bushes and rocks as
  sprites with `"kind": "object"`. See GRAPHICS-ENDPOINTS.md, "Outdoor areas".
- **Sprites** (`/v1/sprites/generate`) render a full-body figure at 832x1216, cut it out with rembg, trim
  it, stand it on the bottom of a transparent `post.size` frame (default 216x216) with binary alpha and an
  optional `post.outline`. `animation` (e.g. `{"idle": 2, "attack": 3, "hurt": 1}`) adds frames derived from the
  one figure: idle sway and breathe, a lunge, a hurt flash; aligned and on one palette. Never generate sprites at
  sprite size: SDXL breaks down well below 1024x1024.
- **Style references** (`style.references`, both endpoints) lock look and palette via IP-Adapter. Each
  reference must declare `license` (`cc0`, `public-domain`, `own`, `cc-by`) and, unless `own`, a
  `source_url`; everything is written to the output's `recipe.json`.
- **Retro (AGA-era) look.** `post.palette_auto: N` builds one palette for all variants of a call (AGA
  showed up to 256 colours from 24 bits); a `palette`/`palette_gpl` sent with it stays locked inside it.
  `post.cleanup: true` removes isolated stray pixels but keeps checkerboard dither; `post.channel_bits: 4`
  rounds to 12-bit OCS/ECS colour. For a whole set, build the palette once with `/v1/palettes/extract`
  from approved masters and send that `.gpl` with every later request.
- **Long prompts** are encoded in 75-token chunks on SDXL instead of being cut at CLIP's 77 tokens.
- Every call writes `<name>-<i>.png`, `<name>-<i>.master.png` and `<name>.recipe.json` under
  `outputs/portraits/` or `outputs/textures/`, and returns them as base64 by default.

The server holds no game-specific presets: clients send prompt, palette and references with each request.

CLI client (stdlib only, works inside a container):

```powershell
python scripts\generate_graphics.py portrait --prompt-file brief.txt --palette-gpl palette.gpl `
  --count 4 --out-dir out\portraits

python scripts\generate_graphics.py texture --prompt "flat front-on seamless game texture, slate block wall" `
  --template bricks --rows 6 --cols 4 --palette-gpl palette.gpl `
  --reference "golden.png|own" --seam-preview --out-dir out\textures
```

## Keeping the server running

`.\vgi.ps1 start` runs the server under a watchdog (the `supervise` command inside `vgi.ps1`). It restarts the
server after a crash, backing off from 5 s to 120 s while it keeps crashing, keeps the previous crash's stderr as
`server.err.log.1`, and logs to `supervisor.log`. `.\vgi.ps1 autostart on` (done by `setup`) runs `start` at login.
Re-run it after moving or renaming this folder, since the entry holds the absolute path.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest tests            # CPU only, no models needed
python scripts\gpu_smoke.py       # end-to-end against a running server (uses the GPU)
```

`gpu_smoke.py` checks long-prompt chunking, seed reproducibility, an `own` style reference, a tileable
brick texture's seam, and that `/v1/images/generate` still works with the IP-Adapter resident.

## Notes

- First run downloads models (several GB). They are cached under `models/`.
- RTX 5070 is sm_120 (Blackwell); use a CUDA 12.8 PyTorch build.
- The server loads models lazily on first request to keep idle VRAM low. The IP-Adapter (~1.3 GB VRAM)
  and T2I-Adapter (~0.2 GB) load on the first request that uses them and stay resident.
- SDXL with both adapters needs most of the 12 GB. A game or other GPU app holding VRAM pushes the driver
  into shared system memory (3-4x slower) or causes CUDA out-of-memory errors.
- Windows commit limit: with a small page file and other heavy apps open, loading weights can fail with
  "The paging file is too small" or crash natively. A larger page file (e.g. 16-32 GB) avoids this.
- This is a local-only dev server (binds to 127.0.0.1). Do not expose it publicly without auth.

## Music engine (ACE-Step 1.5)

`.\vgi.ps1 music` (or the menu) chooses the music engine: `musicgen`, `musicgen-medium` or `ace-step`. `ace-step` needs a one-time local
conversion (about 6 GB download, 5.9 GB result) because only the 4B XL build is published in diffusers format and it does not fit 12 GB:

```
python -c "from huggingface_hub import snapshot_download as d; d('ACE-Music/Ace-Step1.5', local_dir='models/ace-step-1.5-src', allow_patterns=['acestep-v15-turbo/*','vae/*','Qwen3-Embedding-0.6B/*','config.json'])"
python scripts/convert_ace_step.py --checkpoint_dir models/ace-step-1.5-src --dit_config acestep-v15-turbo --output_dir models/ace-step-1.5-turbo-diffusers --dtype bf16
```

The source folder can be deleted afterwards. If loading crashes with access violations or "paging file is too small", Windows has run out of
memory commit: stop WSL (`wsl --shutdown`) or enlarge the pagefile. ACE-Step takes an optional `lyrics` field and makes up to 240 s (4 min).
