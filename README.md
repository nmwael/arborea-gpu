# Visual GPU Inference

Local GPU inference server for image and audio generation, built for use with OpenCode and the Arborea project.

- **GPU target:** NVIDIA RTX 5070 (12 GB)
- **Install root:** `E:\visualgpuinferance`
- **API:** FastAPI on `http://127.0.0.1:8188` (default)

## What it provides

- `POST /v1/images/generate` — generate images (portraits, concept art, sprites/textures)
- `POST /v1/audio/generate` — generate audio/music/SFX (MusicGen)
- `GET /health` — health + loaded models
- `GET /v1/models` — configured models

Outputs are saved to `outputs/` and also returned as file paths.

## Setup (Windows / PowerShell)

```powershell
cd E:\visualgpuinferance
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch (CUDA 12.8 build — required for RTX 50-series / sm_120)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Server + model deps
pip install -r requirements.txt
```

> If you already have a working CUDA torch install, skip the torch line.

## Run

```powershell
cd E:\visualgpuinferance
.\.venv\Scripts\Activate.ps1
python -m server.main
# or
.\start-server.ps1
```

The server listens on `127.0.0.1:8188` by default. Change with `VGI_HOST` / `VGI_PORT`.

### Run for the Arborea devcontainer

To make the API reachable from inside the Arborea devcontainer as
`http://host.docker.internal:8188`, bind to all host interfaces:

```powershell
cd E:\visualgpuinferance
.\start-server-devcontainer.ps1
```

For automatic start after login, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install-autostart.ps1
```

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
  "steps": 30,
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
  "duration": 8,
  "model": null,
  "name": "optional-output-name",
  "seed": null,
  "return_base64": false
}
```

Returns JSON with `path` (saved WAV on the host), `model`, `duration`, `sample_rate`, and optionally `audio_base64`.

## Models (defaults)

| Kind  | Default model | Notes |
|-------|---------------|-------|
| image | `stabilityai/stable-diffusion-xl-base-1.0` | SDXL base, fp16, fits 12GB. Good for portraits/graphics. |
| audio | `facebook/musicgen-small` | Text-to-music/SFX, light on VRAM. |

Override via environment variables:

- `VGI_IMAGE_MODEL` — HF model id for images
- `VGI_IMAGE_VARIANT` — HF weight variant for images (default `fp16`; set to empty to use full-precision weights)
- `VGI_IMAGE_CPU_OFFLOAD` — default `0`; weights stream directly to GPU. CPU offload is unstable on Windows and can crash during VAE decode.
- `VGI_AUDIO_MODEL` — HF model id for audio
- `VGI_KEEP_ONE_LOADED` — default `0`; keep both default fp16 pipelines resident. Pipeline reloads are unstable on Windows; set to `1` only with larger models.
- `VGI_HF_HOME` — model cache (default: `E:\visualgpuinferance\models`)
- `VGI_DEVICE` — `cuda` (default) or `cpu`
- `VGI_HOST` / `VGI_PORT` — bind address (default `127.0.0.1:8188`)

Container clients also use:

- `VGI_API_BASE` — shared base URL (`http://host.docker.internal:8188`)
- `VGI_IMAGE_URL` — image endpoint (falls back to legacy `VGI_API_URL`)
- `VGI_AUDIO_URL` — audio endpoint

## Arborea portrait workflow

The Arborea repo (`https://github.com/nmwael/arborea`) has 40 companion characters with portrait briefs in
`docs/lore/characters/**/<slug>.md` and a style template in `docs/assets/ai-portraits.md`.

Example (from this machine, with the server running):

```powershell
cd E:\visualgpuinferance
.\.venv\Scripts\Activate.ps1
python scripts\generate_portrait.py --name brannoc-tull --prompt "Painterly dark-fantasy RPG companion portrait bust, broad weathered tide-gauge keeper, short wind-flattened hair, salt-bleached eyebrows, heavy sea coat, brass tide-needle pinned at the throat, three-quarter view listening off-frame, sea-fog dark background, dramatic chiaroscuro upper-left light, rich saturated 256-colour palette, highly detailed face, original character design, no text, no watermark"
```

This saves a 1024x1024 (or configured) source image to `outputs/images/`. Downscale/quantize for the game with ImageMagick:

```powershell
magick outputs\images\brannoc-tull.png -resize 256x256 -colors 256 outputs\images\brannoc-tull-256.png
```

## Notes

- First run downloads models (several GB). They are cached under `models/`.
- RTX 5070 is sm_120 (Blackwell); use a CUDA 12.8 PyTorch build.
- The server loads models lazily on first request to keep idle VRAM low.
- This is a local-only dev server (binds to 127.0.0.1). Do not expose it publicly without auth.
