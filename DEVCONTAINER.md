# Using the GPU API from the Arborea devcontainer

The GPU API runs on the Windows host at `E:\arborea-gpu` and listens on
port `8188`. From a Docker/Podman devcontainer, reach it via
`host.docker.internal`.

## One-time host setup

Run `.\vgi.ps1 setup` once and `.\vgi.ps1 start` (see `README.md`). It starts the API with
`VGI_HOST=0.0.0.0` and `VGI_ALLOW_NONLOCAL=1` so the container can connect, and `.\vgi.ps1 status` tells you if the
running server is stale. On Windows, allow inbound TCP 8188 for the Docker NAT
adapter if the firewall prompts.

## Devcontainer setup

Add this to `.devcontainer/devcontainer.json`:

```json
"containerEnv": {
  "VGI_API_BASE": "http://host.docker.internal:8188",
  "VGI_IMAGE_URL": "http://host.docker.internal:8188/v1/images/generate",
  "VGI_AUDIO_URL": "http://host.docker.internal:8188/v1/audio/generate",
  "VGI_API_URL": "http://host.docker.internal:8188/v1/images/generate"
}
```

The local Arborea checkout at `D:\dev\Arborea` is already configured with these
variables, plus an OpenCode skill at
`.opencode/skills/gpu-inference/SKILL.md`.

## Verify

From inside the devcontainer:

```bash
curl -s http://host.docker.internal:8188/health | python3 -m json.tool
```

## Generate a portrait or texture

The client builds the prompt and sends its own palette; the server only renders and post-processes.

```bash
cd /workspaces/arborea
python3 /path/to/arborea-gpu/scripts/generate_graphics.py portrait \
  --prompt-file /tmp/brannoc-tull.txt \
  --palette-gpl art/palette/arborea.gpl --size 64 --dither fs --strength 0.35 \
  --count 4 --name brannoc-tull --master --out-dir art/generated/portraits
```

`generate_graphics.py` only needs the Python standard library, so it can be copied into the
container. Set `VGI_API_BASE=http://host.docker.internal:8188`. See `GRAPHICS-ENDPOINTS.md` for the
full request format, including textures and style references.

## Generate audio

```bash
curl -sS -X POST http://host.docker.internal:8188/v1/audio/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"dark ambient coastal dungeon drone, low bell, distant tide, loopable","duration":10,"name":"saltwatch-ambience"}' \
  | python3 -m json.tool
```

The response contains a Windows host path. Add `"return_base64": true` and
decode `audio_base64` if you need the file inside the container.
