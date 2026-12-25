# Graphics endpoints — design

Status: implemented (2026-12-22). See "As built" at the end for where the build differs from this design.

## Scope rule

This project is a **graphics service**. It ships HTTP endpoints that turn a request into images, and nothing else.

| Lives here (VGI) | Lives in the client (Arborea) |
| --- | --- |
| Models, VRAM management, generation | Prompts, style templates, character briefs |
| Seamless tiling, structure guides, style references | The master palette (`art/palette/arborea.gpl`) |
| Downscale, palette quantization, dithering | Which outputs ship, the provenance registry, originality review |
| Generic structure templates (bricks, flagstones, planks) | Reference images and their licences (CC0 / public domain) |
| A recipe record for each output, so it can be reproduced | Atlas packing, `public/` layout, game sizes |

The server never fetches references from the internet and never stores game-specific presets. Every request carries what it needs: prompt, palette, references and target size. That keeps it stateless, and Arborea's git history alone is enough to reproduce any asset.

## Stack decision

**Stay on diffusers + SDXL. Do not add ComfyUI to the service.**

- The SDXL pipeline already runs reliably on this RTX 5070 under Windows. Commits `7ce4977` and `b7e2da5` were spent getting there. ComfyUI would be a second process competing for the same 12 GB of VRAM.
- ComfyUI's API takes node-graph JSON. Clients would end up coupled to the node graph instead of a small, stable contract.
- Everything the pipeline needs exists in diffusers: circular padding (patching conv modules), IP-Adapter with style-only block scales (the InstantStyle pattern), SDXL T2I-Adapter, and seeded generators.
- ComfyUI is still fine as an offline sandbox for exploring prompts. Stop the VGI server while it runs.

| Component | Choice | VRAM (fp16) | Why |
| --- | --- | --- | --- |
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` (already the default) | ~7 GB | Best painterly quality per GB; licence (OpenRAIL++) allows output use |
| Seamless | Circular padding on UNet + VAE + adapter `Conv2d`, per request | 0 | No LoRA needed; toggled off for portraits |
| Style lock | IP-Adapter `h94/IP-Adapter` `sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors`, style-only block scale | ~1.4 GB | ViT-H encoder, not ViT-bigG (~3.6 GB), to stay within 12 GB |
| Structure | T2I-Adapter `TencentARC/t2i-adapter-canny-sdxl-1.0` | ~0.2 GB | Lines up mortar and plank grids; ~10× smaller than an SDXL ControlNet |
| Post-process | numpy + Pillow (CPU) | 0 | Wrap-aware downscale, OKLab palette match, Bayer or Floyd–Steinberg dithering |

Deliberately left out:

- **Pixel Art XL / pixel LoRAs.** The target look is painted VGA, not a pixel grid. The palette and downscale steps already supply the retro quantization.
- **SD 1.5.** No longer needed for speed. SDXL at 1024² takes about 10 s on this GPU.
- **FLUX.** Optional later, as a separate `model` value. Use only `schnell` (Apache-2.0); `dev` weights are non-commercial. It needs a GGUF/quantized load and `VGI_KEEP_ONE_LOADED=1`.
- **PBR maps (DeepBump etc.).** Arborea is a Canvas 2D raycaster that has no use for normal or roughness maps. Revisit if the renderer ever gains lighting.

Adapters load lazily on first use and stay resident. Worst case is SDXL + IP-Adapter + T2I-Adapter + MusicGen-small, about 10–11 GB including 1024² activations. If that proves tight, set `VGI_KEEP_ONE_LOADED=1`.

## Endpoints

Machine-readable contract: `GET /openapi.json` (and `/docs`) on the running server, committed as `docs/openapi.json`.
Regenerate it with `python scripts/export_openapi.py` after changing a model; `tests/test_openapi.py` fails while it is stale.
Consumers copy it (Arborea: `docs/assets/vgi-openapi.json`).


`POST /v1/images/generate` stays as it is, for backward compatibility with the existing Arborea scripts.

### Shared request blocks

```jsonc
"post": {                       // optional; omit to get only the master image
  "size": [64, 64],             // final width, height
  "resample": "box",            // box (painterly; default) | lanczos | nearest (crisp)
  "palette": ["#0e0d0c", "..."],// hex list, OR
  "palette_gpl": "GIMP Palette\n...", // raw .gpl text (Arborea sends arborea.gpl as-is)
  "dither": "none",             // none | bayer4 | bayer8 | fs
  "dither_strength": 0.5,       // 0..1: bayer amplitude, or fraction of fs error diffused
  "alpha": "keep"               // keep | opaque
},
"style": {                      // optional IP-Adapter style lock
  "references": [               // 1-3 images, client-owned
    {
      "image_base64": "<png>",
      "license": "public-domain",   // required: cc0 | public-domain | own | cc-by
      "source_url": "https://...",  // required unless license = own
      "author": "Gustave Doré",     // required for cc-by
      "title": "string|null",
      "weight": 1.0                 // relative weight among the references
    }
  ],
  "scale": 0.6,                 // 0..1
  "mode": "style"               // style (InstantStyle blocks only) | full
}
```

#### Reference images and licences

The server accepts references; it never finds or downloads them. Its job is to make their origin traceable:

- **Licence gate.** Each reference must declare one of `cc0`, `public-domain`, `own` (an earlier output of this service, or the client's own art) or `cc-by`. Anything else, or a missing field, returns 422. The server can't verify the claim; the gate exists so nobody can pass a reference without stating its origin.
- **Recorded in the recipe.** Each reference's sha256, licence, `source_url`, author and title go into `recipe.json`. For `cc-by`, the response also carries a ready-made `attributions` list the client must ship with the asset.
- **Cache by hash.** Image embeddings are cached in memory by sha256, so sending the same 1–3 references on every call of a batch costs almost nothing after the first.
- **Prepared server-side.** Each reference is centre-cropped to a square and resized to the encoder's 224² input. Small pixel tiles (for example 32×32 CC0 tiles) are first enlarged with nearest-neighbour, so the encoder sees crisp texels instead of blur.

The server stays stateless. There's no reference library or upload endpoint; the client keeps its reference folder and licence manifest in its own repo.

Guidance for consumers (README material, not server logic):

| Source | Licence status | Good for |
| --- | --- | --- |
| The Met Open Access, Rijksmuseum, National Gallery of Art (US), Art Institute of Chicago, Smithsonian Open Access | Marked CC0 per object; use only objects flagged as such | Painterly brushwork and earthy palettes: crop rock, bark, foliage or masonry from old-master and 19th-century landscape paintings |
| Wikimedia Commons | Varies per file; use only `PD-old-*`, `PD-US-expired` or CC0 tags | Doré (d. 1883) and Rackham (d. 1939) illustrations; check each file page |
| OpenGameArt.org, itch.io | Per asset; filter to CC0 and read each page | Game-texture "read" and tile scale |
| Dungeon Crawl Stone Soup tiles | The tile set is released as CC0 | Dungeon subject matter, though as pixel art |
| Poly Haven, ambientCG | CC0 | Photographic materials; better as structure guides than as style references |
| Amiga PD-disk crawlers (e.g. *Black Dawn*) | Often freeware rather than public domain; verify before use | Period look; skip unless the licence is confirmed |

What works best with IP-Adapter style mode:

- **Crop to a flat patch of material.** A whole painting leaks its horizon, perspective and lighting into a wall texture. The negative prompt fights that, but cropping fixes it at the source.
- **Engravings pull towards monochrome hatching.** Doré works well as a lighting and mood reference for portraits, but gives grey, hatched walls. Use colour paintings for textures.
- **Use public-domain references once, then switch to your own.** Generate with public-domain references, choose a golden output, then use that output (`own`) as the reference for the whole set. A single reference produced by this same pipeline gives more consistency than mixing 3 paintings, and the recipe chain still records the public-domain origin.

### `POST /v1/textures/generate`

```jsonc
{
  "prompt": "string",                 // client-built, e.g. the template plus [SUBJECT]
  "negative_prompt": "string|null",   // server default for textures, see below
  "tileable": true,                   // circular padding (+ wrap-aware downscale)
  "structure": {                      // optional
    "template": "bricks",             // bricks | flagstones | planks | none
    "rows": 6, "cols": 4,             // template parameters (generic geometry only)
    "jitter": 0.15,
    "template_base64": null,          // OR a client-supplied black/white guide (should tile)
    "strength": 0.5                   // adapter_conditioning_scale
  },
  "style": { ... },
  "post": { ... },
  "width": 1024, "height": 1024,      // master resolution (SDXL native)
  "steps": 45, "guidance_scale": 6.0,
  "seed": 1234,                       // variant i uses seed + i
  "count": 4,                         // 1-8 variants per call
  "name": "saltwatch-wall-stone",
  "return_base64": true,
  "return_master": false,             // master is always saved on the host
  "seam_preview": false               // 2x2 tiled preview of the final image
}
```

Default texture negative prompt (server-side and generic, because it describes texture-ness, not a particular game): `perspective, vanishing point, horizon, hallway, corridor, room, floor and wall, cast shadow, harsh sunlight, vignette, border, frame, text, watermark, signature, people, character`.

### `POST /v1/portraits/generate`

```jsonc
{
  "prompt": "string",                 // Arborea's style template plus the character brief
  "negative_prompt": "string|null",
  "style": { ... },                   // e.g. the approved Wayfarer master as the reference
  "crop": "bust",                     // bust (square around the upper third) | none
  "single_subject": true,             // one figure per image (see below)
  "post": { "size": [64, 64], "palette_gpl": "...", "dither": "fs" },
  "width": 896, "height": 1152,       // SDXL-native 3:4 bucket (better than 768x1024)
  "steps": 45, "guidance_scale": 6.5,
  "seed": 77, "count": 4,
  "name": "brannoc-tull",
  "return_base64": true, "return_master": true
}
```

`single_subject` (default true) guards against character sheets. Long briefs with pose, silhouette and palette bullets read to SDXL like a model sheet, and it paints several views of the character on one canvas. The guard prefixes the prompt with `solo, single character, one person, single portrait, ` and puts `character sheet, model sheet, turnaround, multiple views, collage, grid, two people, multiple heads, …` in front of the negative prompt. It applies whatever `negative_prompt` the client sends, including `""`. The recipe records both `prompt_used` and `negative_prompt_used`. Send `false` for deliberate group shots.

`crop: bust` is a fixed geometric crop: a square of full width, anchored 8% from the top. It needs no face detector. Clients that want a different crop send `none` and do it themselves, or call `/v1/images/postprocess`.

### Outdoor areas (2026-12-23)

An open-air area is built from four kinds of asset, the way grid-based first-person games of the era did it:

| Part | Request |
|---|---|
| Sky panorama above the horizon | `textures/generate`, `tiling: "x"`, e.g. `width 1536, height 512, post.size [384, 128]` |
| Ground (grass, dirt, sand) | `textures/generate`, default `tiling: "both"` |
| Map edges (forest, hedge, cliff, palisade) as opaque wall faces | `textures/generate`, `tiling: "x"` |
| Trees, bushes, rocks standing in the open | `sprites/generate`, `kind: "object"` |

- **`tiling`** (`both` | `x` | `none`; default follows the old `tileable`): `x` wraps left/right only. The UNet,
  VAE and adapter convolutions get circular padding horizontally and zero padding vertically (a per-request
  forward override, restored afterwards). Downscale, crisp, bevel, ramp and cleanup wrap only on the wrapped
  axis, only that axis needs a whole downscale factor, and `seam_preview` is 2x1. `x` and `none` use the band
  negative prompt (`people, character, creature, text, …, frame, border, vignette`), which allows a horizon.
- **No see-through walls.** A transparent-sky forest edge was tried (cut-out of a treeline against the sky) and
  dropped: SDXL paints a whole landscape (meadow, distant trees, clouds) instead of a treeline on a plain sky,
  "white sky" turns the trees into birches, and neither rembg nor sky keying gave a clean edge. Opaque forest
  walls at the map edge plus object billboards in the open give the open look instead.
- **`kind: "object"`** sprites put the subject first after `game asset, single isolated object,` and end with
  `the entire object in frame with white space around it, centered, isolated on a pure white background,
  nothing behind it`, with a short scene negative (`interior of a forest, background trees, scenery behind,
  …`). The figure-style long prefix left oaks inside a woodland scene. Objects render square (1024x1024) unless
  `width`/`height` are sent. Their cut-out adds the white key to rembg's mask (rembg drops airy foliage, which
  left oaks as bare trunks), leaves enclosed white gaps to rembg, and strips pale anti-aliased pixels from the
  outline. Wide crowns still often reach the frame edge; the edge warning flags them, so ask for `count` 3-4.

### `POST /v1/sprites/generate`

**Kinds.** `humanoid` (people and humanoid monsters) asks for a bare face with glowing eyes, visible hands with
fingers, arms away from the body, front view and a rim light, and bans hoods, hidden hands and side/back views.
`creature` (animals, crabs, non-humanoid monsters) asks for a visible head and bright eyes, separate limbs and a
readable silhouette. `figure` keeps the plain framing (full body on white). `object` is trees, rocks and props.
`humanoid`/`creature` also brighten the cut-out by `lift` (gamma, default 0.75; set `lift` to override): dark
figures lose their face and hands at 96 px.
Both also ask for cel shading with bold dark outlines and flat colours, and sprites default to **no dither** and a
1 px margin: painterly texture and dither turn into mush on a 96 px figure (measured on drowned and tide-husk).

**`framing: "upper"`** (humanoid/creature): a waist-up portrait with the face a quarter of the frame height, and
"large bright glowing eyes with clear pupils, expressive face" in the prompt. At 96 px a full-body head is ~12 px wide
and eyes and expression vanish; `upper` makes them readable. Measured: it comes out as head-and-shoulders (hands and
arms mostly drop out) and the cut-out may run off the bottom without a warning. `crisp` stays on (off is softer).

**Prompt order (humanoid/creature):** the brief comes first and the framing words follow it. CLIP encodes 75 tokens
per chunk and weighs early tokens most; with the ~100-token framing in front, the brief fell into the second chunk and
was largely ignored (on one seed a drowned wretch with a hook came back as a glowing woman, a cyborg or a hooded
close-up). Subject-first follows the brief on most seeds; some seeds still drift (a cyborg appeared on one seed
whatever the framing wording), so render several candidates (`count`) and pick.

```jsonc
{
  "prompt": "string",                 // the creature brief; framing words are added by the server
  "negative_prompt": "string|null",   // added after the sprite negative, never replacing it
  "post": { "size": [216, 216], "palette_gpl": "...", "outline": "#0e0d0c" },
  "width": 832, "height": 1216,       // SDXL-native render (min 640); never ask SDXL for the sprite size
  "anchor": "bottom",                 // bottom = feet on the frame floor | center
  "margin": 2,                        // free pixels around the figure at final size
  "single_subject": true,
  "kind": "figure",                   // figure (creatures, people) | object (trees, bushes, rocks, props)
  "animation": { "idle": 2, "attack": 3, "hurt": 1 },  // optional frames derived from the figure
  "flash": "#d1543c",                 // hurt flash colour
  "steps": 45, "guidance_scale": 7.0, "seed": 21, "count": 4, "name": "saltwatch-drowned"
}
```

A figure cut out of its background and fitted into a transparent `post.size` frame. The pipeline:

1. The prompt is prefixed with `full body, entire figure in frame with space around it, centered, isolated on a plain white background, no ground, no shadow`, then the single-subject guard (see portraits). The sprite negative (`background scenery, floor, ground, cast shadow, pedestal, base, platform, cropped, cut off, …`) always applies.
2. SDXL renders at 832x1216. SDXL breaks down far below ~1024x1024: a 256x384 request comes back as repeated, oversaturated fragments. That is what broke the first Saltwatch mob sprites, and `/v1/images/generate` now warns about it.
3. The background is removed with rembg (`VGI_CUTOUT_MODEL`, default `isnet-general-use`, MIT licence, ONNX on CPU, about 1 s, stored under `models/rembg`). SDXL can't paint a truly flat background (it adds gradients, vignettes and a glow behind the figure), so colour keying was tried and dropped. Specks smaller than 2% of the figure are removed.
4. The figure is trimmed, scaled to fill the frame minus `margin`, and anchored. The standard post then applies, plus `SPRITE_POST`: `crisp true`, `alpha binary`.

If a cut-out reaches the image edge, the response warns with the variant and seed. That usually means SDXL painted a backdrop shape (an orb, a panel) that the cut-out kept. In a test of 8 Saltwatch mobs, it flagged exactly the 2 bad variants. Ask for `count` 2-4 and pick.

**Animation (2026-12-23).** A second seed is a different creature, so frames are derived from the one cut-out,
the way many first-person dungeon games of the era animated monsters. `"animation": {"idle": 2, "attack": 3,
"hurt": 1}` returns those frames per variant, in request order, as `frames` (`idle0, idle1, attack0, …`, each
also written as `<stem>-<i>.<name>.png`) and a side-by-side `sheet_path`. Idle (2-4 frames) sways the top of the
figure by 1 final pixel (a shear that grows toward the top, feet planted) and breathes (1 px taller). Attack
(2-3) lunges toward the viewer: it scales up to 1.22x from the feet with a lean. Hurt (1-2) recoils and mixes
toward `flash` (#rrggbb, default white; send a palette red). The warp runs on the full-size cut-out with nearest
sampling, so alpha stays hard. All frames share one crop (the box holding every pose), one fit and the call's
palette, so nothing jitters between frames. With attack frames the resting figure is smaller, to leave room for
the lunge; ask for idle alone to keep full size. Image-to-image frames with new poses (claws raised) are a
possible later step; SDXL drifts the creature's look between them.

### `POST /v1/items/generate`

Weapons, shields, armour, helmets, consumables, keys, scrolls and spell icons: one item cut out of a white
background (same cut-out as object sprites) and centred in a transparent frame, default `post.size` 216 (use 32 or
48 for inventory icons). `slot` steers framing: weapons and tools lie diagonally, tip up and right. Rendered at
1024². Prompt the item only ("a steel longsword with a brass crossguard"); the server adds the icon framing and a
negative against hands, stands and sets. Warns when the cut-out reaches the image edge. `--outline` is
recommended. Known limit: `slot: spell` emblems often keep a white backing; use an effect for a spell's visual.

### `POST /v1/effects/generate`

Attack, spell and impact effects. SDXL paints the glow on pure black, brightness becomes alpha (colour kept at full
brightness, like an additive layer), and one image becomes `frames` frames (1-6, named `fx0`...) with a `motion`:
`grow` (swells and dissolves: impacts, bursts), `wipe` (revealed left to right: slashes) or `rise` (drifts up:
fire, heal). Frames share one canvas, fit and palette; the sheet is written next to them. Default `post.size` 96;
use 48-64. Warns when the effect reaches the image edge (background not black). Pick variants: some come out as
repeated patterns or keep a white mass.

### `POST /v1/images/postprocess` (CPU only, no GPU lock)

```jsonc
{ "image_base64": "<png>", "tileable": false, "crop": "none", "post": { ... } }
```

Use it to re-quantize existing art without regenerating it. For example, the 40 shipped `public/portraits/*.png` currently use about 340 colours each and are not on the 32-colour master palette. Re-running their masters through this endpoint brings them into line. Palette and dither tweaks also get fast iteration this way.

### Response (all three)

```jsonc
{
  "ok": true,
  "variants": [
    {
      "seed": 1234,
      "path": "E:\\arborea-gpu\\outputs\\textures\\saltwatch-wall-stone-0.png",
      "master_path": "...-0.master.png",
      "image_base64": "<final png>",
      "master_base64": null,
      "seam_preview_base64": null,
      "colors_used": 27
    }
  ],
  "recipe": { /* the full normalized request minus base64 blobs, plus model ids,
                 adapter ids, diffusers/torch versions, sha256 of each reference */ },
  "seconds": 41.2
}
```

The recipe is also written next to each output as `<name>.recipe.json`. Clients commit it to their provenance registry. The same recipe, GPU and driver give the same image.

## Pipeline internals

```
request
  ├─ (structure) template → canny-ish edge map, generated tileable at master res
  ├─ (style)     references → IP-Adapter image embeds (cached by sha256)
  ├─ with circular_padding(unet, vae, adapter) if tileable:
  │     SDXL (+ T2I-Adapter) (+ IP-Adapter) → master 1024², per seed
  ├─ crop (portraits)
  ├─ downscale: if tileable → tile 3×3, resize ×(1/scale) with BOX, crop centre
  │             (no seam created by edge clamping); else plain resize
  ├─ quantize: nearest palette colour in OKLab (perceptual, not RGB distance)
  │             + optional Bayer threshold offset or Floyd–Steinberg (error scaled by
  │             dither_strength; wraps left/right when tileable — vertical wrap is not
  │             possible with one-pass diffusion, so prefer bayer for tiles)
  └─ save final + master + recipe; encode base64
```

Implementation notes:

- `circular_padding()` is a context manager. It sets `padding_mode="circular"` on every `nn.Conv2d` with nonzero padding and restores the originals on exit, inside the existing `_generation_lock`. A portrait request can never inherit tiling.
- Pipeline swapping: build the IP-Adapter and T2I variants from the loaded base pipeline's components (`StableDiffusionXLAdapterPipeline(**base.components, adapter=...)`) so the UNet is not loaded twice.
- Bayer dithering works by adding `(bayer[y%n][x%n] - 0.5) * strength * step` in OKLab before the nearest-colour lookup. When tileable, the 64×64 size is a multiple of the matrix, so the dither tiles too.
- Validation: the palette must have 2–256 entries; `post.size` must be ≤ the master and its width must divide the master width when `tileable` (keeps texel scale uniform).

## Code layout

```
server/
  api.py                 # + 3 routes; existing route untouched
  models.py              # + lazy get_ip_adapter(), get_t2i_adapter()
  graphics/
    __init__.py
    palette.py           # parse hex/.gpl, OKLab, quantize, bayer, fs
    resample.py          # wrap-aware downscale, bust crop
    tiling.py            # circular_padding() context manager, seam_preview()
    templates.py         # bricks / flagstones / planks edge maps (tileable)
    recipe.py            # normalized request + versions + hashes
tests/
  test_palette.py        # CPU-only: quantize hits only palette colours, gpl parse
  test_resample.py       # wrap downscale of a tileable image stays tileable
  test_templates.py      # templates wrap at edges
```

New dependency: `numpy`, which already comes with torch, so nothing changes in practice.

## Rollout

All five steps are implemented: post-process core, seamless textures, structure guides, style lock, and
the portrait endpoint. `scripts/gpu_smoke.py` exercises them end to end on the GPU.

## Example client flow: a first texture set

How a client is expected to use the API. The client owns every step outside the HTTP calls.

1. Build a fixed prompt template, e.g. `flat front-on orthographic seamless game texture, even diffuse ambient lighting, no cast shadows, [SUBJECT], weathered hand-painted early-1990s VGA CRPG dungeon art, earthy muted colours`.
2. Call `textures/generate` with `count: 8`, `structure.template: bricks` and the client palette at `size: [64,64]`. Pick one variant, and send its master as a `style.references` entry with `license: own` on every later call.
3. Generate the set with the same structure parameters and style reference, so the modular variants line up: wall A, wall B (same `bricks` params), floor (`flagstones`), ceiling (`planks`), and a door (`tileable: false`, `planks`).
4. Keep each final, its master and its `recipe.json`, so any asset can be reproduced later.

## As built

Differences from the design above, and what was learned while building it:

- **Shared runner.** Every image endpoint, including the original `/v1/images/generate`, goes through
  `server/graphics/runner.py`. Once the IP-Adapter is loaded, the UNet requires image embeds on every
  call, so requests without a style pass cached neutral embeds at scale 0.
- **Long prompts.** SDXL prompts are encoded in 75-token chunks (up to 4, i.e. 300 tokens) by both
  text encoders and concatenated, instead of being silently cut at 77 tokens. Beyond 300 tokens the
  response carries a warning. Responses report `prompt_tokens` and `prompt_chunks` in the recipe.
- **fp16-safe VAE.** The stock SDXL VAE is upcast to fp32 for every decode. A full 1024^2 decode (needed
  for seamless tiles, because VAE tiling breaks the wrap) then peaked at 11.7 GB of 12. The loader swaps
  in `madebyollin/sdxl-vae-fp16-fix` (`VGI_SDXL_VAE`, `none` to disable).
- **No attention slicing.** PyTorch SDPA is already memory-efficient. Slicing also broke
  `load_ip_adapter` (it re-instantiates `SlicedAttnProcessor` without arguments) and would make seeded
  output differ before and after the adapter loads.
- **IP-Adapter encoder.** The ViT-H image encoder is registered by the server, streamed to VRAM in fp16.
  diffusers' own path materializes it in fp32 in CPU RAM first, which exceeded the Windows commit limit
  with SDXL loaded.
- **Floyd-Steinberg** is a per-pixel Python loop. `dither_strength` scales the diffused error, and the
  final image is capped at 512x512 (422 above that); use Bayer for larger images. It wraps left/right
  when tileable; vertical wrap isn't possible in one pass.
- **Templates.** `bricks` rounds `rows` up to an even number so the running bond wraps vertically.
  `template_seed` makes jittered layouts reproducible.
- **Defaults.** `count` defaults to 1, `return_base64` to true, `return_master` to false. Default negative
  prompts are generic per endpoint (texture-ness, portrait framing) and can be replaced, or disabled with
  `""`.
- **Low-VRAM mode** (`VGI_LOW_VRAM=1`, the supervisor's default). Text encoders and the image encoder
  live in RAM and visit the GPU only while encoding, so they never share VRAM with denoising. Encoding
  on the CPU instead would cost ~13 s per prompt. With a game holding ~4.4 GB of VRAM, the server ran
  the whole smoke test at 640x832 / 768x768: 5.1 GB allocated after a request, 6.1 s for a 768x768,
  12-step image. The IP-Adapter image encoder is converted once to an fp16 copy under
  `models/vgi-derived/` (1.3 GB instead of 2.5 GB to map at load).
- **Seam check.** `gpu_smoke.py` compares the colour jump across the wrap seam with the largest interior
  neighbour jump (worst axis, pass at 1.0 or below). A structure guide can put a mortar line right on the
  edge, so comparing with the mean, or at 1024 px even the 98th percentile, flagged correct tiles. Measured
  at 1024 px: correct tiles 0.59–0.77, tiling switched off 1.53–2.19.
- **Supervisor.** `vgi.ps1 start` runs the server under a watchdog that restarts it after a crash; the
  Startup entry (`vgi.ps1 autostart on`) runs it at login.
- **Retro (AGA-era) palette tools.** `post.palette_auto` (one k-means palette in OKLab per call, shared
  by all variants, with any client palette locked in), `post.cleanup` (isolated-pixel removal that keeps
  checkerboard dither), `post.channel_bits` (4 = 12-bit OCS/ECS), and `POST /v1/palettes/extract`
  (`images_base64`, `colors`, optional locked `palette`/`palette_gpl`, `channel_bits`, `working_size`;
  returns `colors` hex and `gpl`). Responses carry the `palette` used. Measured on four portraits: a
  128-colour palette built from them with Arborea's 32 locked removed the red skin smears that the
  32-colour palette caused, at 61-84 colours used per 64x64 portrait.
- **Standard post (decided 2026-12-22): AGA 128 shared, 216x216.** Both generate endpoints merge the
  request's `post` field by field over `STANDARD_POST` in `server/graphics/schemas.py`:
  `size [216, 216]`, `palette_auto 128`, `dither bayer4`, `dither_strength 0.25`, `cleanup true`. `null`
  switches a field off. If no palette is left, the dither/cleanup standards drop out instead of failing.
  Omit `width`/`height` and the texture master is `post.size` times the whole factor nearest 1080 px (216 -> 1080x1080,
  64 -> 1088x1088, 384x128 -> 1152x384), because a seamless tile only shrinks by whole factors.
- **Crisp, bevel, outline (2026-12-23).** A 10x box downscale turned wall masters into grey mush: cracks
  finer than one final pixel became noise and block edges went soft. `post.crisp` downscales to 2x the
  final size, runs a 5 px median there (detail under ~1 final pixel goes), downscales, then restores local
  contrast (unsharp 4 px / 80%) and edges (unsharp 1 px / 60%). `post.bevel` (0-3) adds a light-from-upper-
  left rim from a lightly blurred lightness map, the raised-block look of hand-pixelled walls. All of it
  wraps for tiles. `post.outline` (#rrggbb) draws a 1 px 4-neighbourhood outline around opaque pixels after
  quantizing; pick a palette colour.
- **Ramps (2026-12-23).** Crisp and bevel still left walls looking like a filtered photo: about 98 near-
  identical greys and invisible dither. AGA-era walls drew each material from one ramp, a few shades of one
  hue family, with visible ordered dither between the steps. `post.ramp: N` does that. The image's hues are
  grouped (`post.ramp_hues` 1-3; omitted = 1, or 2 when two groups lie at least 0.05 apart in OKLab a/b and
  the smaller holds 15% of pixels, e.g. water against sand, cloud against sky). Each group gets one hue
  anchor, the palette colour nearest its mean hue near its median lightness, and up to N shades of that
  family spanning its lightness. Every pixel is quantized within its group's ramp only. Without that, a
  neutral grey flips between equally close blue slate and brown umber and gives a camouflage mottle. Ramps
  come from the client's `palette`/`palette_gpl` when given (the game palette), else from the auto palette.
  On the six Saltwatch textures this gives 5-8 colours each: slate walls, warm stone floors, teal water
  over sand. Subtle two-tone floors (groups ~0.03 apart) stay one ramp: split, they came out as patches
  that don't follow the stones. Send `ramp_hues: 2` to force a split.
- **Endpoint standards** merged over `STANDARD_POST`: textures `TEXTURE_POST` = `crisp true, bevel 0.8,
  ramp 8, dither_strength 0.6`; sprites `SPRITE_POST` = `crisp true, alpha binary`; portraits
  unchanged (median would smear faces). Send `null` to switch one off.
  `/v1/images/postprocess` keeps no standard: it does exactly what it is told.
