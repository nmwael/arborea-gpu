"""Request/response models shared by the graphics endpoints."""
from __future__ import annotations

from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, Field, model_validator

MAX_SIDE = 4096


class PostOptions(BaseModel):
    size: Optional[tuple[int, int]] = Field(default=None, description="Final [width, height].")
    resample: Literal["box", "lanczos", "nearest"] = "box"
    palette: Optional[list[str]] = Field(default=None, description="#rrggbb colours.")
    palette_gpl: Optional[str] = Field(default=None, description="Raw GIMP .gpl text.")
    dither: Literal["none", "bayer4", "bayer8", "fs"] = "none"
    dither_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    alpha: Literal["keep", "opaque", "binary"] = "keep"
    palette_auto: Optional[int] = Field(
        default=None, ge=2, le=256,
        description="Build an N-colour palette from the images of this call (shared by all variants). "
                    "A palette/palette_gpl given too is kept as locked colours.",
    )
    channel_bits: Literal[8, 4] = Field(default=8, description="8 = 24-bit (AGA), 4 = 12-bit (OCS/ECS).")
    cleanup: bool = Field(default=False, description="Replace isolated stray pixels; keeps checkerboard dither.")
    crisp: bool = Field(
        default=False,
        description="Simplify detail finer than a final pixel before downscaling, then restore edge and "
                    "local contrast: a big render reads as hand-pixelled art instead of a shrunken photo.",
    )
    ramp: Optional[int] = Field(
        default=None, ge=2, le=32,
        description="Quantize each material to at most N same-hue shades (a ramp) from the palette, taken "
                    "from palette/palette_gpl when given, else from the auto palette. Off = nearest colour.",
    )
    ramp_hues: Optional[int] = Field(
        default=None, ge=1, le=3, description="Hue groups (materials) for ramp; omit to let the image decide (1-2).",
    )
    bevel: float = Field(default=0.0, ge=0.0, le=3.0, description="Light-from-upper-left rim on edges; 0 = off.")
    outline: Optional[str] = Field(
        default=None, description="#rrggbb 1 px outline around opaque pixels (sprites); pick a palette colour.",
    )

    @model_validator(mode="after")
    def _check(self) -> "PostOptions":
        if self.palette is not None and self.palette_gpl is not None:
            raise ValueError("give palette or palette_gpl, not both")
        if self.dither != "none" and self.palette is None and self.palette_gpl is None and not self.palette_auto:
            raise ValueError("dither needs a palette")
        if self.cleanup and self.palette is None and self.palette_gpl is None and not self.palette_auto:
            raise ValueError("cleanup needs a palette")
        if self.ramp and self.palette is None and self.palette_gpl is None and not self.palette_auto:
            raise ValueError("ramp needs a palette")
        if self.outline is not None:
            from .palette import parse_colour

            parse_colour(self.outline)
        if self.size is not None and not all(1 <= s <= MAX_SIDE for s in self.size):
            raise ValueError(f"size must be 1..{MAX_SIDE} per side")
        return self


License = Literal["cc0", "public-domain", "own", "cc-by"]


class StyleReference(BaseModel):
    image_base64: str = Field(..., min_length=1)
    license: License = Field(..., description="Declared licence; the server records it but cannot verify it.")
    source_url: Optional[str] = Field(default=None, description="Required unless license is 'own'.")
    author: Optional[str] = Field(default=None, description="Required for cc-by.")
    title: Optional[str] = None
    weight: float = Field(default=1.0, gt=0.0, le=10.0)

    @model_validator(mode="after")
    def _provenance(self) -> "StyleReference":
        if self.license != "own" and not self.source_url:
            raise ValueError(f"source_url is required for a {self.license} reference")
        if self.license == "cc-by" and not self.author:
            raise ValueError("author is required for a cc-by reference")
        return self


class StyleOptions(BaseModel):
    references: list[StyleReference] = Field(..., min_length=1, max_length=3)
    scale: float = Field(default=0.6, ge=0.0, le=1.0)
    mode: Literal["style", "full"] = "style"


class StructureOptions(BaseModel):
    template: Literal["bricks", "flagstones", "planks", "none"] = "none"
    rows: int = Field(default=6, ge=1, le=32)
    cols: int = Field(default=4, ge=1, le=32)
    jitter: float = Field(default=0.15, ge=0.0, le=0.5)
    template_seed: int = Field(default=0, ge=0)
    template_base64: Optional[str] = Field(default=None, description="Client edge map: white lines on black.")
    strength: float = Field(default=0.5, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _one_source(self) -> "StructureOptions":
        if self.template != "none" and self.template_base64:
            raise ValueError("give structure.template or structure.template_base64, not both")
        return self

    @property
    def active(self) -> bool:
        return self.template != "none" or bool(self.template_base64)


TEXTURE_NEGATIVE = (
    "perspective, vanishing point, horizon, hallway, corridor, room, floor and wall, cast shadow, "
    "harsh sunlight, vignette, border, frame, text, watermark, signature, people, character"
)
# Left/right-only tiles (sky panoramas, forest edges, cliffs) have a top and a
# bottom and may show a horizon, so they drop the flat-material terms.
BAND_NEGATIVE = (
    "people, character, creature, text, letters, numbers, watermark, signature, frame, border, "
    "vignette, blurry, lowres"
)
PORTRAIT_NEGATIVE = (
    "statue, sculpture, bust on pedestal, plinth, frame, border, inset, panel, text, letters, numbers, "
    "watermark, signature, blurry, deformed face, extra fingers, lowres"
)
# Single-subject guard for portraits. SDXL reads long character briefs (pose,
# silhouette, palette bullets) as a model sheet and paints several views of
# the character on one canvas. The guard applies whatever negative the client
# sends, including ''; switch it off with ``single_subject: false``.
SINGLE_SUBJECT_PREFIX = "solo, single character, one person, single portrait, "
SINGLE_SUBJECT_NEGATIVE = (
    "character sheet, model sheet, turnaround, reference sheet, concept sheet, multiple views, "
    "several views, multiple angles, collage, grid, comic panels, split screen, two people, group, "
    "crowd, duplicate, clones, multiple heads, multiple faces"
)


def single_subject(prompt: str, negative: Optional[str]) -> tuple[str, str]:
    """Prompt and negative with the single-subject guard applied. The prefix
    goes first so it lands in the first 75-token chunk, which also feeds
    SDXL's pooled embedding."""
    neg = SINGLE_SUBJECT_NEGATIVE if not negative else f"{SINGLE_SUBJECT_NEGATIVE}, {negative}"
    return SINGLE_SUBJECT_PREFIX + prompt, neg


# Standard look for generated graphics: AGA-era (up to 256 colours from 24 bits),
# here one 128-colour palette shared by all variants of a call, 216x216 final size,
# light ordered dither and stray-pixel cleanup. Merged field by field into the
# request's ``post``: send a field to override it, or ``null`` to switch it off.
# A client palette (palette/palette_gpl) is kept as locked colours inside the 128.
STANDARD_POST = {
    "size": [216, 216],
    "palette_auto": 128,
    "dither": "bayer4",
    "dither_strength": 0.25,
    "cleanup": True,
}
_NEEDS_PALETTE = ("dither", "dither_strength", "cleanup", "ramp")


# Per-endpoint additions to STANDARD_POST, merged the same way.
TEXTURE_POST = {"crisp": True, "bevel": 0.8, "ramp": 8, "dither_strength": 0.6}
# No dither on sprites: it reads as noise on a 96 px figure and blurs the face and hands.
SPRITE_POST = {"crisp": True, "alpha": "binary", "dither": "none"}


def merge_standard_post(given, extra: Optional[dict] = None) -> dict:
    given = dict(given or {})
    merged = {**STANDARD_POST, **(extra or {})}
    for k, v in given.items():
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    if not any(merged.get(k) for k in ("palette", "palette_gpl", "palette_auto")):
        # No palette left: drop the palette-only standards the client didn't ask for.
        for k in _NEEDS_PALETTE:
            if k not in given:
                merged.pop(k, None)
    return merged


class _GenerateBase(BaseModel):
    _endpoint_post: ClassVar[dict] = {}

    prompt: str = Field(..., min_length=1)
    negative_prompt: Optional[str] = Field(default=None, description="Omit for the endpoint default; '' for none.")
    style: Optional[StyleOptions] = None
    post: PostOptions = Field(
        default_factory=lambda: PostOptions(**STANDARD_POST),
        description="Merged over STANDARD_POST (AGA 128 shared, 216x216); null switches a field off.",
    )
    steps: int = Field(default=45, ge=1, le=80)
    seed: Optional[int] = Field(default=None, description="Variant i uses seed + i; omit for random.")
    count: int = Field(default=1, ge=1, le=8)
    model: Optional[str] = None
    name: Optional[str] = None
    return_base64: bool = True
    return_master: bool = False

    @model_validator(mode="before")
    @classmethod
    def _standard_post(cls, data):
        if isinstance(data, dict) and ("post" in data or cls._endpoint_post):
            data = {**data, "post": merge_standard_post(data.get("post"), cls._endpoint_post)}
        return data

    @model_validator(mode="after")
    def _dims(self) -> "_GenerateBase":
        for d in ("width", "height"):
            v = getattr(self, d)
            if v % 8:
                raise ValueError(f"{d} must be a multiple of 8")
        return self


def _master_for(sw: int, sh: int, target: int = 1080) -> tuple[int, int]:
    """Master (w, h) = (sw, sh) x one whole factor k, k nearest to target / max(sw, sh), with both sides
    in 256..1536 and a multiple of 8 (SDXL). Falls back to 1024x1024 when no factor fits."""
    base = max(1, round(target / max(sw, sh)))
    for delta in range(0, 64):
        for k in (base - delta, base + delta):
            if k >= 1 and all(256 <= s * k <= 1536 and (s * k) % 8 == 0 for s in (sw, sh)):
                return sw * k, sh * k
    return 1024, 1024


class TextureRequest(_GenerateBase):
    _endpoint_post: ClassVar[dict] = TEXTURE_POST

    tileable: bool = Field(default=True, description="Old switch: true = tiling both, false = none.")
    tiling: Optional[Literal["both", "x", "none"]] = Field(
        default=None,
        description="both = floors, dungeon walls; x = left/right only (sky panoramas, forest edges, cliffs, "
                    "hedges: things with a top and a bottom); none. Omit to follow tileable.",
    )
    structure: StructureOptions = Field(default_factory=StructureOptions)
    # Omit width/height and the master is post.size times a whole factor near 1080 px (216 -> 1080,
    # 64 -> 1088, 384x128 -> 1152x384): a seamless tile can only shrink by a whole factor.
    width: int = Field(default=None, ge=256, le=1536)
    height: int = Field(default=None, ge=256, le=1536)
    guidance_scale: float = Field(default=6.0, ge=0.0, le=20.0)
    seam_preview: bool = False
    roll: list[Literal["x", "y", "xy"]] = Field(
        default_factory=list,
        description="Extra variants of each generated tile, shifted by half its size along x, y or both. A rolled "
                    "seamless tile stays seamless, is the same material at the same scale (unlike another seed, "
                    "which may draw a different material), and breaks up a repeated pattern. Walls (tiling x) "
                    "support only x. Variants come as tile, tile rolled x, ... for each seed.",
    )

    @model_validator(mode="before")
    @classmethod
    def _master_from_post(cls, data):
        if not isinstance(data, dict) or (data.get("width") is not None and data.get("height") is not None):
            return data
        post = data.get("post")
        size = post.get("size") if isinstance(post, dict) else getattr(post, "size", None)
        sw, sh = tuple(size or STANDARD_POST["size"])[:2]
        out = dict(data)
        master = _master_for(sw, sh)
        if out.get("width") is None:
            out["width"] = master[0]
        if out.get("height") is None:
            out["height"] = master[1]
        return out

    @model_validator(mode="after")
    def _roll_axes(self) -> "TextureRequest":
        if self.roll and self.wrap is not True and any(r != "x" for r in self.roll):
            raise ValueError("roll y/xy needs tiling 'both'; use roll ['x'] for a tiling 'x' texture")
        if self.roll and self.wrap is False:
            raise ValueError("roll needs a tiling texture")
        return self

    @property
    def wrap(self):
        from .tiling import from_tiling

        return from_tiling(self.tiling or ("both" if self.tileable else "none"))


class PortraitRequest(_GenerateBase):
    crop: Literal["bust", "none"] = "bust"
    single_subject: bool = Field(
        default=True,
        description="Steer away from character sheets and multi-view collages: one figure per image.",
    )
    width: int = Field(default=896, ge=256, le=1536)
    height: int = Field(default=1152, ge=256, le=1536)
    guidance_scale: float = Field(default=6.5, ge=0.0, le=20.0)


SPRITE_PREFIX = (
    "full body, entire figure in frame with space around it, centered, "
    "isolated on a plain white background, no ground, no shadow, "
)
SPRITE_NEGATIVE = (
    "background scenery, landscape, floor, ground, cast shadow, pedestal, base, platform, plinth, "
    "cropped, cut off, out of frame, frame, border, text, letters, watermark, signature, blurry, lowres"
)


# Readable at 96 px: SDXL's default monster is a dark, hooded, front-lit blob whose face and hands vanish after
# the downscale. Humanoids are asked for a visible face with glowing eyes and open hands, creatures for a clear
# head, eyes and limbs; both for a rim light and strong contrast, and the negative bans hoods and hidden hands.
HUMANOID_PREFIX = (
    "full body, front view, standing facing the viewer, bare face clearly visible with bright glowing eyes, "
    "both hands visible with fingers, arms held slightly away from the body, bright rim light, high contrast, "
    "cel shaded, bold dark outlines, flat colours, simple clean shapes, "
    "entire figure in frame with space around it, centered, isolated on a plain white background, "
    "no ground, no shadow, "
)
HUMANOID_NEGATIVE = (
    "hood, hooded, cowl, hidden face, face in shadow, faceless, covered face, mask, hands hidden, hands in "
    "sleeves, arms behind back, cloak covering the body, side view, back view, "
)
CREATURE_PREFIX = (
    "full body, front view, head and bright eyes clearly visible, all limbs visible and separate, strong readable "
    "silhouette, bright rim light, high contrast, cel shaded, bold dark outlines, flat colours, simple clean shapes, "
    "entire creature in frame with space around it, centered, "
    "isolated on a plain white background, no ground, no shadow, "
)
CREATURE_NEGATIVE = "hidden face, face in shadow, tangled limbs, side view, back view, "
# Gamma applied to a cut-out figure's colours before the downscale (below 1 brightens the mid-tones).
FIGURE_LIFT = {"humanoid": 0.75, "creature": 0.75}


# Upper-body framing: at 96 px a full-body head is ~12 px wide, too small for eyes or an expression. Waist up
# makes the head about twice as big. The figure is cut off at the bottom of the render, which is expected.
UPPER_FRAMING = "waist-up portrait, head, shoulders, chest and both arms visible, the face fills a quarter of the frame height, "
EXPRESSION = "large bright glowing eyes with clear pupils, expressive menacing face, "


def _subject_first(subject: str, framing: str) -> str:
    """The brief leads, the framing follows. CLIP weighs early tokens most and encodes 75 tokens per chunk, so
    a ~100-token framing prefix pushed the brief into the second chunk and "bare face, glowing eyes" took over:
    on one seed a drowned wretch with a hook came back as a glowing woman, a cyborg or a hooded close-up, while the
    same words subject-first followed the brief (objects already do this, see sprite_prompt)."""
    return f"{subject}, {framing.rstrip(', ')}"


def sprite_prompt(prompt: str, negative: Optional[str], guard: bool, kind: str = "figure",
                  framing: str = "full") -> tuple[str, str]:
    """Sprite framing first, then the single-subject guard (whose prefix then
    leads the prompt). The sprite negative always applies: the cut-out needs
    a figure with nothing around it. Objects get the guard too: one tree, not
    a grove."""
    if kind == "object":
        # Subject first, framing after it, short negative: measured on oaks,
        # the figure-style long prefix and negative left trees in a scene.
        negative = OBJECT_NEGATIVE if not negative else f"{OBJECT_NEGATIVE}, {negative}"
        head = "game asset, single isolated object, " if guard else "game asset, "
        return head + prompt + OBJECT_TAIL, negative
    if kind == "humanoid":
        prefix = HUMANOID_PREFIX
        if framing == "upper":
            prefix = prefix.replace("full body, front view, standing facing the viewer,", "front view, facing the viewer, " + UPPER_FRAMING)
            prefix = prefix.replace("both hands visible with fingers, arms held slightly away from the body, ", "")
        prompt, base_neg = _subject_first(prompt, prefix + EXPRESSION), HUMANOID_NEGATIVE + SPRITE_NEGATIVE
    elif kind == "creature":
        prefix = CREATURE_PREFIX
        if framing == "upper":
            prefix = prefix.replace("full body, front view,", "front view, " + UPPER_FRAMING)
        prompt, base_neg = _subject_first(prompt, prefix + EXPRESSION), CREATURE_NEGATIVE + SPRITE_NEGATIVE
    else:
        prompt, base_neg = SPRITE_PREFIX + prompt, SPRITE_NEGATIVE
    negative = base_neg if not negative else f"{base_neg}, {negative}"
    if not guard:
        return prompt, negative
    if kind == "creature":  # "one person" would make it a person
        return "solo, single creature, " + prompt, SINGLE_SUBJECT_NEGATIVE + ", " + negative
    return single_subject(prompt, negative)


# Trees and rocks pull SDXL into whole scenes, with the crown cropped by the
# frame; the cut-out then drops what blends into the background foliage.
OBJECT_TAIL = (
    ", the entire object in frame with white space around it, centered, "
    "isolated on a pure white background, nothing behind it"
)
OBJECT_NEGATIVE = (
    "interior of a forest, forest floor, background trees, scenery behind, sky gradient, clouds, fog, landscape, "
    "group, several objects, cropped, cut off, text, watermark, frame, border"
)


class SpriteRequest(_GenerateBase):
    """A figure cut out of its background and fitted into a transparent frame
    of ``post.size`` (default 216x216). Generated at an SDXL-native size: SDXL
    breaks down well below ~768 px, so never ask it for the sprite size itself."""

    _endpoint_post: ClassVar[dict] = SPRITE_POST

    width: int = Field(default=832, ge=640, le=1536, description="Default 832 (figure) or 1024 (object).")
    height: int = Field(default=1216, ge=640, le=1536, description="Default 1216 (figure) or 1024 (object).")
    guidance_scale: float = Field(default=7.0, ge=0.0, le=20.0)
    single_subject: bool = True
    kind: Literal["figure", "humanoid", "creature", "object"] = Field(
        default="figure",
        description="humanoid = people and humanoid monsters (visible face, eyes, hands); creature = animals and "
                    "non-humanoid monsters (visible head, eyes, limbs); figure = either, with plain framing; "
                    "object = trees, rocks, props.",
    )
    framing: Literal["full", "upper"] = Field(
        default="full",
        description="full = the whole body. upper = waist up with a large face (humanoid/creature): eyes and "
                    "expression stay readable at 96 px. The cut-out may reach the bottom edge without a warning.",
    )
    lift: Optional[float] = Field(
        default=None, ge=0.3, le=1.5,
        description="Gamma on the figure's colours before the downscale (below 1 brightens). Default 0.75 for "
                    "humanoid/creature, off for figure/object. Dark figures lose their face and hands at 96 px.",
    )
    animation: Optional[dict[Literal["idle", "attack", "hurt"], int]] = Field(
        default=None,
        description="Frames derived from the one figure, e.g. {\"idle\": 2, \"attack\": 3, \"hurt\": 1}: idle sways "
                    "and breathes (2-4), attack lunges toward the viewer (2-3), hurt recoils with a flash (1-2). All "
                    "frames share one crop, fit and palette; with attack the idle figure is smaller, to leave room.",
    )
    flash: str = Field(default="#ffffff", description="#rrggbb the hurt frames flash toward; pick a palette colour.")
    anchor: Literal["bottom", "center"] = Field(default="bottom", description="bottom = stands on the frame floor.")
    margin: int = Field(default=1, ge=0, le=32, description="Free pixels around the figure at final size.")

    @model_validator(mode="after")
    def _animation(self) -> "SpriteRequest":
        from .animate import PRESETS
        from .palette import parse_colour

        parse_colour(self.flash)
        for name, n in (self.animation or {}).items():
            if n not in PRESETS[name]:
                raise ValueError(f"animation {name} supports {sorted(PRESETS[name])} frames, not {n}")
        return self

    @model_validator(mode="after")
    def _object_square(self) -> "SpriteRequest":
        # Trees and rocks are about as wide as tall: a square render keeps crowns in frame.
        if self.kind == "object":
            if "width" not in self.model_fields_set:
                self.width = 1024
            if "height" not in self.model_fields_set:
                self.height = 1024
        return self

    @model_validator(mode="after")
    def _needs_size(self) -> "SpriteRequest":
        if self.post.size is None:
            raise ValueError("sprites need post.size (the frame), e.g. [96, 96]")
        return self


# --- items (weapons, equipment, icons) ----------------------------------------------------------
ITEM_SLOTS = ("weapon", "shield", "armor", "helmet", "boots", "accessory", "consumable", "tool", "key",
              "scroll", "spell")
ITEM_NEGATIVE = (
    "hand, holding, person, character, mannequin, display stand, table, shelf, scenery, background, "
    "group, several items, set, collection, cropped, cut off, text, letters, watermark, frame, border, blurry"
)
# Weapons and tools read best lying diagonally, which also fills a square icon.
ITEM_ORIENT = {"weapon": ", lying diagonally, tip pointing up and right", "tool": ", lying diagonally"}


def item_prompt(prompt: str, negative: Optional[str], guard: bool, slot: str) -> tuple[str, str]:
    """Item icon framing: one item, subject first, plain white background (the cut-out needs nothing around it)."""
    negative = ITEM_NEGATIVE if not negative else f"{ITEM_NEGATIVE}, {negative}"
    head = "game inventory icon, single isolated item, " if guard else "game inventory icon, "
    style = ", spell icon, symbolic emblem" if slot == "spell" else ""
    return head + prompt + style + ITEM_ORIENT.get(slot, "") + OBJECT_TAIL, negative


class ItemRequest(_GenerateBase):
    """A weapon, piece of equipment, consumable or spell icon: one item cut
    out of its background and fitted into a transparent frame of
    ``post.size`` (default 216x216; use 32, 48 or 96 for inventory icons). Generated at 1024x1024."""

    _endpoint_post: ClassVar[dict] = SPRITE_POST

    width: int = Field(default=1024, ge=640, le=1536)
    height: int = Field(default=1024, ge=640, le=1536)
    guidance_scale: float = Field(default=7.0, ge=0.0, le=20.0)
    single_subject: bool = True
    slot: Literal["weapon", "shield", "armor", "helmet", "boots", "accessory", "consumable", "tool", "key",
                  "scroll", "spell"] = Field(
        default="weapon", description="What it is: steers orientation and framing (weapons lie diagonally).",
    )
    margin: int = Field(default=1, ge=0, le=16, description="Free pixels around the item at final size.")



# --- effects (attack, spell and impact animations) -----------------------------------------------
EFFECT_NEGATIVE = (
    "person, character, creature, face, hand, weapon, sword, text, letters, watermark, ground, floor, scenery, "
    "landscape, sky, smoke on white, white background, grey background, frame, border, several effects, cropped"
)


def effect_prompt(prompt: str, negative: Optional[str]) -> tuple[str, str]:
    """A glowing effect alone on pure black: its brightness becomes its alpha."""
    negative = EFFECT_NEGATIVE if not negative else f"{EFFECT_NEGATIVE}, {negative}"
    return (
        f"visual effect, {prompt}, glowing, bright, centered, the whole effect in frame with black space around "
        "it, isolated on a pure black background, nothing behind it, game vfx sprite",
        negative,
    )


class EffectRequest(_GenerateBase):
    """An attack, spell or impact effect: a glow on black, keyed to transparency
    by brightness, fitted into ``post.size`` (default 216x216) and animated into ``frames`` frames
    (frame names ``fx0``, ``fx1``, ...). Draw it over the target; effects are
    additive-looking light, so use bright palette colours."""

    _endpoint_post: ClassVar[dict] = SPRITE_POST

    width: int = Field(default=1024, ge=640, le=1536)
    height: int = Field(default=1024, ge=640, le=1536)
    guidance_scale: float = Field(default=7.0, ge=0.0, le=20.0)
    frames: int = Field(default=4, ge=1, le=6, description="1 = the effect at its peak.")
    motion: Literal["grow", "wipe", "rise"] = Field(
        default="grow",
        description="grow: swells and dissolves (impact, burst). wipe: revealed left to right then dissolves "
                    "(slash). rise: drifts up and dissolves (fire, heal).",
    )
    margin: int = Field(default=1, ge=0, le=16)



class PostprocessRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, description="PNG (or any Pillow-readable) image.")
    tileable: bool = Field(default=False, description="Treat the image as a seamless tile.")
    crop: Literal["none", "bust"] = "none"
    post: PostOptions = Field(default_factory=PostOptions)
    name: Optional[str] = Field(default=None, description="Output file stem.")
    return_base64: bool = True


class PaletteExtractRequest(BaseModel):
    images_base64: list[str] = Field(..., min_length=1, max_length=32)
    colors: int = Field(..., ge=2, le=256)
    palette: Optional[list[str]] = Field(default=None, description="Locked #rrggbb colours kept as-is.")
    palette_gpl: Optional[str] = Field(default=None, description="Locked colours as GIMP .gpl text.")
    channel_bits: Literal[8, 4] = 8
    working_size: int = Field(default=256, ge=16, le=1024, description="Images are reduced to this longest side.")
    name: str = Field(default="VGI palette", max_length=80)

    @model_validator(mode="after")
    def _one(self) -> "PaletteExtractRequest":
        if self.palette is not None and self.palette_gpl is not None:
            raise ValueError("give palette or palette_gpl, not both")
        return self


class PaletteExtractResponse(BaseModel):
    ok: bool
    colors: list[str]
    gpl: str
    locked: int
    images_sha256: list[str]


class Frame(BaseModel):
    name: str  # e.g. idle0, attack2
    path: str
    image_base64: Optional[str] = None


class Variant(BaseModel):
    seed: Optional[int] = None
    path: str
    master_path: Optional[str] = None
    image_base64: Optional[str] = None
    master_base64: Optional[str] = None
    seam_preview_base64: Optional[str] = None
    width: int
    height: int
    colors_used: int
    pixels_cleaned: int = 0
    frames: Optional[list[Frame]] = Field(default=None, description="Sprite animation frames, in request order.")
    sheet_path: Optional[str] = Field(default=None, description="All frames side by side in one PNG strip.")


class GraphicsResponse(BaseModel):
    ok: bool
    variants: list[Variant]
    recipe: dict
    seconds: float
    warnings: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)
    palette: Optional[list[str]] = Field(default=None, description="The palette all variants were mapped to.")
