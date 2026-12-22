"""Request/response models shared by the graphics endpoints."""
from __future__ import annotations

from typing import Literal, Optional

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

    @model_validator(mode="after")
    def _check(self) -> "PostOptions":
        if self.palette is not None and self.palette_gpl is not None:
            raise ValueError("give palette or palette_gpl, not both")
        if self.dither != "none" and self.palette is None and self.palette_gpl is None:
            raise ValueError("dither needs a palette")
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
PORTRAIT_NEGATIVE = (
    "statue, sculpture, bust on pedestal, plinth, frame, border, inset, panel, text, letters, numbers, "
    "watermark, signature, blurry, deformed face, extra fingers, lowres"
)


class _GenerateBase(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: Optional[str] = Field(default=None, description="Omit for the endpoint default; '' for none.")
    style: Optional[StyleOptions] = None
    post: PostOptions = Field(default_factory=PostOptions)
    steps: int = Field(default=30, ge=1, le=80)
    seed: Optional[int] = Field(default=None, description="Variant i uses seed + i; omit for random.")
    count: int = Field(default=1, ge=1, le=8)
    model: Optional[str] = None
    name: Optional[str] = None
    return_base64: bool = True
    return_master: bool = False

    @model_validator(mode="after")
    def _dims(self) -> "_GenerateBase":
        for d in ("width", "height"):
            v = getattr(self, d)
            if v % 8:
                raise ValueError(f"{d} must be a multiple of 8")
        return self


class TextureRequest(_GenerateBase):
    tileable: bool = True
    structure: StructureOptions = Field(default_factory=StructureOptions)
    width: int = Field(default=1024, ge=256, le=1536)
    height: int = Field(default=1024, ge=256, le=1536)
    guidance_scale: float = Field(default=6.0, ge=0.0, le=20.0)
    seam_preview: bool = False


class PortraitRequest(_GenerateBase):
    crop: Literal["bust", "none"] = "bust"
    width: int = Field(default=896, ge=256, le=1536)
    height: int = Field(default=1152, ge=256, le=1536)
    guidance_scale: float = Field(default=6.5, ge=0.0, le=20.0)


class PostprocessRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, description="PNG (or any Pillow-readable) image.")
    tileable: bool = Field(default=False, description="Treat the image as a seamless tile.")
    crop: Literal["none", "bust"] = "none"
    post: PostOptions = Field(default_factory=PostOptions)
    name: Optional[str] = Field(default=None, description="Output file stem.")
    return_base64: bool = True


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


class GraphicsResponse(BaseModel):
    ok: bool
    variants: list[Variant]
    recipe: dict
    seconds: float
    warnings: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)
