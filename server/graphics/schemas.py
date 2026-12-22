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
