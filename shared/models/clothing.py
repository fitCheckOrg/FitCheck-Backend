from pydantic import BaseModel, UUID4, Field, computed_field
from typing import Optional
from datetime import datetime, UTC
import uuid
from shared.models.enums import (
    Category, Pattern, Style, Season, Occasion
)
class ClothingItem(BaseModel):
    item_id: UUID4 = Field(default_factory=uuid.uuid4)
    user_id: UUID4
    original_image_url: str
    clean_image_url: str
    category: Category
    item_type: str
    colors: list[str]
    dominant_color: str
    dominant_hex: str | None = None
    secondary_color: str | None = None
    secondary_hex: str | None = None
    accent_color: str | None = None
    accent_hex: str | None = None
    pattern: Pattern
    style: Style
    seasons: list[Season]
    occasions: list[Occasion]
    brand: str | None = None
    pairs_well_with: list[str]
    material: str | None = None
    image_width: int
    image_height: int
    classification_confidence: float = Field(ge=0, le=1)
    favorite: bool = False
    times_worn: int = 0
    last_worn: datetime | None = None
    is_archived: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    asset_revision: str | None = None
    # Try-On Studio B14-0 (2026-11-27): sharp cut-out for the board (null = not made
    # yet - use clean_image_url). bbox = [x, y, w, h] of the visible garment, fractions.
    cutout_url: str | None = None
    cutout_width: int | None = None
    cutout_height: int | None = None
    cutout_bbox: list[float] | None = None
    # B21 (2026-12-04): the garment's CONSTRUCTION (what it has), read from the photo or
    # corrected by the user. Not how it is worn (that is the outfit item's fit.closure).
    # null = not checked yet (items from before B21 until the backfill runs).
    closure_type: str | None = None         # buttons | zip | none | unknown
    closure_extent: str | None = None       # full | placket | null
    closure_source: str | None = None       # ai | user
    material_source: str | None = None      # ai | user
    # IMG-THUMB-1 (2026-12-13): the small grid picture (640 px WebP) of the picture the app
    # draws. Stored once; sent as cutout_url_small + clean_image_url_small (null = not made
    # yet -> the app uses the full picture).
    small_url: str | None = Field(default=None, exclude=True)

    @computed_field
    @property
    def cutout_url_small(self) -> str | None:
        return self.small_url

    @computed_field
    @property
    def clean_image_url_small(self) -> str | None:
        return self.small_url

    class Config:
        json_encoders = { uuid.UUID: str }


class ClothingClassification(BaseModel):
    category: Category
    item_type: str
    colors: list[str]
    dominant_color: str
    dominant_hex: str | None = None
    secondary_color: str | None = None
    secondary_hex: str | None = None
    accent_color: str | None = None
    accent_hex: str | None = None
    pattern: Pattern
    style: Style
    seasons: list[Season]
    occasions: list[Occasion]
    brand: str | None = None
    pairs_well_with: list[str] = []
    material: str | None = None             # B21: a word from garment_vocab.MATERIALS
    classification_confidence: float = Field(ge=0, le=1)
    # B21 (2026-12-04): construction, normalized by garment_vocab.normalize_closure
    closure_type: str | None = None
    closure_extent: str | None = None
