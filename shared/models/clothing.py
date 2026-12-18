from pydantic import BaseModel, UUID4, Field, computed_field, model_validator
from typing import Optional
from datetime import datetime, UTC
import uuid
from shared.models.enums import (
    Category, Pattern, Style, Season, Occasion
)
class ClothingItem(BaseModel):
    item_id: UUID4 = Field(default_factory=uuid.uuid4)
    user_id: UUID4
    original_image_url: str | None = None      # B21b: null when image_hidden
    clean_image_url: str | None = None         # B21b: null when image_hidden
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

    # B21b (2026-12-13): the photo's condition and whether it may go to the renderer
    # (pipelines/photo_status.py). Old items never checked: ok / renderable.
    photo_status: str | None = None             # ok | needs_new_photo | retake_suggested
    photo_issues: list[str] | None = None       # gate codes, e.g. ["PHOTO_TOO_BLURRY"]

    # UPLOAD-SAFE-1 (2026-12-17): a draft is a new piece the user hasn't kept yet. It lives in
    # closet_drafts (never in closet_items), so only the owner's upload / GET / PATCH / keep
    # see it. Kept pieces: is_draft false, draft_expires_at null.
    is_draft: bool = False
    draft_expires_at: datetime | None = None

    # CLOSET-CLEAN-1 (2026-12-18): the tidied closet picture (pipelines/closet_tidy.py).
    # Try-on ALWAYS uses the original cut-out; the closet / board / posts show display_*.
    layout: str | None = None                   # flat | hanging | folded | crumpled | worn
    view: str | None = None                     # front | back | side
    display_choice: str | None = "undecided"    # undecided | tidy | original
    tidy_url: str | None = Field(default=None, exclude=True)        # the accepted tidied picture
    tidy_small_url: str | None = Field(default=None, exclude=True)
    tidy_state: str | None = None               # why no tidy (skipped, ...); folded into `tidy`
    tidy: dict | None = None                    # filled by closet_tidy.attach() on API responses

    @computed_field
    @property
    def display_url(self) -> str | None:
        """What the closet, board and posts show: the accepted tidied picture, else the
        original cut-out."""
        if self.display_choice == "tidy" and self.tidy_url:
            return self.tidy_url
        return self.cutout_url or self.clean_image_url

    @computed_field
    @property
    def display_small_url(self) -> str | None:
        if self.display_choice == "tidy" and self.tidy_url:
            return self.tidy_small_url or self.tidy_url
        return self.small_url

    @computed_field
    @property
    def render_block(self) -> str | None:
        from pipelines.photo_status import render_block_for
        return render_block_for(self.photo_issues)

    @computed_field
    @property
    def can_render(self) -> bool:
        return self.render_block is None

    @computed_field
    @property
    def image_hidden(self) -> bool:
        return self.photo_status == "needs_new_photo"

    @model_validator(mode="before")
    @classmethod
    def _asset_revision_from_hash(cls, data):
        """KEEP-TYPES-1 (2026-12-17): asset_revision is ALWAYS the string "md5:<image_hash>"
        (the try-on cache's garment revision, contract since 2026-10-12), on every endpoint
        that returns a piece. A database row carries image_hash; the list and the upload
        used to drop it and send null, while GET /{id}, keep and replace photo sent the
        string. Now every row built from the database fills it the same way."""
        if isinstance(data, dict) and not data.get("asset_revision") and data.get("image_hash"):
            data = {**data, "asset_revision": f"md5:{data['image_hash']}"}
        return data

    @model_validator(mode="after")
    def _hide_person_photos(self):
        """A photo with a person in it: no picture of it leaves the server (the cut-out can
        hold another person's body). The app shows a placeholder + Retake photo."""
        if self.photo_status == "needs_new_photo":
            self.original_image_url = None
            self.clean_image_url = None
            self.cutout_url = None
            self.small_url = None
            self.tidy_url = None                # CLOSET-CLEAN-1: a tidied picture of it too
            self.tidy_small_url = None
        return self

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
    # CLOSET-CLEAN-1 (2026-12-18): how the piece lies in the photo (wardrobe-v5)
    layout: str | None = None               # flat | hanging | folded | crumpled | worn
    view: str | None = None                 # front | back | side
