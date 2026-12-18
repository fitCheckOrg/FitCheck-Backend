import hashlib
from datetime import datetime, UTC
from core.config.settings import settings
from core.storage.supabase_client import supabase
from shared.logger import get_logger
from shared.exceptions import FitCheckException
from shared.models.clothing import ClothingItem
from workers.wardrobe.classifier import PROMPT_VERSION   # B21: one version, set in classifier.py

logger = get_logger(__name__)


def build_item_row(item: ClothingItem, image_bytes: bytes,
                   gate: dict | None = None, extra: dict | None = None) -> dict:
    """
    The closet_items row for a new piece, exactly as it is inserted.
    UPLOAD-SAFE-1 (2026-12-17): the same row goes into closet_items (a normal upload) or is
    held in closet_drafts.item_row until the user keeps it, so both paths store the same
    columns. `extra` adds fields known only after the cut-out (cutout_*, small_url).
    """
    # Generate image hash to detect duplicates later
    image_hash = hashlib.md5(image_bytes).hexdigest()

    # Build search text for full-text search later ("unknown" material isn't searchable)
    search_text = " ".join(filter(None, [
        item.dominant_color,
        item.item_type,
        item.style,
        item.brand,
        item.material if item.material != "unknown" else None,
        " ".join(item.colors),
        " ".join([s.value for s in item.seasons]),
        item.category.value
    ]))

    data = {
        "item_id": str(item.item_id),
        "user_id": str(item.user_id),
        "original_image_url": item.original_image_url,
        "clean_image_url": item.clean_image_url,
        "image_hash": image_hash,
        "category": item.category.value,
        "item_type": item.item_type,
        "colors": item.colors,
        "dominant_color": item.dominant_color,
        "dominant_hex": item.dominant_hex,
        "secondary_color": item.secondary_color,
        "secondary_hex": item.secondary_hex,
        "accent_color": item.accent_color,
        "accent_hex": item.accent_hex,
        "pattern": item.pattern.value if item.pattern else None,
        "style": item.style.value if item.style else None,
        "seasons": [s.value for s in item.seasons],
        "occasions": [o.value for o in item.occasions],
        "brand": item.brand,
        "material": item.material,
        "pairs_well_with": item.pairs_well_with,
        "image_width": item.image_width,
        "image_height": item.image_height,
        "classification_confidence": item.classification_confidence,
        "ai_model": settings.MODEL_NAME,
        "prompt_version": PROMPT_VERSION,
        "processed_at": datetime.now(UTC).isoformat(),
        "processing_status": "completed",
        "search_text": search_text,
        "favorite": False,
        "times_worn": 0,
        "is_archived": False,
        # B21
        "closure_type": item.closure_type,
        "closure_extent": item.closure_extent,
        "closure_source": item.closure_source,
        "material_source": item.material_source,
        # B21b: the photo's condition (pipelines/photo_status.py)
        "photo_status": item.photo_status,
        "photo_issues": item.photo_issues,
        # CLOSET-CLEAN-1: how the photo is laid out (tidy decision) + what the closet shows
        "layout": item.layout,
        "view": item.view,
        "display_choice": "undecided",
    }
    if gate is not None:
        data["gate_version"] = gate.get("version")
        data["gate_result"] = gate
    if extra:
        data.update(extra)
    return data


def save_clothing_item(item: ClothingItem, image_bytes: bytes,
                       gate: dict | None = None, extra: dict | None = None) -> ClothingItem:
    """
    Saves ClothingItem to Supabase closet_items table.
    Returns the same item - confirms save was successful.

    B21 (2026-12-04): also saves the construction (closure_*), who set it (ai), the
    material source, and the upload gate's verdict (gate = GarmentGate.result) when given.
    UPLOAD-SAFE-1: `extra` (cut-out fields) is saved in the same insert.
    """
    try:
        logger.info(f"Saving clothing item - user: {item.user_id}")
        data = build_item_row(item, image_bytes, gate=gate, extra=extra)

        result = supabase.table("closet_items").insert(data).execute()

        if not result.data:
            raise FitCheckException("Failed to save clothing item to database.")

        logger.info(f"Clothing item saved - {item.category} / {item.item_type}")
        return item

    except FitCheckException:
        raise
    except Exception as e:
        logger.error(f"Failed to save clothing item: {e}")
        raise FitCheckException(
            "Something went wrong saving your item. Please try again.",
            code="DATABASE_ERROR",
            status_code=500
        )
