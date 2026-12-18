from datetime import datetime, UTC
from PIL import Image
import io
import uuid

from shared.logger import get_logger
from shared.models.clothing import ClothingItem, ClothingClassification

logger = get_logger(__name__)

def build_clothing_item(
    user_id: str,
    classification: ClothingClassification,
    original_image_url: str,
    clean_image_url: str,
    image_bytes: bytes
) -> ClothingItem:
    try:
        logger.info("Building clothing item metadata")

        width, height = _get_dimensions(image_bytes)

        item = ClothingItem(
            item_id=uuid.uuid4(),
            user_id=user_id,
            original_image_url=original_image_url,
            clean_image_url=clean_image_url,
            category=classification.category,
            item_type=classification.item_type,
            colors=classification.colors,
            dominant_color=classification.dominant_color,
            dominant_hex=classification.dominant_hex,
            secondary_color=classification.secondary_color,
            secondary_hex=classification.secondary_hex,
            accent_color=classification.accent_color,
            accent_hex=classification.accent_hex,
            pattern=classification.pattern,
            style=classification.style,
            seasons=classification.seasons,
            occasions=classification.occasions,
            brand=classification.brand,
            pairs_well_with=classification.pairs_well_with,
            material=classification.material,
            image_width=width,
            image_height=height,
            classification_confidence=classification.classification_confidence,
            favorite=False,
            times_worn=0,
            last_worn=None,
            is_archived=False,
            # B21 (2026-12-04): construction read from the photo at upload
            closure_type=classification.closure_type,
            closure_extent=classification.closure_extent,
            closure_source="ai" if classification.closure_type else None,
            material_source="ai" if classification.material else None,
            # CLOSET-CLEAN-1 (2026-12-18): how the piece lies in the photo (wardrobe-v5)
            layout=getattr(classification, "layout", None),
            view=getattr(classification, "view", None),
        )

        logger.info(f"ClothingItem built - {item.category} / {item.item_type}")
        return item

    except Exception as e:
        logger.error(f"Failed to build clothing item: {e}")
        raise


def _get_dimensions(image_bytes: bytes) -> tuple[int, int]:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        return image.size
    except Exception as e:
        logger.warning(f"Could not extract dimensions: {e} - using defaults")
        return 0, 0
