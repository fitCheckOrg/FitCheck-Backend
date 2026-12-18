"""
Garment classification with GPT-4o Vision.

CLOSET-CLEAN-1 (2026-12-18), prompt wardrobe-v5: + layout (flat|hanging|folded|crumpled|worn)
and view (front|back|side): whether a tidied closet picture is needed or possible.
"neat" = already looks like a clean product photo (no tidy needed); "flat" = flat but messy.

B21 (2026-12-04), prompt wardrobe-v3:
  * classify_raw()          - the model's answer as a dict (no checks). The upload gate reads
                              is_garment / person_visible / pieces / supported from it first.
  * parse_classification()  - the checked ClothingClassification (as before) + closure_type,
                              closure_extent and material, normalized to the fixed words
                              (core/constants/garment_vocab.py). "unknown" is a real answer.
  * classify_clothing()     - both in one call, for any other caller.
PROMPT_VERSION is the one value saved to closet_items.prompt_version (saver.py imports it;
before B21 the saver wrote its own, stale "wardrobe-v1").
"""

from core.ai.vision_client import vision_client
from core.constants.garment_vocab import normalize_closure, normalize_material
from shared.logger import get_logger
from shared.exceptions import AIAnalysisError
from shared.models.clothing import ClothingClassification
from shared.models.enums import (
    Category, Pattern, Style, Season, Occasion
)

logger = get_logger(__name__)

MIN_CONFIDENCE = 0.5
PROMPT_VERSION = "wardrobe-v5"           # 2026-12-18: + layout / view (CLOSET-CLEAN-1)
LAYOUTS = ("neat", "flat", "hanging", "folded", "crumpled", "worn")
VIEWS = ("front", "back", "side")

DEFAULT_SEASONS = [Season.ALL]
DEFAULT_OCCASIONS = [Occasion.EVERYDAY]

HEX_PATTERN_LEN = 7  # e.g. "#1F3B73"


def classify_raw(image_bytes: bytes, content_type: str = "image/jpeg",
                 max_retries: int | None = None, timeout: float | None = None) -> dict:
    """GPT-4o's answer for one photo, unchecked. Raises AIAnalysisError on failure.
    max_retries / timeout: per-call caps (UPLOAD-SPEED-1; None = the client's defaults)."""
    try:
        logger.info(f"Starting clothing classification - prompt: {PROMPT_VERSION}")
        raw = vision_client.classify_clothing(image_bytes, content_type,
                                              max_retries=max_retries, timeout=timeout)
        if not isinstance(raw, dict):
            raise ValueError("classification is not a JSON object")
        return raw
    except AIAnalysisError:
        raise
    except Exception as e:
        logger.error(f"Clothing classification failed: {e}")
        raise AIAnalysisError()


def parse_classification(raw: dict) -> ClothingClassification:
    """The checked classification from classify_raw()'s answer."""
    try:
        required = ["category", "type", "dominant_color", "style"]
        missing = [f for f in required if not raw.get(f)]
        if missing:
            logger.error(f"GPT-4o missing fields: {missing}")
            raise AIAnalysisError(
                "AI classification returned incomplete data. Please try again."
            )

        confidence = float(raw.get("confidence", 0))
        if confidence < MIN_CONFIDENCE:
            logger.warning(f"Low confidence classification: {confidence}")
            raise AIAnalysisError(
                "The image couldn't be classified confidently. "
                "Please try a clearer photo."
            )

        dominant_color = raw.get("dominant_color", "unknown")
        dominant_hex = _validate_hex(raw.get("dominant_hex"))
        secondary_color = raw.get("secondary_color")
        secondary_hex = _validate_hex(raw.get("secondary_hex"))
        accent_color = raw.get("accent_color")
        accent_hex = _validate_hex(raw.get("accent_hex"))

        colors = list(dict.fromkeys(
            c for c in [dominant_color, secondary_color, accent_color] if c
        ))

        closure_type, closure_extent = normalize_closure(
            raw.get("closure_type"), raw.get("closure_extent"))

        classification = ClothingClassification(
            category=_parse_enum(Category, raw.get("category"), Category.TOP),
            item_type=raw.get("item_type", raw.get("type", "unknown")),
            colors=colors,
            dominant_color=dominant_color,
            dominant_hex=dominant_hex,
            secondary_color=secondary_color,
            secondary_hex=secondary_hex,
            accent_color=accent_color,
            accent_hex=accent_hex,
            pattern=_parse_enum(Pattern, raw.get("pattern"), Pattern.SOLID),
            style=_parse_enum(Style, raw.get("style"), Style.CASUAL),
            seasons=_parse_enum_list(Season, raw.get("season", []), DEFAULT_SEASONS),
            occasions=_parse_enum_list(Occasion, raw.get("occasion", []), DEFAULT_OCCASIONS),
            brand=raw.get("brand") if raw.get("brand") != "unknown" else None,
            pairs_well_with=raw.get("pairs_well_with", []),
            material=normalize_material(raw.get("material")),
            classification_confidence=confidence,
            closure_type=closure_type,
            closure_extent=closure_extent,
            layout=_word(raw.get("layout"), LAYOUTS),
            view=_word(raw.get("view"), VIEWS),
        )

        logger.info(
            f"Classification complete - {classification.category} / "
            f"{classification.style} / closure={closure_type}/{closure_extent} / "
            f"material={classification.material} / hex={dominant_hex} / confidence: {confidence}"
        )
        return classification

    except AIAnalysisError:
        raise
    except Exception as e:
        logger.error(f"Clothing classification failed: {e}")
        raise AIAnalysisError()


def classify_clothing(
    image_bytes: bytes,
    content_type: str = "image/png"
) -> ClothingClassification:
    """Send one image to GPT-4o Vision; return the checked ClothingClassification."""
    return parse_classification(classify_raw(image_bytes, content_type))


def _word(value, allowed: tuple) -> str | None:
    """CLOSET-CLEAN-1: one of the fixed words, or None (not answered / unknown)."""
    v = str(value or "").strip().lower()
    return v if v in allowed else None


def _validate_hex(value) -> str | None:
    """Validate GPT returned a real hex code, otherwise return None."""
    if not value or not isinstance(value, str):
        return None
    value = value.strip()
    if not value.startswith("#") or len(value) != HEX_PATTERN_LEN:
        logger.warning(f"Invalid hex value from GPT: '{value}' - discarding")
        return None
    try:
        int(value[1:], 16)
        return value.upper()
    except ValueError:
        logger.warning(f"Invalid hex value from GPT: '{value}' - discarding")
        return None


def _parse_enum(enum_class, value, default):
    try:
        return enum_class(str(value).lower())
    except (ValueError, KeyError):
        logger.warning(
            f"Unknown {enum_class.__name__} value: '{value}' - defaulting to {default}"
        )
        return default


def _parse_enum_list(enum_class, values: list, default: list) -> list:
    if not values:
        return default
    result = []
    for v in values:
        try:
            result.append(enum_class(str(v).lower()))
        except (ValueError, KeyError):
            logger.warning(f"Skipping unknown {enum_class.__name__} value: '{v}'")
    return result if result else default
