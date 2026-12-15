"""
B21 (2026-12-04): the fixed words for garment construction and material.

closure_type / closure_extent describe what the garment HAS (its construction).
How it is WORN (buttoned / open) is the outfit item's fit.closure (B20b) - a different
field. PATCH closure_type means "the AI got the construction wrong", never "wear it open".

material is description only (search, stylist). It never feeds fit or size, and an
unknown material never blocks an upload.
"""

CLOSURE_TYPES = ("buttons", "zip", "none", "unknown")
CLOSURE_EXTENTS = ("full", "placket")          # only for buttons / zip
HAS_CLOSURE = ("buttons", "zip")

MATERIALS = (
    "cotton", "denim", "linen", "wool", "knit", "fleece", "polyester", "nylon",
    "silk", "satin", "leather", "suede", "canvas", "mixed", "unknown",
)

SOURCES = ("ai", "user")

# 2026-12-15: display names for the app (GET /api/wardrobe/materials). Same order as above.
MATERIAL_LABELS = {
    "cotton": "Cotton", "denim": "Denim", "linen": "Linen", "wool": "Wool", "knit": "Knit",
    "fleece": "Fleece", "polyester": "Polyester", "nylon": "Nylon", "silk": "Silk",
    "satin": "Satin", "leather": "Leather", "suede": "Suede", "canvas": "Canvas",
    "mixed": "Mixed / blend", "unknown": "Not sure",
}
CLOSURE_OPTIONS = (                                    # (closure_type, closure_extent, label)
    ("buttons", "full", "Buttons all the way down"),
    ("buttons", "placket", "Buttons at the neck only"),
    ("zip", "full", "Zip all the way"),
    ("zip", "placket", "Zip at the neck only"),
    ("none", None, "No buttons or zip"),
    ("unknown", None, "Not sure"),
)
VOCAB_VERSION = 1                                      # bump when a word or label changes


def vocab_payload() -> dict:
    """The words PATCH /api/wardrobe/{id} accepts, with display names, in picker order."""
    return {
        "version": VOCAB_VERSION,
        "materials": [{"value": m, "label": MATERIAL_LABELS[m]} for m in MATERIALS],
        "closures": [{"closure_type": t, "closure_extent": e, "label": l}
                     for t, e, l in CLOSURE_OPTIONS],
    }


def _clean(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def normalize_closure(closure_type, closure_extent) -> tuple[str, str | None]:
    """Anything the AI says -> a valid (closure_type, closure_extent). Never raises.
    Unclear answers become 'unknown': a wrong closure instruction is worse than none."""
    ctype = _clean(closure_type)
    if ctype in ("button", "buttoned"):
        ctype = "buttons"
    if ctype in ("zipper", "zipped"):
        ctype = "zip"
    if ctype not in CLOSURE_TYPES:
        return "unknown", None
    if ctype not in HAS_CLOSURE:
        return ctype, None
    extent = _clean(closure_extent)
    if extent not in CLOSURE_EXTENTS:
        return "unknown", None                   # has buttons but can't tell how far: don't guess
    return ctype, extent


def normalize_material(value) -> str:
    """Anything the AI says -> a word from MATERIALS ('unknown' when it isn't one)."""
    word = _clean(value)
    return word if word in MATERIALS else "unknown"


def check_closure(closure_type, closure_extent) -> tuple[str, str | None] | None:
    """Strict version for user input (PATCH). Returns the pair, or None when invalid."""
    ctype = _clean(closure_type)
    if ctype not in CLOSURE_TYPES:
        return None
    extent = _clean(closure_extent)
    if ctype in HAS_CLOSURE:
        return (ctype, extent) if extent in CLOSURE_EXTENTS else None
    return ctype, None


def check_material(value) -> str | None:
    """Strict version for user input (PATCH). Returns the word, or None when invalid."""
    word = _clean(value)
    return word if word in MATERIALS else None
