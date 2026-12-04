"""
Try-On Studio B20 (2026-12-04): the instructions sent to FASHN Try-On Max with every garment.

Principle (Keji): the garment is the source of truth. The AI adapts the photo to the
garment; it never redesigns the garment. Wording comes from B14a round 3
(TRYON_B14A_RESULTS_2026-12-01.md), where it kept the front of the garment, closures,
size, shape and built-in layers.

Defaults (Keji, 2026-12-04), decided from the wardrobe item only (category + item_type),
never from the slot, so the same garment always gets the same words:
    shirts, polos (anything with a button placket)   -> buttoned (if it has buttons)
    outerwear, jackets, cardigans, overshirts, coats  -> worn open
    other tops (tees, sweaters...)                    -> untucked
    unknown type                                      -> no closure instruction
    bottoms -> own leg width, length and rise    dresses -> own neckline, straps, length

PROMPT_VERSION is part of the cache identity (with a hash of the exact text), so changing
these words never serves a photo made with the old ones. Bump it when you change them.
B20b (later): the user's own closure / tuck / rise choices replace the defaults.
"""

import hashlib

PROMPT_VERSION = "p1"

_OPEN_WORDS = ("jacket", "cardigan", "overshirt", "shacket", "coat", "blazer", "bomber",
               "parka", "gilet", "kimono")
_TEE_WORDS = ("t-shirt", "tshirt", "t shirt", "tee", "sweatshirt", "undershirt", "tank")
_BUTTON_WORDS = ("polo", "shirt", "henley", "blouse")

_ALWAYS = (
    "Dress the person in this garment, seen from the front. Show only the front of the garment: "
    "never put the inside or the back of the garment on the front of the body (no back neckline, "
    "no inside of the collar, no back waistband). Keep the garment exactly as it is: the same "
    "shape, silhouette, size, length, colours, fabric texture and details (buttons, pockets, "
    "seams, prints, logos, lettering). KEEP EVERY LAYER that is part of the garment itself: a "
    "built-in or contrast under-layer showing at the neck, sleeves or hem is part of its design, "
    "not the inside of the garment, and must stay where it is. Natural, real fabric with soft "
    "natural creases, not too clean, not plastic or 3D. Do not add clothing that isn't in the "
    "garment photo. Keep the person's face, skin, hair, body, pose and the background exactly "
    "the same."
)


def _text(garment: dict) -> tuple[str, str]:
    cat = str(garment.get("category") or "").strip().lower()
    kind = str(garment.get("item_type") or "").strip().lower()
    return cat, kind


def closure_for(garment: dict) -> str | None:
    """'buttoned' / 'open' / None (unknown or not applicable)."""
    cat, kind = _text(garment)
    if cat == "outerwear" or any(w in kind for w in _OPEN_WORDS):
        return "open"
    if cat != "top":
        return None
    if any(w in kind for w in _TEE_WORDS):
        return None
    if any(w in kind for w in _BUTTON_WORDS):
        return "buttoned"
    return None


def _kind_words(garment: dict) -> str:
    cat, kind = _text(garment)
    if kind:
        return kind
    return {"top": "top", "outerwear": "jacket", "bottom": "bottoms", "dress": "dress"}.get(cat, "garment")


def build_prompt(garment: dict, worn_before: list[dict] | None = None) -> str:
    """The instructions for one step. worn_before = garments already on the person
    (the earlier steps of the same outfit), which must stay exactly as they are."""
    cat, kind = _text(garment)
    parts = [f"This garment is a {_kind_words(garment)}.", _ALWAYS]

    closure = closure_for(garment)
    if closure == "buttoned":
        parts.append("If it has buttons, wear it buttoned up as it is designed.")
    elif closure == "open":
        parts.append("Wear it open (unbuttoned / unzipped), as an open layer.")

    if cat == "top":
        parts.append("Wear it untucked.")
    elif cat == "bottom":
        parts.append("Keep its own leg width, length and rise: never make it slimmer, tighter or "
                     "longer, and keep its waistband details on the front exactly as they are.")
    elif cat == "dress":
        parts.append("Keep its own neckline, straps and length; show only the front neckline.")

    if worn_before:
        names = ", ".join(_kind_words(g) for g in worn_before)
        parts.append(f"The person is already wearing: {names}. Keep it exactly as it is (shape, "
                     "buttons, colour, fit, length); only add this garment.")
        if cat == "bottom" and any(_text(g)[0] == "top" for g in worn_before):
            parts.append("The top stays untucked over the waistband.")
    return " ".join(parts)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def step_prompts(garments: list[dict]) -> list[str]:
    """The prompt of every step of an outfit, in render order."""
    return [build_prompt(g, garments[:i]) for i, g in enumerate(garments)]