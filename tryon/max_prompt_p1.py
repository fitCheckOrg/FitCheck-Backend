"""
FROZEN copy of the p1 try-on instructions (B20 - B21, 2026-12-04 .. 2026-12-17).

NOT used by the app. The app uses tryon/max_prompt.py (p2, short instructions, 2026-12-17).
Kept only so scripts can recognise renders made with p1 (scripts/render_fidelity_probe.py)
and re-run the long prompt for comparison (scripts/render_fidelity_check.py). Do not edit:
changing a word here would stop old renders from being recognised.

The original docstring follows.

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

B20b (2026-12-04): the user's own choices (garment["fit"], from the outfit item) replace the
defaults: closure (buttoned / open), tuck (styling: untucked / tucked) and rise (low / mid /
high). Silhouette and length are board-only (never sent: the garment's own cut is the truth).
Choosing the default gives exactly the B20 wording, so B20 photos stay valid.

B21 (2026-12-04): the default closure reads the garment's stored CONSTRUCTION first
(closet_items.closure_type / closure_extent, from the photo or corrected by the user):
    buttons / zip, full, on a top       -> buttoned
    buttons / zip on outerwear          -> open
    buttons / zip, placket (polo...)    -> PLACKET_DEFAULT (None until the placket test:
                                           today's type words decide, so polos stay buttoned)
    none                                -> no closure control
    unknown / not checked yet           -> today's type words (unchanged)
The prompt wording and the signature rules don't change. A garment's hash changes only when
its resolved default changes (e.g. a button-up the classifier had called a "t-shirt").
  * closure goes in the garment's own step;
  * tuck goes in the BOTTOM's step (the top's own step always says untucked), so changing only
    the tuck re-uses the cached top-only step; a top alone ignores tuck;
  * rise goes in the bottom's step;
  * old values front_tuck / layered are treated as untucked.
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


# B21 placket test result: None = not decided (type words), "buttoned" = passed, "off" = failed
PLACKET_DEFAULT: str | None = None


def closure_for(garment: dict) -> str | None:
    """Default closure: 'buttoned' / 'open' / None (unknown or not applicable)."""
    cat, kind = _text(garment)
    ctype = str(garment.get("closure_type") or "").strip().lower()
    extent = str(garment.get("closure_extent") or "").strip().lower()
    if ctype == "none":
        return None                                  # B21: it has no front opening
    if ctype in ("buttons", "zip"):
        if cat == "outerwear" or any(w in kind for w in _OPEN_WORDS):
            return "open"
        if cat != "top":
            return None
        if extent == "full":
            return "buttoned"
        if extent == "placket" and PLACKET_DEFAULT is not None:
            return "buttoned" if PLACKET_DEFAULT == "buttoned" else None
        # placket before the test: fall through to the type words
    return _closure_from_words(cat, kind)


def _closure_from_words(cat: str, kind: str) -> str | None:
    """B20's rule from category + item_type (unknown / unchecked construction)."""
    if cat == "outerwear" or any(w in kind for w in _OPEN_WORDS):
        return "open"
    if cat != "top":
        return None
    if any(w in kind for w in _TEE_WORDS):
        return None
    if any(w in kind for w in _BUTTON_WORDS):
        return "buttoned"
    return None


def _fit(garment: dict) -> dict:
    return garment.get("fit") or {}


def effective_closure(garment: dict) -> str | None:
    """The user's closure choice where the garment has one, else the default."""
    default = closure_for(garment)
    if default is None:
        return None                              # no closure control for this garment
    chosen = _fit(garment).get("closure")
    return chosen if chosen in ("buttoned", "open") else default


def is_tucked(garment: dict) -> bool:
    """Only 'tucked' tucks; untucked / front_tuck / layered / nothing = untucked."""
    return _fit(garment).get("styling") == "tucked"


_RISE_WORDS = {
    "low": "low on the hips, below the natural waist",
    "mid": "at mid-rise, just below the navel",
    "high": "high, at the natural waist",
}


def fit_defaults(garment: dict | None, slot: str | None = None) -> dict:
    """What 'default' means for each style choice of this outfit item (for the app)."""
    if not garment:
        return {"closure": None, "styling": None, "rise": None}
    cat, _ = _text(garment)
    return {
        "closure": closure_for(garment),
        "styling": "untucked" if cat == "top" and slot in (None, "top") else None,
        "rise": None,                               # the bottom's own rise
    }


FOLLOWS_STYLING = ["closure", "styling", "rise"]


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

    closure = effective_closure(garment)
    if closure == "buttoned":
        parts.append("If it has buttons, wear it buttoned up as it is designed.")
    elif closure == "open":
        parts.append("Wear it open (unbuttoned / unzipped), as an open layer. Do not add any "
                     "garment underneath it that isn't already on the person.")

    if cat == "top":
        parts.append("Wear it untucked.")
    elif cat == "bottom":
        rise = _fit(garment).get("rise")
        if rise in _RISE_WORDS:
            parts.append("Keep its own leg width and length: never make it slimmer, tighter or longer, "
                         "and keep its waistband details on the front exactly as they are. "
                         f"Wear it {_RISE_WORDS[rise]}.")
        else:
            parts.append("Keep its own leg width, length and rise: never make it slimmer, tighter or "
                         "longer, and keep its waistband details on the front exactly as they are.")
    elif cat == "dress":
        parts.append("Keep its own neckline, straps and length; show only the front neckline.")

    if worn_before:
        names = ", ".join(_kind_words(g) for g in worn_before)
        parts.append(f"The person is already wearing: {names}. Keep it exactly as it is (shape, "
                     "buttons, colour, fit, length); only add this garment.")
        tops = [g for g in worn_before if _text(g)[0] == "top"]
        if cat == "bottom" and tops:
            if any(is_tucked(g) for g in tops):
                parts.append("Tuck the top fully into the waistband, neatly, the way it is worn tucked in "
                             "real life; keep the top's own fabric, buttons and colour.")
            else:
                parts.append("The top stays untucked over the waistband.")
    return " ".join(parts)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def step_prompts(garments: list[dict]) -> list[str]:
    """The prompt of every step of an outfit, in render order."""
    return [build_prompt(g, garments[:i]) for i, g in enumerate(garments)]
