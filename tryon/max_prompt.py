"""
The instructions sent to FASHN Try-On Max with every garment.

p2 (2026-12-17, RENDER_PROMPT_P2_PLAN_2026-12-17.md): SHORT instructions.
FASHN's docs say the prompt is for "how the product is worn or minor styling changes", not a
rule list. The checks (RENDER_FIDELITY_1A_2026-12-17.md §8, RENDER_FIDELITY_1D_SHORT_PROMPT_
2026-12-17.md) showed the short words did as well as or better than p1's long rule list on
polos, jeans, a dress shirt (now really buttoned), a turtleneck, a jacket and a top + bottom
outfit, so p1's rule list (front only, keep every layer, keep the face...) is gone.
p1 is kept frozen in tryon/max_prompt_p1.py for the scripts only.

Every step:
    "This garment is a {type}."   ("a pair of {type}" for jeans, trousers, shorts...)
then only styling:
    outerwear                      -> "Wear it open."    (default)  / "Wear it closed." (user)
    top with a full button front   -> "Wear it buttoned." (default) / "Wear it open."   (user)
    placket top (polo, henley...)  -> nothing, and no closure control (Keji 2026-12-17:
                                      placket closure shelved post-MVP)
    any top, its own step          -> "Wear it untucked."
    bottom with a chosen rise      -> "Wear it low on the hips." / "...at mid-rise." / "...high, ..."
Second step of an outfit:
    "Keep the {names} the person is already wearing exactly as it is."
    bottom over a top              -> "The top stays untucked over the waistband."
                                      / "Tuck the top into the waistband." (user chose tucked)

Defaults come from the wardrobe item only (category, item_type, closure_type, closure_extent),
never from the slot, so the same garment always gets the same words:
    closure_type none                         -> no closure control
    buttons / zip on outerwear                -> open
    buttons / zip, full, on a top             -> buttoned
    buttons / zip, placket                    -> PLACKET_DEFAULT ("off": no control)
    not checked yet                           -> type words: outerwear words -> open;
                                                 polo / henley / rugby -> none;
                                                 tees, sweaters -> none;
                                                 shirt / blouse / button-up -> buttoned

The user's own choices (garment["fit"], from the outfit item, B20b) replace the defaults where
the garment has a control: closure (buttoned / open), styling (untucked / tucked), rise.
  * closure goes in the garment's own step;
  * tuck goes in the BOTTOM's step (the top's own step always says untucked), so changing only
    the tuck re-uses the cached top-only step; a top alone ignores tuck;
  * rise goes in the bottom's step;
  * old values front_tuck / layered are treated as untucked.

PROMPT_VERSION and a hash of the exact text are part of the cache identity
(pipelines/tryon_pipeline._identity), so changing these words never serves a photo made with
the old ones. Bump it whenever the words change. p1 -> p2 makes every earlier render miss the
cache once: pieces show as not rendered until rendered again.
"""

import hashlib

PROMPT_VERSION = "p2"

_OPEN_WORDS = ("jacket", "cardigan", "overshirt", "shacket", "coat", "blazer", "bomber",
               "parka", "gilet", "kimono")
_TEE_WORDS = ("t-shirt", "tshirt", "t shirt", "tee", "sweatshirt", "undershirt", "tank")
_PLACKET_WORDS = ("polo", "henley", "rugby")
_BUTTON_WORDS = ("shirt", "blouse", "button-up", "button up", "button-down")
_PAIR_WORDS = ("jeans", "trousers", "pants", "shorts", "leggings", "chinos", "joggers", "slacks",
               "sweatpants", "cargos",
               # shoes never render today (tray only, tryon/slots), but keep the words right
               "sneakers", "trainers", "shoes", "boots", "sandals", "loafers", "heels", "slides",
               "slippers", "socks")


def _text(garment: dict) -> tuple[str, str]:
    cat = str(garment.get("category") or "").strip().lower()
    kind = str(garment.get("item_type") or "").strip().lower()
    return cat, kind


# Placket tops (polo, henley, rugby): "off" = no closure control and no closure words.
# The placket test failed (2026-12-15) and is shelved post-MVP; "buttoned" would bring it back.
PLACKET_DEFAULT: str | None = "off"


def closure_for(garment: dict) -> str | None:
    """Default closure: 'buttoned' / 'open' / None (no control for this garment)."""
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
        if extent == "placket":
            return "buttoned" if PLACKET_DEFAULT == "buttoned" else None
        # extent unknown: fall through to the type words
    return _closure_from_words(cat, kind)


def _closure_from_words(cat: str, kind: str) -> str | None:
    """From category + item_type when the front hasn't been checked."""
    if cat == "outerwear" or any(w in kind for w in _OPEN_WORDS):
        return "open"
    if cat != "top":
        return None
    if any(w in kind for w in _TEE_WORDS):
        return None
    if any(w in kind for w in _PLACKET_WORDS):
        return "buttoned" if PLACKET_DEFAULT == "buttoned" else None
    if any(w in kind for w in _BUTTON_WORDS):
        return "buttoned"
    return None


def _fit(garment: dict) -> dict:
    return garment.get("fit") or {}


def effective_closure(garment: dict) -> str | None:
    """The user's closure choice where the garment has a control, else the default."""
    default = closure_for(garment)
    if default is None:
        return None                              # no closure control: a saved choice is ignored
    chosen = _fit(garment).get("closure")
    return chosen if chosen in ("buttoned", "open") else default


def is_tucked(garment: dict) -> bool:
    """Only 'tucked' tucks; untucked / front_tuck / layered / nothing = untucked."""
    return _fit(garment).get("styling") == "tucked"


_RISE_WORDS = {
    "low": "low on the hips",
    "mid": "at mid-rise",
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


def _is_pair(garment: dict) -> bool:
    cat, kind = _text(garment)
    return any(w in kind for w in _PAIR_WORDS) or (cat == "bottom" and not kind)


def build_prompt(garment: dict, worn_before: list[dict] | None = None) -> str:
    """The instructions for one step. worn_before = garments already on the person
    (the earlier steps of the same outfit), which must stay exactly as they are."""
    cat, _ = _text(garment)
    name = _kind_words(garment)
    parts = [f"This garment is a pair of {name}." if _is_pair(garment) else f"This garment is a {name}."]

    closure = effective_closure(garment)
    if closure_for(garment) == "open":
        # a layer (outerwear, or a jacket / overshirt type): open by default (Keji 2026-12-17),
        # closed when the user picks Buttoned
        parts.append("Wear it open." if closure == "open" else "Wear it closed.")
    elif closure == "buttoned":
        parts.append("Wear it buttoned.")
    elif closure == "open":
        parts.append("Wear it open.")

    if cat == "top":
        parts.append("Wear it untucked.")
    elif cat == "bottom":
        rise = _fit(garment).get("rise")
        if rise in _RISE_WORDS:
            parts.append(f"Wear it {_RISE_WORDS[rise]}.")

    if worn_before:
        names = ", ".join(_kind_words(g) for g in worn_before)
        plural = len(worn_before) > 1 or _is_pair(worn_before[0])
        parts.append(f"Keep the {names} the person is already wearing exactly as "
                     f"{'they are' if plural else 'it is'}.")
        tops = [g for g in worn_before if _text(g)[0] == "top"]
        if cat == "bottom" and tops:
            if any(is_tucked(g) for g in tops):
                parts.append("Tuck the top into the waistband.")
            else:
                parts.append("The top stays untucked over the waistband.")
    return " ".join(parts)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def step_prompts(garments: list[dict]) -> list[str]:
    """The prompt of every step of an outfit, in render order."""
    return [build_prompt(g, garments[:i]) for i, g in enumerate(garments)]
