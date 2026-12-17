"""p2 try-on instructions (RENDER_PROMPT_P2_PLAN_2026-12-17.md). Offline, no network, no cost.

    python -m tests.tryon_prompt.test_max_prompt      (or: python -m pytest tests/tryon_prompt -q)
"""
from tryon import max_prompt as mp
from tryon import max_prompt_p1 as p1


def G(cat, kind, ctype=None, extent=None, **fit):
    g = {"category": cat, "item_type": kind, "closure_type": ctype, "closure_extent": extent}
    if fit:
        g["fit"] = fit
    return g


SHIRT = G("top", "dress shirt", "buttons", "full")
POLO = G("top", "polo shirt", "buttons", "placket")
POLO_UNCHECKED = G("top", "polo shirt")
TEE = G("top", "t-shirt", "none")
TURTLENECK = G("top", "turtleneck sweater", "none")
JACKET = G("outerwear", "jacket", "zip", "full")
JEANS = G("bottom", "wide-leg jeans")
SKIRT = G("bottom", "skirt")
DRESS = G("dress", "dress")


# ---- the words, exactly as tested in the short-prompt checks (1c / 1d) -------------------
def test_tested_words_unchanged():
    assert mp.build_prompt(SHIRT) == "This garment is a dress shirt. Wear it buttoned. Wear it untucked."
    assert mp.build_prompt(JACKET) == "This garment is a jacket. Wear it open."
    assert mp.build_prompt(JEANS) == "This garment is a pair of wide-leg jeans."
    assert mp.build_prompt(TURTLENECK) == "This garment is a turtleneck sweater. Wear it untucked."
    assert mp.build_prompt(POLO) == "This garment is a polo shirt. Wear it untucked."
    assert mp.build_prompt(JEANS, [POLO]) == (
        "This garment is a pair of wide-leg jeans. Keep the polo shirt the person is already "
        "wearing exactly as it is. The top stays untucked over the waistband.")


def test_user_choices():
    assert mp.build_prompt({**SHIRT, "fit": {"closure": "open"}}) == \
        "This garment is a dress shirt. Wear it open. Wear it untucked."
    assert mp.build_prompt({**JACKET, "fit": {"closure": "buttoned"}}) == \
        "This garment is a jacket. Wear it closed."
    assert mp.build_prompt({**JEANS, "fit": {"rise": "high"}}) == \
        "This garment is a pair of wide-leg jeans. Wear it high, at the natural waist."
    tucked_top = {**SHIRT, "fit": {"styling": "tucked"}}
    assert mp.build_prompt(JEANS, [tucked_top]).endswith("Tuck the top into the waistband.")
    # a top's own step always says untucked; tuck lives in the bottom's step
    assert mp.build_prompt(tucked_top).endswith("Wear it untucked.")
    # old values render as untucked
    assert mp.build_prompt(JEANS, [{**SHIRT, "fit": {"styling": "front_tuck"}}]).endswith(
        "The top stays untucked over the waistband.")


def test_other_kinds():
    assert mp.build_prompt(TEE) == "This garment is a t-shirt. Wear it untucked."
    assert mp.build_prompt(SKIRT) == "This garment is a skirt."
    assert mp.build_prompt(DRESS) == "This garment is a dress."
    assert mp.build_prompt(G("bottom", "")) == "This garment is a pair of bottoms."
    assert mp.build_prompt(G("outerwear", "")) == "This garment is a jacket. Wear it open."
    assert mp.build_prompt(G("shoes", "sneakers")) == "This garment is a pair of sneakers."
    # top step on a bottom: plural "they are", no tuck sentence
    assert mp.build_prompt(SHIRT, [JEANS]).endswith("Keep the wide-leg jeans the person is already wearing exactly as they are.")


# ---- placket tops: no closure, no control -------------------------------------------------
def test_placket_has_no_closure_control():
    for g in (POLO, POLO_UNCHECKED, G("top", "henley"), G("top", "rugby shirt")):
        assert mp.closure_for(g) is None, g
        assert mp.fit_defaults(g, "top")["closure"] is None
        assert "button" not in mp.build_prompt(g).lower()
    # a closure saved earlier on a polo outfit is ignored
    assert mp.build_prompt({**POLO, "fit": {"closure": "buttoned"}}) == mp.build_prompt(POLO)
    assert mp.build_prompt({**POLO, "fit": {"closure": "open"}}) == mp.build_prompt(POLO)


def test_defaults_for_the_app():
    assert mp.fit_defaults(SHIRT, "top") == {"closure": "buttoned", "styling": "untucked", "rise": None}
    assert mp.fit_defaults(JACKET, "outerwear")["closure"] == "open"
    assert mp.fit_defaults(TEE, "top")["closure"] is None
    assert mp.fit_defaults(JEANS, "bottom") == {"closure": None, "styling": None, "rise": None}
    assert mp.fit_defaults(None) == {"closure": None, "styling": None, "rise": None}
    # unchecked front: type words
    assert mp.closure_for(G("top", "button-up shirt")) == "buttoned"
    assert mp.closure_for(G("top", "overshirt")) == "open"
    assert mp.closure_for(G("top", "sweater")) is None


# ---- cache identity ------------------------------------------------------------------------
def test_version_and_hash_change_from_p1():
    assert mp.PROMPT_VERSION == "p2" and p1.PROMPT_VERSION == "p1"
    for g in (SHIRT, JACKET, JEANS, POLO, TURTLENECK):
        assert mp.prompt_hash(mp.build_prompt(g)) != p1.prompt_hash(p1.build_prompt(g))


def test_same_garment_same_words():
    a = mp.step_prompts([POLO, JEANS])
    b = mp.step_prompts([dict(POLO), dict(JEANS)])
    assert a == b and len(a) == 2
    assert a[0] == mp.build_prompt(POLO)                # step 1 = the single render (cache re-use)


def test_p1_frozen_copy_still_long():
    assert "Show only the front of the garment" in p1.build_prompt(SHIRT)
    assert p1.closure_for(POLO_UNCHECKED) == "buttoned"     # p1 behaviour kept for old renders


if __name__ == "__main__":          # without pytest: python -m tests.tryon_prompt.test_max_prompt
    import sys
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
