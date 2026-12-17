"""
Short-prompt check across garment kinds (2026-12-17, RENDER_FIDELITY_1A_2026-12-17.md §9.3).
PAID: ≤ 8 FASHN credits (balanced 1k = 1 credit per render, measured 2026-12-17).

Check 1c (two polos) showed a SHORT, styling-only prompt did as well as our long rule list
(right hem, right logo) at half the price. Before switching every garment to it, this renders
other kinds of garment with the candidate short prompt only, OUTSIDE the render cache (nothing
in the app changes, no render rows are written):
    * each picked single garment (jeans, wide-leg jeans, the white dress shirt, a button-up
      shirt, the turtleneck; a dress / jacket too if the closet has one)   - 1 credit each
    * one top + bottom outfit, the second piece drawn on the first render  - 2 credits
and measures each like the probe (dL, dE, dC, width), next to today's render of the same
garment where one exists. The FASHN balance is read before / after each render.

The candidate prompt (short_prompt below) is what would replace tryon/max_prompt.build_prompt
if Keji approves (ADOPTED 2026-12-17 as p2 in tryon/max_prompt.py; this copy stays as it was run): "This garment is a <type>." plus only styling words - untucked, buttoned
(full button front), open (jackets), tuck / rise in outfits - and, for the second piece of an
outfit, "keep what the person is already wearing".

    python -m scripts.render_short_prompt_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7          (plan, free)
    python -m scripts.render_short_prompt_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7 --yes    (spends)
Options: --max-credits 8   --singles id1,id2 (item_id prefixes, instead of the automatic pick)
         --outfit topid,bottomid

Output (git-ignored): scripts/out/fidelity/short/  (PNGs, sheets, results.csv)
"""

import argparse
import csv
import io
import sys
import time
from pathlib import Path

from PIL import Image

from core.storage.supabase_client import supabase
from scripts.render_fidelity_check import _balance, _measure
from scripts.render_fidelity_probe import _closure_label, _garment_colour, _image, _sheet
from tryon.max_prompt import _kind_words, _text, is_tucked
from tryon.vto_renderer import FashnMaxRenderer

OUT = Path("scripts/out/fidelity/short")
PAIR_WORDS = ("jeans", "trousers", "pants", "shorts", "leggings", "chinos", "joggers", "slacks")
# automatic pick: first match of each, in this order (item_type words)
SINGLE_PICKS = [("bottom", ("wide",)), ("bottom", ("jeans",)), ("top", ("dress shirt",)),
                ("top", ("button-up", "button up", "button-down")), ("top", ("turtleneck", "sweater")),
                ("outerwear", ()), ("dress", ())]
_RISE = {"low": "low on the hips", "mid": "at mid-rise", "high": "high, at the natural waist"}


def short_prompt(g: dict, worn_before: list[dict] | None = None) -> str:
    """The candidate prompt: what the garment is + styling only (FASHN: the prompt is for
    'how the product is worn or minor styling changes')."""
    cat, kind = _text(g)
    name = _kind_words(g)
    if any(w in kind for w in PAIR_WORDS):
        parts = [f"This garment is a pair of {name}."]
    else:
        parts = [f"This garment is a {name}."]
    ctype = str(g.get("closure_type") or "").lower()
    extent = str(g.get("closure_extent") or "").lower()
    if cat == "outerwear":
        parts.append("Wear it open.")
    elif cat == "top" and ctype in ("buttons", "zip") and extent == "full":
        parts.append("Wear it buttoned.")
    if cat == "top":
        parts.append("Wear it untucked.")
    elif cat == "bottom":
        rise = (g.get("fit") or {}).get("rise")
        if rise in _RISE:
            parts.append(f"Wear it {_RISE[rise]}.")
    if worn_before:
        names = ", ".join(_kind_words(w) for w in worn_before)
        parts.append(f"Keep the {names} the person is already wearing exactly as it is.")
        if cat == "bottom" and any(_text(w)[0] == "top" for w in worn_before):
            tucked = any(is_tucked(w) for w in worn_before if _text(w)[0] == "top")
            parts.append("Tuck the top in." if tucked else "The top stays untucked over the waistband.")
    return " ".join(parts)


def _usable(items: list[dict]) -> list[dict]:
    return [g for g in items if g.get("photo_status") != "needs_new_photo"
            and "GARMENT_MULTIPLE" not in (g.get("photo_issues") or [])
            and not g.get("is_archived")]


def _pick(items: list[dict], cat: str, words: tuple, taken: set) -> dict | None:
    for g in items:
        c, kind = _text(g)
        if c == cat and str(g["item_id"]) not in taken and (not words or any(w in kind for w in words)):
            return g
    return None


def _today(user: str, g: dict, av: dict) -> Image.Image | None:
    rows = supabase.table("tryon_renders").select("s3_key, renderer_version")\
        .eq("user_id", user).eq("garment_id", g["item_id"]).eq("model", "tryon-max")\
        .eq("status", "completed").eq("avatar_id", av["avatar_id"])\
        .eq("avatar_version", av["avatar_version"]).like("asset_revision", "md5:%")\
        .order("created_at", desc=True).limit(10).execute().data or []
    rows = [r for r in rows if r.get("s3_key")
            and _closure_label(g, r["renderer_version"]) not in ("open", "tucked", "other-prompt")]
    return _image(rows[0]["s3_key"]) if rows else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--max-credits", type=int, default=8)
    ap.add_argument("--singles", default="")
    ap.add_argument("--outfit", default="")
    ap.add_argument("--yes", action="store_true", help="really render (spends FASHN credits)")
    args = ap.parse_args()

    items = _usable(supabase.table("closet_items").select(
        "item_id, category, item_type, closure_type, closure_extent, clean_image_url, image_hash, "
        "photo_status, photo_issues, is_archived").eq("user_id", args.user)
        .order("created_at", desc=True).execute().data or [])
    by_prefix = lambda p: next((g for g in items if str(g["item_id"]).startswith(p.strip())), None)

    if args.singles:
        singles = [by_prefix(p) for p in args.singles.split(",") if p.strip()]
    else:
        singles, taken = [], set()
        for cat, words in SINGLE_PICKS:
            g = _pick(items, cat, words, taken)
            if g:
                singles.append(g)
                taken.add(str(g["item_id"]))
    if args.outfit:
        top, bottom = (by_prefix(p) for p in args.outfit.split(","))
    else:
        top = next((g for g in items if _text(g)[0] == "top" and "polo" in _text(g)[1]
                    and str(g["item_id"]).startswith("2a32b5bb")), None) \
            or next((g for g in items if _text(g)[0] == "top" and "polo" in _text(g)[1]), None)
        bottom = next((g for g in singles if _text(g)[0] == "bottom"), None)
    if any(g is None for g in singles) or top is None or bottom is None:
        print("Couldn't find every garment (check the ids).")
        return 1

    credits = len(singles) + 2
    print(f"Plan: {len(singles)} single garment(s) + 1 outfit (2 steps) = {credits} render(s), "
          f"{credits} FASHN credit(s) at balanced 1k (cap {args.max_credits}).")
    for g in singles:
        print(f"  single  {g['item_id'][:8]} {g['item_type']:24} \"{short_prompt(g)}\"")
    print(f"  outfit  {top['item_id'][:8]} {top['item_type']:24} \"{short_prompt(top)}\"")
    print(f"     +    {bottom['item_id'][:8]} {bottom['item_type']:24} \"{short_prompt(bottom, [top])}\"")
    missing = [k for k in ("outerwear", "dress") if not any(_text(g)[0] == k for g in singles)]
    if missing:
        print(f"  (no {' / '.join(missing)} in this closet: not tested)")
    if credits > args.max_credits:
        print("Over the cap: nothing rendered.")
        return 1
    if not args.yes:
        print("\nNothing spent. Add --yes to render.")
        return 0

    av = supabase.table("avatars").select("avatar_id, avatar_version, original_photo_url")\
        .eq("user_id", args.user).limit(1).execute().data[0]
    avatar = _image(av["original_photo_url"])
    renderer = FashnMaxRenderer(mode="balanced")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def render(person, g, prompt, label):
        before = _balance()
        t0 = time.time()
        try:
            png = renderer.render(person, _image(g["clean_image_url"]), "tops", prompt)
        except Exception as exc:
            print(f"  {label}: FAILED - {exc}")
            return None, "", ""
        secs = round(time.time() - t0, 1)
        time.sleep(3)
        after = _balance()
        charged = round(before - after, 2) if before is not None and after is not None else ""
        return Image.open(io.BytesIO(png)), charged, secs

    for g in singles:
        short = g["item_id"][:8]
        ref, sent = _garment_colour(_image(g["clean_image_url"]))
        panels = [sent]
        today = _today(args.user, g, av)
        if today is not None:
            panels.append(today)
            rows.append({"garment": short, "type": g["item_type"], "variant": "today (long prompt)",
                         "credits_charged": "", "seconds": "", **_measure(ref, avatar, today)})
        img, charged, secs = render(avatar, g, short_prompt(g), f"{short} short")
        if img is None:
            continue
        img.save(OUT / f"{short}_short.png")
        panels.append(img)
        m = _measure(ref, avatar, img)
        rows.append({"garment": short, "type": g["item_type"], "variant": "short prompt",
                     "credits_charged": charged, "seconds": secs, **m})
        print(f"  {short} {g['item_type']}: {secs} s, charged {charged}, dE {m['dE']} width {m['width']}")
        _sheet(panels, OUT / f"sheet_{short}.jpg")

    # outfit: the top on the avatar, then the bottom on that render
    t_short, b_short = top["item_id"][:8], bottom["item_id"][:8]
    step1, c1, s1 = render(avatar, top, short_prompt(top), f"outfit step 1 {t_short}")
    if step1 is not None:
        step1.save(OUT / f"outfit_{t_short}_step1.png")
        ref_t, sent_t = _garment_colour(_image(top["clean_image_url"]))
        rows.append({"garment": t_short, "type": top["item_type"], "variant": "outfit step 1 (top)",
                     "credits_charged": c1, "seconds": s1, **_measure(ref_t, avatar, step1)})
        step2, c2, s2 = render(step1, bottom, short_prompt(bottom, [top]), f"outfit step 2 {b_short}")
        if step2 is not None:
            step2.save(OUT / f"outfit_{b_short}_step2.png")
            ref_b, sent_b = _garment_colour(_image(bottom["clean_image_url"]))
            rows.append({"garment": b_short, "type": bottom["item_type"], "variant": "outfit step 2 (bottom)",
                         "credits_charged": c2, "seconds": s2, **_measure(ref_b, step1, step2)})
            _sheet([sent_t, sent_b, step1, step2], OUT / "sheet_outfit.jpg")
        print(f"  outfit: step 1 charged {c1}, step 2 charged {c2 if step1 is not None else '-'}")

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["garment", "type", "variant", "credits_charged", "seconds",
                                          "dL", "dE", "dC", "width", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'garment':9} {'type':20} {'variant':24} {'credits':>7} {'dL':>6} {'dE':>6} {'dC':>6} {'width':>6}")
    for r in rows:
        print(f"{r['garment']:9} {str(r['type'])[:20]:20} {r['variant']:24} {str(r['credits_charged']):>7} "
              f"{str(r['dL']):>6} {str(r['dE']):>6} {str(r['dC']):>6} {str(r['width']):>6}  {r['note']}")
    print(f"\nSheets: {OUT}  (single: garment sent | today's render | short prompt;"
          f"  outfit: top | bottom | step 1 | step 2)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
