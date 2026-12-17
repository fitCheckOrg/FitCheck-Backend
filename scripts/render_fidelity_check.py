"""
Render fidelity check 1c (2026-12-17, RENDER_FIDELITY_1A_2026-12-17.md §7). PAID: ≤ 6 FASHN credits.

Re-renders the garments whose colour changed most, two ways, OUTSIDE the render cache
(nothing in the app changes, no render rows are written):
    A  generation_mode "quality", the long p1 prompt         (FASHN docs: 2 credits at 1k)
    B  generation_mode "balanced", a SHORT prompt          (FASHN docs: 1 credit at 1k)
       "This garment is a <type>. Wear it untucked."   (styling only, as FASHN describes the prompt)
and measures each like scripts/render_fidelity_probe.py (dL, dE, dC, width) next to today's
render of the same garment.

It also answers "what does FASHN really charge per render?": it reads the FASHN balance
before and after every render and prints the difference.

    python -m scripts.render_fidelity_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7          (plan only, free)
    python -m scripts.render_fidelity_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7 --yes    (spends)
Options: --garments d7256fcb,42b7a010   --variants A,B   --max-credits 6

Output (git-ignored): scripts/out/fidelity/check/  (PNGs, sheets, results.csv)
"""

import argparse
import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core.storage.supabase_client import supabase
from pipelines.fashn_credits import fetch_balance
from scripts.render_fidelity_probe import (_changed_area, _chroma, _closure_label, _garment_colour,
                                           _image, _mean, _sheet)
from tryon.max_prompt_p1 import build_prompt   # variant A = the long p1 prompt (frozen copy)
from tryon.vto_renderer import FashnMaxRenderer

OUT = Path("scripts/out/fidelity/check")
DOC_CREDITS = {"A": 2, "B": 1}               # FASHN docs, Try-On Max at 1k
DEFAULT_GARMENTS = "d7256fcb,42b7a010"       # red polo -> maroon; vivid green graphic polo


def _short_prompt(g: dict) -> str:
    kind = str(g.get("item_type") or "garment").strip().lower()
    text = f"This garment is a {kind}."
    if str(g.get("category") or "").lower() == "top":
        text += " Wear it untucked."
    return text


def _measure(ref, avatar: Image.Image, render: Image.Image) -> dict:
    mask, lab_r, lab_a = _changed_area(avatar, render)
    if mask is None:
        return {"dL": "", "dE": "", "dC": "", "width": "", "note": "garment area not found"}
    got = _mean(lab_r, mask)
    return {"dL": round(float(got[0] - ref[0]), 1),
            "dE": round(float(np.linalg.norm(got - ref)), 1),
            "dC": round(_chroma(got) - _chroma(ref), 1),
            "width": round(float(np.ptp(np.where(mask.any(axis=0))[0]) + 1) / mask.shape[1], 3),
            "note": ""}


def _balance() -> float | None:
    try:
        return float(fetch_balance())
    except Exception as exc:
        print(f"    (couldn't read the FASHN balance: {exc})")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--garments", default=DEFAULT_GARMENTS)
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--max-credits", type=int, default=6)
    ap.add_argument("--yes", action="store_true", help="really render (spends FASHN credits)")
    args = ap.parse_args()
    prefixes = [p.strip() for p in args.garments.split(",") if p.strip()]
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip().upper() in DOC_CREDITS]

    items = supabase.table("closet_items").select(
        "item_id, category, item_type, closure_type, closure_extent, clean_image_url, image_hash")\
        .eq("user_id", args.user).execute().data or []
    garments = [g for p in prefixes for g in items if str(g["item_id"]).startswith(p)]
    if len(garments) != len(prefixes):
        print(f"Found {len(garments)} of {len(prefixes)} garments: {[g['item_id'][:8] for g in garments]}")
        return 1
    av = supabase.table("avatars").select("avatar_id, avatar_version, original_photo_url")\
        .eq("user_id", args.user).limit(1).execute().data
    if not av:
        print("No avatar for this user.")
        return 1
    av = av[0]

    planned = sum(DOC_CREDITS[v] for v in variants) * len(garments)
    print(f"Plan: {len(garments)} garment(s) x variants {variants} = {len(garments) * len(variants)} render(s), "
          f"about {planned} FASHN credit(s) by FASHN's docs (cap {args.max_credits}).")
    for g in garments:
        print(f"  {g['item_id'][:8]} {g['item_type']}")
        print(f"    A prompt: the long p1 prompt ({len(build_prompt(g))} characters)")
        print(f"    B prompt: \"{_short_prompt(g)}\"")
    if planned > args.max_credits:
        print("Over the cap: nothing rendered.")
        return 1
    if not args.yes:
        print("\nNothing spent. Add --yes to render.")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    avatar = _image(av["original_photo_url"])
    if avatar is None:
        print("Couldn't read the avatar photo.")
        return 1
    renderers = {"A": FashnMaxRenderer(mode="quality"), "B": FashnMaxRenderer(mode="balanced")}
    rows = []
    for g in garments:
        short = g["item_id"][:8]
        cut = _image(g["clean_image_url"])
        ref, sent = _garment_colour(cut)
        panels = [sent]

        # today's render of this garment (default closure), for comparison - free
        cur = supabase.table("tryon_renders").select("s3_key, renderer_version, created_at")\
            .eq("user_id", args.user).eq("garment_id", g["item_id"]).eq("model", "tryon-max")\
            .eq("status", "completed").eq("avatar_id", av["avatar_id"])\
            .eq("avatar_version", av["avatar_version"]).like("asset_revision", "md5:%")\
            .order("created_at", desc=True).limit(10).execute().data or []
        cur = [r for r in cur if r.get("s3_key") and _closure_label(g, r["renderer_version"])
               not in ("open", "tucked", "other-prompt")]
        if cur:
            today = _image(cur[0]["s3_key"])
            if today is not None:
                panels.append(today)
                rows.append({"garment": short, "variant": "today (balanced, long prompt)",
                             "credits_charged": "", "seconds": "", **_measure(ref, avatar, today)})

        for v in variants:
            prompt = build_prompt(g) if v == "A" else _short_prompt(g)
            before = _balance()
            t0 = time.time()
            try:
                png = renderers[v].render(avatar, cut, "tops", prompt)
            except Exception as exc:
                print(f"  {short} {v}: FAILED - {exc}")
                continue
            secs = round(time.time() - t0, 1)
            time.sleep(3)
            after = _balance()
            charged = round(before - after, 2) if before is not None and after is not None else ""
            path = OUT / f"{short}_{v}.png"
            path.write_bytes(png)
            img = Image.open(io.BytesIO(png))
            panels.append(img)
            m = _measure(ref, avatar, img)
            label = "A (quality, long prompt)" if v == "A" else "B (balanced, short prompt)"
            rows.append({"garment": short, "variant": label, "credits_charged": charged, "seconds": secs, **m})
            print(f"  {short} {label}: {secs} s, charged {charged} credit(s), dE {m['dE']} dC {m['dC']} width {m['width']}")
        _sheet(panels, OUT / f"sheet_{short}.jpg")

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["garment", "variant", "credits_charged", "seconds",
                                          "dL", "dE", "dC", "width", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'garment':9} {'variant':30} {'credits':>7} {'dL':>6} {'dE':>6} {'dC':>6} {'width':>6}")
    for r in rows:
        print(f"{r['garment']:9} {r['variant']:30} {str(r['credits_charged']):>7} {str(r['dL']):>6} "
              f"{str(r['dE']):>6} {str(r['dC']):>6} {str(r['width']):>6}  {r['note']}")
    print(f"\nSheets: {OUT}  (garment sent | today's render | A | B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
