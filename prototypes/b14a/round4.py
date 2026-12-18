"""
CLOSET-CLEAN-1, B14a round 4 (2026-12-17): which model lays out Keji's REAL closet photos best?

Round 2 (Pinterest images + the Haggar shirt) gave no single winner: Keji's picks were Nano
Banana 2 x2, GPT Image 2.5 x2, Seedream x1 (CLOSET_CLEAN_1_PLAN_2026-12-15.md §0b). Round 4 runs
the SAME "lay it out flat" prompt (PROMPT_RESTAGE) on 5 of Keji's own closet photos, all three
models, one picture each, blind (X / Y / Z shuffled per garment). Display only: no renders, no
database or S3 writes; everything stays in prototypes/b14a/out/round4/ (git-ignored).

    python -m prototypes.b14a.round4 --list                 # $0: your closet tops / bottoms / dresses
    python -m prototypes.b14a.round4                        # $0: plan + the 5 inputs prepared
    python -m prototypes.b14a.round4 --yes                  # ~$0.98: 15 pictures, then the sheet
    python -m prototypes.b14a.round4 --items e398,6a53,...  # choose the 5 pieces (item_id prefixes)
    python -m prototypes.b14a.round4 --reveal               # $0: which model was X / Y / Z (after picking)

EXTRA MESSY PHOTOS (2026-12-18, Keji: "more clothes, messy and quite hard")
    Put your own photos in prototypes/b14a/in/round4/ (any name, .jpg / .jpeg / .png / .webp), e.g.
    hoodie_crossed.jpg. Nobody in the photo, no hands. Each is cut out exactly like a real upload
    (Bria at 1024 px + the B14-0 cut-out, ~$0.018) so only the garment is sent to the 3 models -
    never your room. They join the closet pieces in the same blind sheet.
    --items none   -> only your photos;   --no-files -> only closet pieces.

Privacy (as B14a): only the closet cut-out (garment pixels on white, B14-0) is sent to fal and
on to Google / OpenAI / ByteDance; X-Fal-Store-IO: 0; inline base64; nothing kept by fal.
Money: a picture already on disk is never paid again; every spend goes to out/spend.json.
Cap for round 4: B14a's total may reach $9.50 (was $6.50; $7.00 for the first 5 pieces,
raised 2026-12-18 for up to 10 more messy photos at ~$0.21 each - the plan line shows the exact sum).
"""

import argparse
import html
import io
import json
import random
import time
from pathlib import Path

from PIL import Image

from prototypes.b14a import clean_test as b

ROUND4_CAP_USD = 9.50
BRIA_USD = 0.018
FILES = b.IN / "round4"
EXTS = (".jpg", ".jpeg", ".png", ".webp")
DEFAULT_ITEMS = ["e398e450", "6a53c00f", "2a32b5bb", "70c9bb98", "3a46afa7"]
LABELS4 = ("X", "Y", "Z")
DIR = b.OUT / "round4"
INPUTS = DIR / "inputs"
SHEET = DIR / "index.html"


def _rows() -> list[dict]:
    from core.storage.supabase_client import supabase
    return b._db(supabase.table("closet_items")
                 .select("item_id, category, item_type, clean_image_url, cutout_url, photo_status, is_archived")
                 .eq("user_id", b.USER_ID).eq("is_archived", False).order("created_at", desc=True),
                 "the closet") or []


def _files() -> list[dict]:
    """Keji's own messy photos in in/round4/ -> pseudo rows (key = file stem, letters / digits / _)."""
    import re
    out = []
    if FILES.exists():
        for f in sorted(FILES.iterdir()):
            if f.suffix.lower() in EXTS:
                key = re.sub(r"[^a-z0-9_]", "_", f.stem.lower())[:24]
                out.append({"item_id": key, "item_type": f.stem, "file": f})
    return out


def _pick(prefixes: list[str]) -> list[dict]:
    if not prefixes:
        return []
    rows = _rows()
    out = []
    for p in prefixes:
        hit = next((r for r in rows if str(r["item_id"]).startswith(p)), None)
        if not hit:
            raise SystemExit(f"no closet piece starts with {p} (try --list)")
        if hit.get("photo_status") == "needs_new_photo":
            raise SystemExit(f"{p}: its photo has a person in it - it is never sent anywhere; pick another")
        out.append(hit)
    return out


def _gid(r: dict) -> str:
    return str(r["item_id"]) if r.get("file") else str(r["item_id"])[:8]


def _prepare(rows: list[dict], yes: bool) -> int:
    """Writes inputs/<id>.jpg = exactly what the 3 models get. Returns photos still needing a
    paid cut-out (only made with --yes)."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    pending = 0
    for r in rows:
        dest = INPUTS / f"{_gid(r)}.jpg"
        if dest.exists():
            continue
        if r.get("file"):
            if not yes:
                pending += 1
                continue
            from workers.wardrobe.background import remove_background
            from workers.wardrobe.cutout import make_cutout
            raw = r["file"].read_bytes()
            cut = make_cutout(raw, remove_background(raw, crop=False, send_side=1024))
            b._charge(f"b14a round4 cut-out {_gid(r)}", BRIA_USD)
            dest.write_bytes(b._jpeg(b._on_white(cut["bytes"])))
            print(f"  {_gid(r)}: cut out")
        else:
            src = r.get("cutout_url") or r["clean_image_url"]
            dest.write_bytes(b._jpeg(b._on_white(b._download(src, f"{r['item_type']} cut-out"))))
    return pending


def _key(rows: list[dict]) -> dict:
    key = b._load_key()
    r4 = key.setdefault("round4", {})
    rng = random.Random(20261217)
    for r in rows:
        g = _gid(r)
        models = list(b.MODELS)
        rng.shuffle(models)
        r4.setdefault(g, dict(zip(LABELS4, models)))
    b.KEY.write_text(json.dumps(key, indent=2))
    return key


def _sheet(rows: list[dict], key: dict) -> None:
    trs = []
    for r in rows:
        g = _gid(r)
        cells = [f'<td><b>{html.escape(str(r["item_type"]))}</b> ({g})<img src="inputs/{g}.jpg">'
                 f'<div>your closet picture today</div></td>']
        for lab in LABELS4:
            f = DIR / f"{g}_{lab}.png"
            cells.append(f'<td><b>{lab}</b>' + (f'<img src="{f.name}">' if f.exists() else '<div>not made</div>')
                         + '</td>')
        trs.append("<tr>" + "".join(cells) + "</tr>")
    SHEET.write_text(
        "<!doctype html><meta charset=utf-8><title>B14a round 4</title>"
        "<style>body{font-family:sans-serif;margin:16px}td{vertical-align:top;padding:6px;text-align:center}"
        "img{display:block;max-height:420px;max-width:300px;border:1px solid #ddd;background:#fff;margin:4px auto}"
        "</style><h2>Round 4: your real closet photos, laid out flat (blind)</h2>"
        "<p>For each piece pick the best of X / Y / Z, or say <b>none</b>. Check: front-facing and neat; "
        "same garment (lengths, fit, collar, buttons, label); nothing invented; looks like a real photo, "
        "not 3D or AI-made.</p><table>" + "".join(trs) + "</table>", encoding="utf-8")


def _list() -> None:
    for r in _rows():
        if str(r.get("category")) in ("top", "bottom", "dress", "outerwear"):
            flag = "  (person in photo: can't be used)" if r.get("photo_status") == "needs_new_photo" else ""
            print(f"  {str(r['item_id'])[:8]}  {r['category']:9} {r['item_type']}{flag}")


def run(prefixes: list[str], yes: bool, with_files: bool = True) -> None:
    rows = _pick(prefixes) + (_files() if with_files else [])
    if not rows:
        raise SystemExit("nothing to test: no --items and no photos in " + str(FILES))
    pending = _prepare(rows, yes=False)
    key = _key(rows)
    todo = [(r, lab) for r in rows for lab in LABELS4 if not (DIR / f"{_gid(r)}_{lab}.png").exists()]
    cost = sum(b.MODELS[key["round4"][_gid(r)][lab]]["usd"] for r, lab in todo) + pending * BRIA_USD
    print(f"Round 4: {len(rows)} pieces x 3 models. Still to make: {len(todo)} pictures"
          f"{f' + {pending} cut-outs' if pending else ''}, ~${cost:.2f}. "
          f"B14a spent so far ${b._spent():.2f} (cap ${ROUND4_CAP_USD:.2f}).")
    for r in rows:
        print(f"  {_gid(r):24}  {r['item_type']}{'  (your photo)' if r.get('file') else ''}")
    print(f"Inputs (exactly what the models get): {INPUTS}")
    if not yes:
        print("plan only - run again with --yes to spend")
        return
    if not b._env_value("FAL_KEY"):
        raise SystemExit("FAL_KEY not found in .env.")
    if b._spent() + cost > ROUND4_CAP_USD:
        raise SystemExit(f"STOP: this run (~${cost:.2f}) would pass the cap (${ROUND4_CAP_USD:.2f}).")
    _prepare(rows, yes=True)
    setup = {}
    for model, m in b.MODELS.items():
        props = b._schema_props(m["endpoint"])
        setup[model] = (props, b._fit_args(model, props)[0])
    for r, lab in todo:
        g = _gid(r)
        model = key["round4"][g][lab]
        usd = b.MODELS[model]["usd"]
        if b._spent() + usd > ROUND4_CAP_USD:
            print(f"STOP: cap reached (${b._spent():.2f} of ${ROUND4_CAP_USD:.2f}).")
            break
        props, args = setup[model]
        t0 = time.time()
        try:
            img = b._fal_clean(model, args, props, (INPUTS / f"{g}.jpg").read_bytes(), 1, b.PROMPT_RESTAGE)
            b._charge(f"b14a round4 {model} {g}", usd)
            Image.open(io.BytesIO(img)).save(DIR / f"{g}_{lab}.png", format="PNG")
            print(f"  {g} {lab}: done in {time.time() - t0:.0f} s")
        except Exception as exc:
            print(f"  {g} {lab}: FAILED - {exc}")
    _sheet(rows, key)
    print(f"\nB14a spent ${b._spent():.2f}. Open the sheet: {SHEET}")
    print("Tell the backend chat your pick per piece (X / Y / Z or none), then run --reveal.")


def reveal() -> None:
    r4 = b._load_key().get("round4") or {}
    if not r4:
        raise SystemExit("round 4 hasn't run yet")
    for g, labels in r4.items():
        print(f"  {g}  " + "   ".join(f"{lab} = {m}" for lab, m in labels.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default=",".join(DEFAULT_ITEMS))
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--reveal", action="store_true")
    ap.add_argument("--no-files", action="store_true", help="leave out the photos in in/round4/")
    args = ap.parse_args()
    if args.list:
        _list(); return
    if args.reveal:
        reveal(); return
    items = [] if args.items.strip().lower() == "none" else [p.strip() for p in args.items.split(",") if p.strip()]
    run(items, args.yes, with_files=not args.no_files)


if __name__ == "__main__":
    main()
