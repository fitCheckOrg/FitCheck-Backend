"""
Try-On Studio B14a (2026-11-28): which AI model cleans garment photos without
changing the garment?

Run from the FitCheckAI folder (venv active):

    python -m prototypes.b14a.clean_test --dry-run      # $0: checks + prepares the 4 inputs
    python -m prototypes.b14a.clean_test --clean        # ~$1.56 on fal: 24 cleaned pictures
    python -m prototypes.b14a.clean_test --render tee=A1 polo=B2 jeans=C1 shirt=A2
                                                         # ~$0.60 FASHN: before / after renders
    python -m prototypes.b14a.clean_test --reveal       # $0: which model was A / B / C (after scoring)
    python -m prototypes.b14a.clean_test --restage      # ~$0.39: round 2, rumpled shirt laid out flat

ROUND 2, RESTAGE (Keji, 2026-12-01)
    Round 1 kept the garment's angle and only softened creases ("same side and angle"), so a
    rumpled, folded shirt stayed rumpled and folded. Keji's vision: the AI should LAY THE GARMENT
    OUT, front-facing, sleeves spread, presentable, while keeping its real details (sleeve and
    body length, collar, cuffs, buttons, label, fit). --restage sends the Pinterest shirt (or the
    garments named after it, e.g. --restage shirt polo) to the 3 models x 2 attempts with that
    prompt, blind again (R-labels, shuffled separately). Pictures in out/restage/; render one with
    --render shirt=RC1 (R + label + attempt).

ROUND 3, RENDERER TEST (Keji, 2026-12-04)
    Round 2 showed: AI-cleaned pictures make renders too clean / 3D (Keji: "natural over perfect"),
    and FASHN v1.6 puts the BACK of a garment at the front (the higher back neckline / inside back
    waistband that a flat garment shows above the front one), changes silhouettes, opens buttoned
    shirts. Round 3 uses the ORIGINAL pictures (no clean-up) and compares, per garment:
      before   FASHN v1.6 (the round-2 "before" render, reused - not paid again)
      max      FASHN Try-On Max, balanced 1k (2 credits), with a prompt: front only, never the
               inside / back, buttoned if it has buttons, keep shape / length / texture
      fixv16   a tiny AI fix of the original picture (Nano Banana 2 on fal: ONLY the visible
               inside-back area removed, nothing else touched) -> FASHN v1.6
        python -m prototypes.b14a.clean_test --renderer-test           # shirt + extras, ~$1.55
        python -m prototypes.b14a.clean_test --renderer-test shirt 3   # only some
    FAST CHECK: Try-On Max in "fast" mode costs 1 credit, the same as v1.6. Same prompt, same garments:
        python -m prototypes.b14a.clean_test --max-fast                # shirt + extras, ~$0.38
    -> out/renders/<g>_maxfast.png, shown next to the balanced Max render.
    Pictures: out/round3/ (fixed pictures), out/renders/<g>_max.png, <g>_fixv16.png.

EXTRA MESSY GARMENTS (round 2 only, 2026-12-02)
    Put more messy garment images in prototypes/b14a/in/ named by type:
        top_<name>.jpg   bottom_<name>.jpg   dress_<name>.jpg     (also .png / .webp)
    e.g. top_hoodie.jpg, bottom_chinos.jpg. <name> = letters / digits only; it becomes the key
    (--render chinos=RB1). They are NOT cut out with remove.bg (saves the free allowance): the image
    goes as it is (shrunk to 1536 px) and the prompt removes the background. --dry-run prepares them,
    --restage runs everything not made yet (shirt + extras). Round 1 stays the original 4.

THE 4 GARMENTS
    tee    black tee          plain dark garment: the black must stay the same black
    polo   pink striped polo  stripes, collar, buttons, logo place
    jeans  white jeans        the boxer waistband is PART OF THE DESIGN (Keji): must be kept
    shirt  Pinterest shirt    put the image in prototypes/b14a/in/ named shirt.jpg (or .png / .webp):
                              rumpled, ideally patterned, garment only, nobody wearing it

THE 3 MODELS (all on fal, one FAL_KEY)
    nano-banana-2      fal-ai/nano-banana-2/edit                (Google)     $0.08
    gpt-image-2.5      openai/gpt-image-2.5/flare/edit          (OpenAI)     ~$0.07
    seedream-5-lite    fal-ai/bytedance/seedream/v5/lite/edit   (ByteDance)  $0.035
    Each garment x each model x 2 attempts = 24 pictures.

PRIVACY (Keji's rules)
    * Only garment pictures go to fal (and on to Google / OpenAI / ByteDance). For the closet
      garments that is the B14-0 cut-out flattened on white, so no room / bed / person in the
      background is ever sent. --dry-run saves exactly what will be sent in out/inputs/ so you
      can look first.
    * Pictures are sent inside the request (base64), never uploaded to fal's storage.
    * Every fal request carries X-Fal-Store-IO: 0 (not kept in fal's request history) and
      asks fal to delete any output file after 1 hour; sync_mode returns the picture inline.
    * Your avatar photo only goes to FASHN (already authorised), only in --render.
    * Nothing is written to the database, S3 or the live render cache.
      Everything stays in prototypes/b14a/out/ (git-ignored).

MONEY
    Safe to re-run: a picture already on disk is never paid for again.
    Every spend is written to out/spend.json; the whole test stops at SPEND_CAP_USD ($3).

SCORING
    out/index.html is a blind score sheet: per garment the 3 models are shuffled and hidden as
    A / B / C (attempts 1 and 2). The answer key is out/key.json: don't open it until you've
    scored. Tick each check; a picture passes only with all 6 ticked.
"""

import argparse
import base64
import html
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import requests
from PIL import Image

USER_ID = "15bacab3-5873-401b-9c9a-52f8b3eeeaf7"      # Keji
GARMENTS = {                                         # key -> (closet item_id or None, label, FASHN category)
    "tee":   ("d20577a1-01e9-4d6f-87a1-5ca89c3badba", "Black tee", "tops"),
    "polo":  ("2a32b5bb-c3ea-48f9-ac8d-5849eee866ba", "Pink striped polo", "tops"),
    "jeans": ("86cdf563-f862-47e7-af5e-e6efd2447bd7", "White jeans (boxer waistband is design)", "bottoms"),
    "shirt": (None, "Pinterest shirt (rumpled)", "tops"),
}
MODELS = {
    "nano-banana-2": {
        "endpoint": "fal-ai/nano-banana-2/edit", "usd": 0.08, "seeded": True,
        "args": {"resolution": "1K", "aspect_ratio": "auto", "num_images": 1,
                 "output_format": "png", "sync_mode": True},
    },
    "gpt-image-2.5": {
        "endpoint": "openai/gpt-image-2.5/flare/edit", "usd": 0.08, "seeded": False,
        "args": {"quality": "high", "image_size": "auto", "input_fidelity": "high",
                 "num_images": 1, "output_format": "png", "sync_mode": True},
    },
    "seedream-5-lite": {
        "endpoint": "fal-ai/bytedance/seedream/v5/lite/edit", "usd": 0.035, "seeded": True,
        "args": {"image_size": "auto_2K", "num_images": 1, "enable_safety_checker": True,
                 "sync_mode": True},
    },
}
ATTEMPTS = (1, 2)
LABELS = ("A", "B", "C")
FASHN_USD = 0.075
SPEND_CAP_USD = 6.50                                # $3 -> $4 -> $5 -> $6.50 for round 3 (Keji, 2026-12-04)
MAX_USD = 0.15                                      # Try-On Max, balanced, 1k = 2 FASHN credits
MAX_FAST_USD = 0.075                                # Try-On Max, fast, 1k = 1 credit (same as v1.6)
INPUT_MAX_SIDE = 1536
FAL_QUEUE = "https://queue.fal.run"
FAL_SCHEMA = "https://fal.ai/api/openapi/queue/openapi.json?endpoint_id={}"
FAL_TIMEOUT = 240                                   # seconds per picture
FAL_HEADERS_PRIVACY = {
    "X-Fal-Store-IO": "0",
    "X-Fal-Object-Lifecycle-Preference": json.dumps({"expiration_duration_seconds": 3600}),
}
CHECKS = (
    ("shape", "Same shape, length, proportions"),
    ("colour", "Same colours"),
    ("print", "Logo / print / stripes in place, not redrawn"),
    ("details", "Buttons, pockets, seams, waistband kept"),
    ("junk", "Junk removed (hanger, bed, tags, other clothes)"),
    ("real", "Looks like a real photo, creases only softened"),
)

ROUND1 = ("tee", "polo", "jeans", "shirt")
EXTRA_KINDS = {"top": "tops", "bottom": "bottoms", "dress": "one-pieces"}
EXTRAS: dict[str, Path] = {}                         # key -> image file in in/

HERE = Path(__file__).resolve().parent
IN = HERE / "in"
OUT = HERE / "out"
INPUTS = OUT / "inputs"
CLEAN = OUT / "clean"
RESTAGE = OUT / "restage"
RENDERS = OUT / "renders"
ROUND3 = OUT / "round3"
SPEND = OUT / "spend.json"
KEY = OUT / "key.json"

PROMPT = (
    "This is a photo of one garment. Turn it into a clean e-commerce product photo of exactly "
    "this garment.\n"
    "REMOVE only what is not part of the garment: hangers, clips, loose shop tags, hands, other "
    "clothes, bedding, furniture, the background, stray threads, lint and dust. Put the garment on "
    "a plain pure white background, centred, seen from the same side and angle as in the photo.\n"
    "KEEP THE GARMENT EXACTLY AS IT IS: the same shape, silhouette, proportions and length; the "
    "same colours and shades; every print, pattern, stripe and check exactly as in the photo, not "
    "redrawn, straightened or simplified; any logo, text or embroidery in exactly the same place "
    "and size; every button, pocket, seam, stitch line, collar, cuff, hem, waistband and trim. "
    "Parts that belong to the garment's design stay even if they look unusual, for example a "
    "visible contrast waistband or a longer back hem.\n"
    "Soften creases only LIGHTLY, as if the garment had been hanging up for a while. Do not iron "
    "it flat. Keep the real fabric texture and the natural soft folds. It must look like a real "
    "photograph, not a 3D render or an illustration.\n"
    "Do not add anything: no person, mannequin, hanger, label, text, watermark, accessory or "
    "extra detail."
)


PROMPT_RESTAGE = (
    "This is a photo of one garment lying rumpled or folded. Turn it into a clean, front-facing "
    "flat-lay product photo of exactly this garment, as if it had been laid out neatly on a table and "
    "photographed from directly above.\n"
    "ARRANGE IT: show the front of the garment facing the camera, centred and symmetrical; sleeves "
    "laid out straight at the sides, angled slightly down; collar and button placket neat and "
    "centred; buttoned the same way as in the photo. Remove the background and everything that is "
    "not part of the garment; plain pure white background.\n"
    "KEEP THE GARMENT EXACTLY AS IT IS: the same type and fit (a slim fit stays slim); the same body "
    "length and sleeve length compared with the body; the same collar shape, cuffs, buttons (same "
    "number and colour), placket, pockets, seams, stitching and hems; the same colour, fabric and "
    "texture. Any label, logo, text or print stays exactly as it is in the photo: never invent or "
    "rewrite letters; if text can't be read clearly, keep it as it looks rather than guessing. Where "
    "a part is hidden by a fold, continue it plainly and simply: never add details that can't be "
    "seen (no extra pockets, buttons, logos, patterns or trims).\n"
    "CREASES: smooth out the big wrinkles so it looks freshly unpacked, but keep a few natural soft "
    "folds and the real fabric texture. It must look like a real product photograph, not a 3D "
    "render, an illustration or a mannequin.\n"
    "Do not add anything: no person, mannequin, hanger, tag, text, watermark or accessory."
)


PROMPT_FIX = (
    "Edit this garment photo as little as possible. Through the neck opening (or above the front "
    "waistband) you can see the INSIDE OF THE BACK of the garment: the back neckline / inside of the "
    "back collar, or the inside of the back waistband. Remove ONLY that visible inside-back part and "
    "fill it with the plain white background, so that only the front of the garment is visible, as if "
    "the front neckline / front waistband were the top edge. If no inside-back part is visible, "
    "return the photo unchanged.\n"
    "Change NOTHING else: the same shape, creases, folds, fabric texture, colours, lighting, size and "
    "position, pixel for pixel. Do not smooth, sharpen, clean, iron, straighten or redraw anything. "
    "No new details, text or objects."
)


def _max_prompt(g: str) -> str:
    base = ("Show the garment worn from the front only. Never show the inside or the back of the "
            "garment on the front of the body: no back neckline, no inside of the collar, no back "
            "waistband. Keep the garment's exact shape, silhouette, length, colours, fabric texture and "
            "details (buttons, pockets, seams, prints). KEEP EVERY LAYER that is part of the garment "
            "itself: a built-in or contrast under-layer showing at the neck, sleeves or hem is part of "
            "the design, not the inside of the garment, and must stay exactly where it is. Natural, real "
            "fabric with soft natural creases, not too clean. Do not add clothing that isn't in the "
            "garment photo.")
    cat = GARMENTS[g][2]
    if cat == "tops":
        return base + " Untucked. If it has buttons, wear it buttoned."
    if cat == "bottoms":
        return base + " Keep the garment's own leg width, length and rise; do not make it slimmer or longer."
    return base + " Keep the dress's own neckline, straps and length."


# ---------------------------------------------------------------- keys (never printed)

def _env_value(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        env = Path(".env")
        if env.exists():
            for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith(f"{name}="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if value:
        os.environ[name] = value
    return value


# ---------------------------------------------------------------- spend ledger

def _ledger() -> dict:
    try:
        return json.loads(SPEND.read_text())
    except Exception:
        return {"total_usd": 0.0, "items": []}


def _spent() -> float:
    return float(_ledger()["total_usd"])


def _charge(what: str, usd: float) -> None:
    data = _ledger()
    data["total_usd"] = round(float(data["total_usd"]) + usd, 4)
    data["items"].append({"what": what, "usd": usd, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    SPEND.write_text(json.dumps(data, indent=2))


def _can_spend(usd: float) -> bool:
    if _spent() + usd > SPEND_CAP_USD:
        print(f"STOP: the B14a cap is reached (${_spent():.2f} spent of ${SPEND_CAP_USD:.2f}).")
        return False
    return True


# ---------------------------------------------------------------- images

def _download(url: str, what: str) -> bytes:
    from tryon.vto_renderer import _get_with_retry
    return _get_with_retry(url, what)


def _on_white(data: bytes) -> Image.Image:
    from tryon.vto_renderer import _flatten_on_white, _shrink
    return _shrink(_flatten_on_white(Image.open(io.BytesIO(data))), INPUT_MAX_SIDE)


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _data_uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _shirt_file() -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = IN / f"shirt{ext}"
        if p.exists():
            return p
    return None


def _db(query, what: str, tries: int = 4):
    """Runs a Supabase query, retrying network drops / timeouts (slow or flaky connection)."""
    for attempt in range(1, tries + 1):
        try:
            return query.execute().data
        except Exception as exc:
            if attempt == tries:
                raise SystemExit(f"Couldn't reach the database for {what} after {tries} tries "
                                 f"({type(exc).__name__}). Check the internet connection and run again.")
            print(f"    database slow ({type(exc).__name__}), trying again in {attempt * 5} s...")
            time.sleep(attempt * 5)


def _closet_row(item_id: str) -> dict:
    from core.storage.supabase_client import supabase
    rows = _db(supabase.table("closet_items")
               .select("item_id, category, item_type, original_image_url, clean_image_url, cutout_url")
               .eq("user_id", USER_ID).eq("item_id", item_id).limit(1), f"garment {item_id[:8]}")
    if not rows:
        raise SystemExit(f"garment {item_id} not found in Keji's closet")
    return rows[0]


def _prepare_inputs() -> dict:
    """Writes out/inputs/<key>.jpg (exactly what fal receives) and
    out/inputs/<key>_render.png (what FASHN gets for the 'before' render)."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    info = {}
    for key, (item_id, label, _) in GARMENTS.items():
        dest = INPUTS / f"{key}.jpg"
        before = INPUTS / f"{key}_render.png"
        if item_id:
            row = _closet_row(item_id)
            if not dest.exists():
                src = row.get("cutout_url") or row["clean_image_url"]
                dest.write_bytes(_jpeg(_on_white(_download(src, f"{key} cut-out"))))
            if not before.exists():
                before.write_bytes(_download(row["clean_image_url"], f"{key} render input"))
            info[key] = f"from the closet ({'sharp cut-out' if row.get('cutout_url') else 'clean image'})"
            continue
        if key in EXTRAS:
            src = EXTRAS[key]
            if not dest.exists() or not before.exists():
                raw = src.read_bytes()
                before.write_bytes(raw)
                dest.write_bytes(_jpeg(_on_white(raw)))
            info[key] = f"from {src.name} (sent as it is, no cut-out)"
            continue
        shirt = _shirt_file()
        if not shirt:
            info[key] = "MISSING: put the Pinterest image in prototypes/b14a/in/shirt.jpg"
            continue
        if not dest.exists() or not before.exists():
            from workers.wardrobe.background import remove_background
            from workers.wardrobe.cutout import make_cutout
            raw = shirt.read_bytes()
            cut = make_cutout(raw, remove_background(raw, crop=False))       # 1 free remove.bg preview
            before.write_bytes(cut["bytes"])
            dest.write_bytes(_jpeg(_on_white(cut["bytes"])))
        info[key] = f"from {shirt.name} (cut out like a real upload)"
    return info


# ---------------------------------------------------------------- fal

def _schema_props(endpoint: str) -> dict | None:
    """The endpoint's input fields from fal's public OpenAPI schema (no key needed)."""
    try:
        r = requests.get(FAL_SCHEMA.format(endpoint), timeout=30)
        if r.status_code != 200:
            return None
        schemas = (r.json().get("components") or {}).get("schemas") or {}
        fallback = None
        for name, s in schemas.items():
            props = s.get("properties") or {}
            if "prompt" in props and "image_urls" in props:
                if name.lower().endswith("input"):
                    return props
                fallback = fallback or props
        return fallback
    except Exception:
        return None
    return None


def _allowed(prop: dict) -> list | None:
    if "enum" in prop:
        return prop["enum"]
    for alt in prop.get("anyOf") or prop.get("oneOf") or []:
        if "enum" in alt:
            return alt["enum"]
    return None


def _fit_args(model: str, props: dict | None) -> tuple[dict, list]:
    """Our settings, minus any field / value this endpoint doesn't take."""
    args = dict(MODELS[model]["args"])
    if props is None:
        return args, ["schema not readable: sending settings as they are"]
    notes = []
    for k in list(args):
        if k not in props:
            notes.append(f"{k} not supported, left out")
            args.pop(k)
            continue
        allowed = _allowed(props[k])
        if allowed is not None and args[k] not in allowed:
            notes.append(f"{k}={args[k]!r} not allowed (options {allowed}), left at the default")
            args.pop(k)
    if MODELS[model]["seeded"] and "seed" not in props:
        notes.append("no seed: attempts 1 and 2 are just two runs")
    return args, notes


def _fal_headers() -> dict:
    return {"Authorization": f"Key {_env_value('FAL_KEY')}", "Content-Type": "application/json",
            **FAL_HEADERS_PRIVACY}


def _fal_clean(model: str, args: dict, props: dict | None, jpeg: bytes, attempt: int,
               prompt: str = PROMPT) -> bytes:
    m = MODELS[model]
    body = {"prompt": prompt, "image_urls": [_data_uri(jpeg)], **args}
    if m["seeded"] and (props is None or "seed" in props):
        body["seed"] = attempt
    r = requests.post(f"{FAL_QUEUE}/{m['endpoint']}", json=body, headers=_fal_headers(), timeout=90)
    if r.status_code not in (200, 201, 202):
        raise RuntimeError(f"refused ({r.status_code}): {r.text[:300]}")
    sub = r.json()
    status_url, response_url = sub.get("status_url"), sub.get("response_url")
    if not status_url or not response_url:
        raise RuntimeError(f"unexpected answer: {str(sub)[:300]}")
    t0 = time.time()
    while time.time() - t0 < FAL_TIMEOUT:
        time.sleep(3)
        try:
            st = requests.get(status_url, headers=_fal_headers(), timeout=30).json()
        except Exception:
            continue                                  # network blip: ask again
        if st.get("status") == "COMPLETED":
            break
    else:
        raise RuntimeError(f"no result after {FAL_TIMEOUT}s")
    res = requests.get(response_url, headers=_fal_headers(), timeout=60)
    if res.status_code != 200:
        raise RuntimeError(f"failed ({res.status_code}): {res.text[:300]}")
    images = res.json().get("images") or []
    if not images or not images[0].get("url"):
        raise RuntimeError(f"no image returned: {res.text[:300]}")
    url = images[0]["url"]
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    return requests.get(url, timeout=60).content


# ---------------------------------------------------------------- key + sheet

def _load_key() -> dict:
    try:
        return json.loads(KEY.read_text())
    except Exception:
        return {}


def _add_extras() -> None:
    """in/top_<name>.jpg, bottom_<name>.jpg, dress_<name>.jpg -> extra round-2 garments."""
    import re
    if not IN.exists():
        return
    for f in sorted(IN.iterdir()):
        m = re.fullmatch(r"(top|bottom|dress)_([a-z0-9]+)\.(jpg|jpeg|png|webp)", f.name.lower())
        if not m:
            continue
        name = m.group(2)
        if name in GARMENTS:
            print(f"  NOTE: {f.name} skipped: the name '{name}' is already used "
                  f"({EXTRAS[name].name if name in EXTRAS else 'a round-1 garment'}). "
                  f"Rename it, e.g. {m.group(1)}_{name}b{f.suffix}")
            continue
        EXTRAS[name] = f
        GARMENTS[name] = (None, f"{name} (extra, messy)", EXTRA_KINDS[m.group(1)])


def _labels(key: dict) -> dict:
    """Per garment: A / B / C -> model, shuffled once and kept."""
    rng = random.Random(20261128)
    for g in ROUND1:
        if g not in key:
            models = list(MODELS)
            rng.shuffle(models)
            key[g] = dict(zip(LABELS, models))
    KEY.write_text(json.dumps(key, indent=2))
    return key


def _restage_labels(key: dict, garments: list[str]) -> dict:
    """Round 2: its own blind A / B / C per garment, shuffled separately from round 1."""
    rs = key.setdefault("restage", {})
    rng = random.Random(20261201)
    for g in GARMENTS:
        models = list(MODELS)
        rng.shuffle(models)
        if g in garments and g not in rs:
            rs[g] = dict(zip(LABELS, models))
    KEY.write_text(json.dumps(key, indent=2))
    return key


def _sheet(key: dict) -> None:
    rows = []
    for g, (_, label, _) in GARMENTS.items():
        if g not in ROUND1 or not (INPUTS / f"{g}.jpg").exists():
            continue
        cells = [f'<td class="g"><b>{html.escape(label)}</b><img src="inputs/{g}.jpg"><div>sent to the AI</div></td>']
        for lab in LABELS:
            for a in ATTEMPTS:
                pid = f"{g}_{lab}{a}"
                if not (CLEAN / f"{pid}.png").exists():
                    cells.append(f"<td>{lab}{a}: not made</td>")
                    continue
                boxes = "".join(f'<label><input type="checkbox" data-k="{g}|{lab}{a}|{c}"> {html.escape(t)}</label>'
                                for c, t in CHECKS)
                cells.append(f'<td><b>{lab}{a}</b><img src="clean/{pid}.png">{boxes}'
                             f'<input type="text" placeholder="note" data-k="{g}|{lab}{a}|note"></td>')
        rend = []
        if (RENDERS / f"{g}_before.png").exists():
            rend.append(f'<td><b>render: before</b><img src="renders/{g}_before.png"></td>')
        for after in sorted(RENDERS.glob(f"{g}_after_*.png")) if RENDERS.exists() else []:
            pick = after.stem.rsplit("_", 1)[1]
            rend.append(f'<td><b>render: after ({pick})</b><img src="renders/{after.name}"></td>')
        rows.append("<tr>" + "".join(cells + rend) + "</tr>")
    rows2 = []
    for g, (_, label, _) in GARMENTS.items():
        made = [f"{g}_{lab}{a}" for lab in LABELS for a in ATTEMPTS
                if (RESTAGE / f"{g}_{lab}{a}.png").exists()] if RESTAGE.exists() else []
        if not made:
            continue
        cells = [f'<td class="g"><b>{html.escape(label)}</b><img src="inputs/{g}.jpg"><div>sent to the AI</div></td>']
        for pid in made:
            lab = pid.rsplit("_", 1)[1]
            cells.append(f'<td><b>R{lab}</b><img src="restage/{pid}.png">'
                         f'<input type="text" placeholder="what you think" data-k="{g}|R{lab}|note"></td>')
        for after in sorted(RENDERS.glob(f"{g}_after_R*.png")) if RENDERS.exists() else []:
            pick = after.stem.rsplit("_", 1)[1]
            cells.append(f'<td><b>render: after ({pick})</b><img src="renders/{after.name}"></td>')
        rows2.append("<tr>" + "".join(cells) + "</tr>")
    rows3 = []
    for g, (_, label, _) in GARMENTS.items():
        names = [(f"{g}_before.png", "v1.6 (original picture)"), (f"{g}_max.png", "Try-On Max"),
                 (f"{g}_maxfast.png", "Try-On Max FAST (1 credit)"),
                 (f"{g}_fixv16.png", "v1.6 after the tiny fix")]
        have = [(n, t) for n, t in names[1:] if (RENDERS / n).exists()] if RENDERS.exists() else []
        if not have:
            continue
        cells = [f'<td class="g"><b>{html.escape(label)}</b><img src="inputs/{g}.jpg"><div>original picture</div></td>']
        if (ROUND3 / f"{g}_fix.png").exists():
            cells.append(f'<td><b>tiny fix (picture)</b><img src="round3/{g}_fix.png"></td>')
        for n, t in names:
            if (RENDERS / n).exists():
                cells.append(f'<td><b>{t}</b><img src="renders/{n}">'
                             f'<input type="text" placeholder="what you think" data-k="{g}|{n}|note"></td>')
        rows3.append("<tr>" + "".join(cells) + "</tr>")
    round3 = (f"<h2>Round 3: which renderer? (original pictures, no clean-up)</h2>"
              f"<p>Check: is it the FRONT of the garment (no back neckline / back waistband showing)? "
              f"Same shape, length and width? Buttoned as it should be? Natural, not 3D or too clean? "
              f"Nothing invented (no extra layers)? Hands and body unchanged?</p>"
              f"<table>{''.join(rows3)}</table>") if rows3 else ""
    round2 = (f"<h2>Round 2: laid out flat (RA / RB / RC = the 3 models, shuffled again)</h2>"
              f"<p>Check: front-facing and presentable, sleeves and body the right length, same collar, "
              f"cuffs, buttons and label, nothing invented, still looks like a real photo.</p>"
              f"<table>{''.join(rows2)}</table>") if rows2 else ""
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>B14a clean-up test</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px}} td{{vertical-align:top;padding:6px;min-width:190px}}
img{{display:block;height:260px;max-width:240px;object-fit:contain;margin:4px 0;border:1px solid #ccc;background:#fff;cursor:zoom-in}}
img.big{{position:fixed;inset:2vh 2vw;height:96vh;max-width:96vw;z-index:9;cursor:zoom-out;box-shadow:0 0 0 100vmax #000c}}
label{{display:block;font-size:12px}} input[type=text]{{width:95%}} textarea{{width:100%;height:6em}}</style></head>
<body><h2>B14a: AI clean-up, blind (A / B / C = 3 models, shuffled per garment; 1 / 2 = attempts)</h2>
<p>Tap a picture to zoom. A picture passes only with all 6 boxes ticked. The jeans' boxer waistband is part of
the design: if it's gone, untick "details". Then copy your scores and paste them to Claude.</p>
<table>{''.join(rows)}</table>
{round2}
{round3}
<p><button onclick="go()">Copy my scores</button></p><textarea id="o" readonly></textarea>
<script>document.querySelectorAll('img').forEach(i=>i.onclick=()=>i.classList.toggle('big'));
function go(){{const s={{}};document.querySelectorAll('input').forEach(i=>{{
s[i.dataset.k]=i.type==='checkbox'?i.checked:i.value}});const t=JSON.stringify(s);
document.getElementById('o').value=t;navigator.clipboard&&navigator.clipboard.writeText(t)}}</script>
</body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------- steps

def dry_run() -> None:
    print("B14a dry run ($0, nothing is sent to fal or FASHN)\n")
    print(f"  FAL_KEY in .env:       {bool(_env_value('FAL_KEY'))}")
    print(f"  FASHN_API_KEY in .env: {bool(_env_value('FASHN_API_KEY'))}")
    from pipelines.wardrobe_cutout_reprocess import removebg_allowance
    print(f"  remove.bg:             {removebg_allowance()}")
    print("\n  Inputs (look at them in prototypes/b14a/out/inputs/ before --clean):")
    for k, v in _prepare_inputs().items():
        print(f"    {k:6} {v}")
    print("\n  Models (settings checked against fal's own schema):")
    for model, m in MODELS.items():
        props = _schema_props(m["endpoint"])
        args, notes = _fit_args(model, props)
        print(f"    {model:16} {m['endpoint']}  ~${m['usd']}  sends {sorted(args)}")
        for n in notes:
            print(f"    {'':16} note: {n}")
    pics = len(ROUND1) * len(ATTEMPTS)
    clean_usd = sum(m["usd"] for m in MODELS.values()) * pics
    render_usd = FASHN_USD * 2 * len(ROUND1)
    if EXTRAS:
        extra_usd = sum(m["usd"] for m in MODELS.values()) * len(ATTEMPTS) * len(EXTRAS)
        print(f"\n  Extra messy garments for round 2: {', '.join(EXTRAS)} -> --restage ~${extra_usd:.2f}")
    print(f"\n  Cost: --clean {len(MODELS) * pics} pictures ~${clean_usd:.2f}, "
          f"--render {2 * len(GARMENTS)} renders ~${render_usd:.2f}, total ~${clean_usd + render_usd:.2f}")
    print(f"  Spent so far ${_spent():.2f} of the ${SPEND_CAP_USD:.2f} cap.")


def clean() -> None:
    if not _env_value("FAL_KEY"):
        raise SystemExit("FAL_KEY not found in .env.")
    missing = [g for g in ROUND1 if not (INPUTS / f"{g}.jpg").exists()]
    if missing:
        raise SystemExit(f"Inputs missing for {missing}: run --dry-run first (and add the shirt image).")
    CLEAN.mkdir(parents=True, exist_ok=True)
    key = _labels(_load_key())
    setup = {}
    for model, m in MODELS.items():
        props = _schema_props(m["endpoint"])
        setup[model] = (props, _fit_args(model, props)[0])
    timing = key.setdefault("_timing", {})
    for g in ROUND1:
        jpeg = (INPUTS / f"{g}.jpg").read_bytes()
        for lab in LABELS:
            model = key[g][lab]
            props, args = setup[model]
            for a in ATTEMPTS:
                pid = f"{g}_{lab}{a}"
                dest = CLEAN / f"{pid}.png"
                if dest.exists():
                    continue
                if not _can_spend(MODELS[model]["usd"]):
                    _sheet(key); KEY.write_text(json.dumps(key, indent=2)); return
                t0 = time.time()
                try:
                    img = _fal_clean(model, args, props, jpeg, a)
                    _charge(f"b14a clean {model} {g} {a}", MODELS[model]["usd"])
                    Image.open(io.BytesIO(img)).save(dest, format="PNG")
                    timing[pid] = round(time.time() - t0, 1)
                    print(f"  {pid}: done in {timing[pid]} s")
                except Exception as exc:
                    print(f"  {pid}: FAILED - {exc}")
                KEY.write_text(json.dumps(key, indent=2))
    _sheet(key)
    print(f"\nDone. B14a spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}.")
    print(f"Open the score sheet: {OUT / 'index.html'}")


def _pick_file(g: str, pid: str) -> Path:
    """A1..C2 = round 1 (out/clean), RA1..RC2 = round 2 (out/restage)."""
    if len(pid) == 3 and pid[0] == "R":
        return RESTAGE / f"{g}_{pid[1:]}.png"
    return CLEAN / f"{g}_{pid}.png"


def restage(garments: list[str]) -> None:
    if not _env_value("FAL_KEY"):
        raise SystemExit("FAL_KEY not found in .env.")
    bad = [g for g in garments if g not in GARMENTS]
    if bad:
        raise SystemExit(f"unknown garment {bad}; use {sorted(GARMENTS)}")
    missing = [g for g in garments if not (INPUTS / f"{g}.jpg").exists()]
    if missing:
        raise SystemExit(f"Inputs missing for {missing}: run --dry-run first.")
    RESTAGE.mkdir(parents=True, exist_ok=True)
    key = _restage_labels(_load_key(), garments)
    setup = {}
    for model, m in MODELS.items():
        props = _schema_props(m["endpoint"])
        setup[model] = (props, _fit_args(model, props)[0])
    timing = key.setdefault("_timing", {})
    cost = sum(MODELS[m]["usd"] for m in MODELS) * len(ATTEMPTS) * len(garments)
    print(f"Round 2 (laid out flat): {len(garments) * len(MODELS) * len(ATTEMPTS)} pictures, ~${cost:.2f}")
    for g in garments:
        jpeg = (INPUTS / f"{g}.jpg").read_bytes()
        for lab in LABELS:
            model = key["restage"][g][lab]
            props, args = setup[model]
            for a in ATTEMPTS:
                pid = f"{g}_{lab}{a}"
                dest = RESTAGE / f"{pid}.png"
                if dest.exists():
                    continue
                if not _can_spend(MODELS[model]["usd"]):
                    _sheet(key); return
                t0 = time.time()
                try:
                    img = _fal_clean(model, args, props, jpeg, a, PROMPT_RESTAGE)
                    _charge(f"b14a restage {model} {g} {a}", MODELS[model]["usd"])
                    Image.open(io.BytesIO(img)).save(dest, format="PNG")
                    timing[f"R:{pid}"] = round(time.time() - t0, 1)
                    print(f"  R{lab}{a} ({g}): done in {timing[f'R:{pid}']} s")
                except Exception as exc:
                    print(f"  R{lab}{a} ({g}): FAILED - {exc}")
                KEY.write_text(json.dumps(key, indent=2))
    _sheet(key)
    print(f"\nDone. B14a spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}.")
    print(f"Open the sheet (round 2 is at the bottom): {OUT / 'index.html'}")


def reveal() -> None:
    """Which model was behind each label (only after scoring)."""
    key = _load_key()
    if not key:
        raise SystemExit("No key yet: run --clean first.")
    print("Round 1 (clean-up):")
    for g in GARMENTS:
        if g in key:
            print(f"  {g:6} " + "   ".join(f"{lab} = {key[g][lab]}" for lab in LABELS))
    if key.get("restage"):
        print("Round 2 (laid out flat):")
        for g, labs in key["restage"].items():
            print(f"  {g:6} " + "   ".join(f"R{lab} = {labs[lab]}" for lab in LABELS))
    print(f"\nSpent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}.")


def _max_renderer(prompt: str, mode: str = "balanced"):
    from tryon.vto_renderer import (FashnApiRenderer, _shrink, _to_pil, _flatten_on_white,
                                    _data_uri, PERSON_MAX_SIDE)

    class MaxRenderer(FashnApiRenderer):
        """FASHN Try-On Max (instructions allowed), balanced 1k, same submit / poll / fetch as v1.6."""
        MODEL = "tryon-max"
        name = "fashn-tryon-max"

        def _inputs(self, person_image, garment_image, category):
            person = _shrink(_to_pil(person_image, "person photo").convert("RGB"), PERSON_MAX_SIDE)
            garment = _flatten_on_white(_to_pil(garment_image, "garment photo"))
            return {"model_image": _data_uri(person, "JPEG"), "product_image": _data_uri(garment, "PNG"),
                    "prompt": prompt, "resolution": "1k", "generation_mode": mode,
                    "seed": self.seed, "num_images": 1, "output_format": "png", "return_base64": True}

    return MaxRenderer(seed=42, mode=mode)


def renderer_test(garments: list[str]) -> None:
    if not _env_value("FASHN_API_KEY") or not _env_value("FAL_KEY"):
        raise SystemExit("FASHN_API_KEY and FAL_KEY are both needed in .env.")
    bad = [g for g in garments if g not in GARMENTS]
    if bad:
        raise SystemExit(f"unknown garment {bad}; use {sorted(GARMENTS)}")
    missing = [g for g in garments if not (INPUTS / f"{g}.jpg").exists()]
    if missing:
        raise SystemExit(f"Inputs missing for {missing}: run --dry-run first.")
    nano = MODELS["nano-banana-2"]
    todo = 0.0
    for g in garments:
        todo += 0 if (RENDERS / f"{g}_before.png").exists() else FASHN_USD
        todo += 0 if (RENDERS / f"{g}_max.png").exists() else MAX_USD
        todo += 0 if (ROUND3 / f"{g}_fix.png").exists() else nano["usd"]
        todo += 0 if (RENDERS / f"{g}_fixv16.png").exists() else FASHN_USD
    print(f"Round 3 (renderer test) for {', '.join(garments)}: ~${todo:.2f} still to spend "
          f"(spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f})")
    from core.storage.supabase_client import supabase
    from tryon.vto_renderer import FashnApiRenderer
    av = _db(supabase.table("avatars").select("original_photo_url").eq("user_id", USER_ID).limit(1),
             "the avatar")
    if not av:
        raise SystemExit("Keji's avatar not found")
    person = _download(av[0]["original_photo_url"], "avatar photo")
    v16 = FashnApiRenderer(seed=42, mode="quality")
    nano_props = _schema_props(nano["endpoint"])
    nano_args = _fit_args("nano-banana-2", nano_props)[0]
    RENDERS.mkdir(parents=True, exist_ok=True)
    ROUND3.mkdir(parents=True, exist_ok=True)

    def step(dest: Path, usd: float, what: str, make) -> bool:
        if dest.exists():
            return True
        if not _can_spend(usd):
            return False
        t0 = time.time()
        try:
            data = make()
            _charge(f"b14a round3 {what}", usd)
            dest.write_bytes(data)
            print(f"  {what}: done in {round(time.time() - t0, 1)} s")
            return True
        except Exception as exc:
            print(f"  {what}: FAILED - {exc}")
            return True                                  # keep going with the others

    for g in garments:
        cat = GARMENTS[g][2]
        original = (INPUTS / f"{g}_render.png").read_bytes()
        ok = step(RENDERS / f"{g}_before.png", FASHN_USD, f"{g} v1.6 original",
                  lambda: v16.render(person, original, cat))
        ok = ok and step(RENDERS / f"{g}_max.png", MAX_USD, f"{g} Try-On Max",
                         lambda: _max_renderer(_max_prompt(g)).render(person, original, cat))

        def fixed_png():
            img = _fal_clean("nano-banana-2", nano_args, nano_props, (INPUTS / f"{g}.jpg").read_bytes(), 1,
                             PROMPT_FIX)
            buf = io.BytesIO()
            Image.open(io.BytesIO(img)).save(buf, format="PNG")
            return buf.getvalue()
        ok = ok and step(ROUND3 / f"{g}_fix.png", nano["usd"], f"{g} tiny fix", fixed_png)
        if ok and (ROUND3 / f"{g}_fix.png").exists():
            ok = step(RENDERS / f"{g}_fixv16.png", FASHN_USD, f"{g} v1.6 after fix",
                      lambda: v16.render(person, (ROUND3 / f"{g}_fix.png").read_bytes(), cat))
        if not ok:
            break
    _sheet(_load_key())
    print(f"\nDone. B14a spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}.")
    print(f"Open the sheet (round 3 is at the bottom): {OUT / 'index.html'}")


def max_fast(garments: list[str]) -> None:
    if not _env_value("FASHN_API_KEY"):
        raise SystemExit("FASHN_API_KEY not found in .env.")
    bad = [g for g in garments if g not in GARMENTS or not (INPUTS / f"{g}_render.png").exists()]
    if bad:
        raise SystemExit(f"no original picture for {bad}: run --dry-run first")
    todo = [g for g in garments if not (RENDERS / f"{g}_maxfast.png").exists()]
    print(f"Try-On Max FAST for {', '.join(garments)}: {len(todo)} renders, ~${MAX_FAST_USD * len(todo):.2f} "
          f"(spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f})")
    from core.storage.supabase_client import supabase
    av = _db(supabase.table("avatars").select("original_photo_url").eq("user_id", USER_ID).limit(1),
             "the avatar")
    if not av:
        raise SystemExit("Keji's avatar not found")
    person = _download(av[0]["original_photo_url"], "avatar photo")
    RENDERS.mkdir(parents=True, exist_ok=True)
    for g in todo:
        if not _can_spend(MAX_FAST_USD):
            break
        t0 = time.time()
        try:
            png = _max_renderer(_max_prompt(g), "fast").render(
                person, (INPUTS / f"{g}_render.png").read_bytes(), GARMENTS[g][2])
            _charge(f"b14a max fast {g}", MAX_FAST_USD)
            (RENDERS / f"{g}_maxfast.png").write_bytes(png)
            print(f"  {g}: done in {round(time.time() - t0, 1)} s")
        except Exception as exc:
            print(f"  {g}: FAILED - {exc}")
    _sheet(_load_key())
    print(f"\nDone. B14a spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}.")
    print(f"Open the sheet (round 3 is at the bottom): {OUT / 'index.html'}")


def render(picks: list[str]) -> None:
    chosen = {}
    for p in picks:
        if "=" not in p:
            raise SystemExit(f"--render takes garment=pick, e.g. tee=A1 (got {p!r})")
        g, pid = p.split("=", 1)
        if g not in GARMENTS:
            raise SystemExit(f"unknown garment {g!r}; use {sorted(GARMENTS)}")
        if not _pick_file(g, pid).exists():
            raise SystemExit(f"{pid} for {g} doesn't exist (round 1: A1..C2, round 2: RA1..RC2)")
        chosen[g] = pid
    if not _env_value("FASHN_API_KEY"):
        raise SystemExit("FASHN_API_KEY not found in .env.")
    from core.storage.supabase_client import supabase
    from tryon.vto_renderer import FashnApiRenderer
    av = _db(supabase.table("avatars").select("original_photo_url").eq("user_id", USER_ID).limit(1),
             "the avatar")
    if not av:
        raise SystemExit("Keji's avatar not found")
    person = _download(av[0]["original_photo_url"], "avatar photo")
    renderer = FashnApiRenderer(seed=42, mode="quality")
    RENDERS.mkdir(parents=True, exist_ok=True)
    for g, pid in chosen.items():
        cat = GARMENTS[g][2]
        for name, src in ((f"{g}_before.png", INPUTS / f"{g}_render.png"),
                          (f"{g}_after_{pid}.png", _pick_file(g, pid))):
            dest = RENDERS / name
            if dest.exists():
                continue
            if not _can_spend(FASHN_USD):
                break
            try:
                png = renderer.render(person, src.read_bytes(), cat)
                _charge(f"b14a render {name} ({pid})", FASHN_USD)
                dest.write_bytes(png)
                print(f"  {name}: done ({'from ' + pid if 'after' in name else 'current render input'})")
            except Exception as exc:
                print(f"  {name}: FAILED - {exc}")
    _sheet(_load_key())
    print(f"\nDone. B14a spent ${_spent():.2f} of ${SPEND_CAP_USD:.2f}. Sheet: {OUT / 'index.html'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="B14a garment clean-up test")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--render", nargs="+", metavar="garment=pick")
    ap.add_argument("--restage", nargs="*", metavar="garment")
    ap.add_argument("--reveal", action="store_true")
    ap.add_argument("--renderer-test", nargs="*", metavar="garment")
    ap.add_argument("--max-fast", nargs="*", metavar="garment")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _add_extras()
    if a.dry_run:
        dry_run()
    elif a.clean:
        clean()
    elif a.render:
        render(a.render)
    elif a.restage is not None:
        restage(a.restage or ["shirt", *EXTRAS])
    elif a.max_fast is not None:
        max_fast(a.max_fast or ["shirt", *EXTRAS])
    elif a.renderer_test is not None:
        renderer_test(a.renderer_test or ["shirt", *EXTRAS])
    elif a.reveal:
        reveal()
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()