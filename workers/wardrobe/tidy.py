"""
CLOSET-CLEAN-1 (2026-12-18): make the tidied closet picture of one garment.

    make_tidy(cutout_bytes, item, model) -> {"bytes", "width", "height", "usd", "seconds"}

  1. The piece's ORIGINAL cut-out (garment pixels only, B14-0) is flattened on white and
     shrunk to 1536 px - nothing else (no room, no person) is ever sent.
  2. An image model lays it out flat and front-facing (prompt TIDY_PROMPT_VERSION), told the
     garment's type and front so it never turns a T-shirt into a polo (round 4's failure):
       gpt-image-2.5  -> version 1 (won 10 of 18 picks over B14a rounds 2 + 4)
       nano-banana-2  -> version 2, "Try another version" (won 7)
  3. Its answer (on white) is cut out like an upload (Bria at 1024 px + make_cutout), so the
     closet gets a transparent, trimmed PNG like every other piece.

fal privacy (as every fal call): the picture goes inline (base64), X-Fal-Store-IO: 0, outputs
expire after 1 hour, sync_mode returns the picture inline.
Ported from prototypes/b14a/clean_test.py (the tested prompt and model settings).
"""

import base64
import functools
import io
import json
import os
import time

import requests
from PIL import Image

from shared.logger import get_logger

logger = get_logger(__name__)

TIDY_PROMPT_VERSION = "tidy-v1"
INPUT_MAX_SIDE = 1536
FAL_QUEUE = "https://queue.fal.run"
FAL_SCHEMA = "https://fal.ai/api/openapi/queue/openapi.json?endpoint_id={}"
FAL_TIMEOUT = int(os.getenv("TIDY_FAL_TIMEOUT", "180"))          # seconds per picture
BRIA_USD = 0.018
PRIVACY_HEADERS = {
    "X-Fal-Store-IO": "0",
    "X-Fal-Object-Lifecycle-Preference": json.dumps({"expiration_duration_seconds": 3600}),
}
MODELS = {
    "gpt-image-2.5": {
        "endpoint": "openai/gpt-image-2.5/flare/edit", "usd": 0.08, "seeded": False,
        "args": {"quality": "high", "image_size": "auto", "input_fidelity": "high",
                 "num_images": 1, "output_format": "png", "sync_mode": True},
    },
    "nano-banana-2": {
        "endpoint": "fal-ai/nano-banana-2/edit", "usd": 0.08, "seeded": True,
        "args": {"resolution": "1K", "aspect_ratio": "auto", "num_images": 1,
                 "output_format": "png", "sync_mode": True},
    },
}

# The B14a round 2 / 4 "lay it out flat" prompt (what Keji judged), unchanged...
_LAYOUT = (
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

_FRONT = {
    ("buttons", "full"): "It buttons all the way down the front.",
    ("buttons", "placket"): "It has buttons only at the neck (a short placket), not all the way down.",
    ("zip", "full"): "It has a zip all the way down the front.",
    ("zip", "placket"): "It has a short zip at the neck only.",
    ("none", None): "It has no buttons and no zip on the front.",
}


def prompt_for(item: dict) -> str:
    """The layout prompt + a type guard from what the upload already knows about the piece."""
    kind = str(item.get("item_type") or "").strip() or "garment"
    parts = [_LAYOUT, "",
             f"THIS GARMENT IS A {kind.upper()}. Keep it a {kind}: never add a collar, lapels, "
             f"buttons, a hood, pockets, a zip, cuffs, text or a logo it doesn't have, and never "
             f"remove ones it has."]
    front = _FRONT.get((item.get("closure_type"), item.get("closure_extent")))
    if front:
        parts.append(front)
    return "\n".join(parts)


# ---------------------------------------------------------------- fal

def _key() -> str:
    key = os.getenv("FAL_KEY", "").strip()
    if not key:
        from core.config.settings import settings
        key = str(getattr(settings, "FAL_KEY", "") or "").strip()
    if not key:
        raise RuntimeError("FAL_KEY is not set")
    return key


def _headers() -> dict:
    return {"Authorization": f"Key {_key()}", "Content-Type": "application/json", **PRIVACY_HEADERS}


@functools.lru_cache(maxsize=8)
def _schema_props(endpoint: str) -> dict | None:
    """The endpoint's input fields (fal's public schema); None if unreadable."""
    try:
        r = requests.get(FAL_SCHEMA.format(endpoint), timeout=20)
        if r.status_code != 200:
            return None
        fallback = None
        for name, s in ((r.json().get("components") or {}).get("schemas") or {}).items():
            props = s.get("properties") or {}
            if "prompt" in props and "image_urls" in props:
                if name.lower().endswith("input"):
                    return props
                fallback = fallback or props
        return fallback
    except Exception:
        return None


def _allowed(prop: dict) -> list | None:
    if "enum" in prop:
        return prop["enum"]
    for alt in prop.get("anyOf") or prop.get("oneOf") or []:
        if "enum" in alt:
            return alt["enum"]
    return None


def _args(model: str) -> dict:
    """Our settings minus any field / value the endpoint doesn't take (as the prototype did)."""
    m = MODELS[model]
    props = _schema_props(m["endpoint"])
    args = dict(m["args"])
    if props is not None:
        for k in list(args):
            if k not in props or (_allowed(props[k]) is not None and args[k] not in _allowed(props[k])):
                args.pop(k)
        if m["seeded"] and "seed" in props:
            args["seed"] = 1
    return args


def _call(model: str, prompt: str, jpeg: bytes) -> bytes:
    m = MODELS[model]
    body = {"prompt": prompt,
            "image_urls": ["data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")],
            **_args(model)}
    r = requests.post(f"{FAL_QUEUE}/{m['endpoint']}", json=body, headers=_headers(), timeout=90)
    if r.status_code not in (200, 201, 202):
        raise RuntimeError(f"fal refused ({r.status_code}): {r.text[:200]}")
    sub = r.json()
    status_url, response_url = sub.get("status_url"), sub.get("response_url")
    if not status_url or not response_url:
        raise RuntimeError(f"fal: unexpected answer {str(sub)[:200]}")
    t0 = time.time()
    while time.time() - t0 < FAL_TIMEOUT:
        time.sleep(3)
        try:
            st = requests.get(status_url, headers=_headers(), timeout=30).json()
        except Exception:
            continue                                  # a network blip: ask again
        if st.get("status") == "COMPLETED":
            break
    else:
        raise RuntimeError(f"fal: no result after {FAL_TIMEOUT}s")
    res = requests.get(response_url, headers=_headers(), timeout=60)
    if res.status_code != 200:
        raise RuntimeError(f"fal failed ({res.status_code}): {res.text[:200]}")
    images = res.json().get("images") or []
    if not images or not images[0].get("url"):
        raise RuntimeError("fal returned no image")
    url = images[0]["url"]
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    got = requests.get(url, timeout=60)
    got.raise_for_status()
    return got.content


# ---------------------------------------------------------------- the picture

def _input_jpeg(cutout_bytes: bytes) -> bytes:
    from tryon.vto_renderer import _flatten_on_white, _shrink
    img = _shrink(_flatten_on_white(Image.open(io.BytesIO(cutout_bytes))), INPUT_MAX_SIDE)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def make_tidy(cutout_bytes: bytes, item: dict, model: str) -> dict:
    """Blocking (fal + Bria, 20-90 s). Raises on failure."""
    from workers.wardrobe.background import remove_background
    from workers.wardrobe.cutout import make_cutout
    if model not in MODELS:
        raise ValueError(f"unknown tidy model {model}")
    t0 = time.perf_counter()
    laid_out = _call(model, prompt_for(item), _input_jpeg(cutout_bytes))
    cut = make_cutout(laid_out, remove_background(laid_out, crop=False, send_side=1024))
    seconds = round(time.perf_counter() - t0, 1)
    logger.info("tidy made model=%s %dx%d in %.1fs", model, cut["width"], cut["height"], seconds)
    return {"bytes": cut["bytes"], "width": cut["width"], "height": cut["height"],
            "usd": MODELS[model]["usd"] + BRIA_USD, "seconds": seconds}
