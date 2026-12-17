"""
Background removal: fal Bria RMBG 2.0 (B22, 2026-12-13).

remove.bg's API shut down on 1 December 2026. The B22 bake-off (prototypes/b22/bg_test.py,
Keji's blind picks on 9 real garments) chose Bria: 0 failures out of 9, as clean as remove.bg
and local BiRefNet, ~5 s, $0.018 per photo, commercially licensed through fal. fal BiRefNet
failed 2 of 9 and local BiRefNet needs gigabytes of RAM and up to 30 minutes on CPU.

Same function and same result as the remove.bg version, so every caller (garment upload,
avatar upload, the re-process scripts) works unchanged:

    remove_background(image_bytes, crop=False) -> transparent PNG bytes

  crop=False  the result keeps the photo's exact framing (upright, long side <= SEND_SIDE):
              the original's own pixels with Bria's transparency. make_cutout() and the
              avatar stage photo lay that transparency on the original pixels again at full
              size (B14-0 / B10b), so only the OUTLINE comes from Bria.
  crop=True   trimmed to the subject + 5 % margin (kept for old callers).

Privacy: the photo goes to fal with X-Fal-Store-IO: 0 and sync_mode (the result comes back in
the response, nothing is kept in fal's request history). Only photos that passed the B21 gate
(garments) or the avatar flow reach this.

No weaker fallback (Keji, 2026-12-13, option A): Bria is retried twice; if it still fails the
upload is refused with 503 BACKGROUND_REMOVAL_BUSY and nothing is stored.

UPLOAD-SPEED-1 (2026-12-17): per-call send_side (the garment upload reads GARMENT_BRIA_SIDE),
max_retries and timeout (the upload caps them), and stats={} is filled with the bytes sent /
received and the size, for the upload's timing line. Defaults are unchanged for every caller.
"""

import base64
import io
import json
import os
import time

import httpx
from PIL import Image, ImageOps

from shared.exceptions import BackgroundRemovalError, BackgroundRemovalUnavailableError
from shared.logger import get_logger

logger = get_logger(__name__)

PROVIDER = "fal-bria"
ENDPOINT = "https://fal.run/fal-ai/bria/background/remove"
USD_PER_IMAGE = 0.018
SEND_SIDE = 1600              # long side sent to Bria; the same as the bake-off and MAX_IMAGE_SIZE
JPEG_QUALITY = 92
TIMEOUT_S = 60
MAX_RETRIES = 2               # 3 tries in all
RETRY_BACKOFF = 2.0           # seconds, multiplied per attempt
CROP_MARGIN = 0.05
ALPHA_VISIBLE = 16

_client = httpx.Client(timeout=TIMEOUT_S)


def _upright(image_bytes: bytes, side: int = SEND_SIDE) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
    img = img.convert("RGB")
    img.thumbnail((side, side), Image.Resampling.LANCZOS)
    return img


def _ask_bria(jpeg: bytes, timeout: float | None = None) -> bytes:
    """One call. Returns Bria's PNG bytes. Raises _Retry for errors worth another try."""
    key = os.getenv("FAL_KEY")
    if not key:
        logger.error("FAL_KEY is not set - background removal can't run")
        raise BackgroundRemovalError("Background removal isn't set up. Please try again later.")
    body = {"image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
            "sync_mode": True}
    try:
        r = _client.post(ENDPOINT, json=body, timeout=timeout or TIMEOUT_S,
                         headers={"Authorization": f"Key {key}", "X-Fal-Store-IO": "0"})
    except httpx.TimeoutException as e:
        raise _Retry(f"timeout: {e}")
    except httpx.HTTPError as e:
        raise _Retry(f"{type(e).__name__}: {e}")
    if r.status_code == 429 or r.status_code >= 500:
        raise _Retry(f"HTTP {r.status_code}: {r.text[:200]}")
    if r.status_code >= 400:
        # 401/403 (key), 422 (input): another try won't help
        logger.error("fal Bria refused the request - HTTP %s: %s", r.status_code, r.text[:300])
        raise BackgroundRemovalError()
    try:
        url = r.json()["image"]["url"]
    except Exception:
        raise _Retry("answer without an image")
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    got = _client.get(url, timeout=timeout or TIMEOUT_S)   # only if fal ignored sync_mode
    got.raise_for_status()
    return got.content


class _Retry(Exception):
    pass


def remove_background(image_bytes: bytes, crop: bool = True, send_side: int | None = None,
                      max_retries: int | None = None, timeout: float | None = None,
                      stats: dict | None = None) -> bytes:
    img = _upright(image_bytes, send_side or SEND_SIDE)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    jpeg = buf.getvalue()
    retries = MAX_RETRIES if max_retries is None else max_retries
    if stats is not None:
        stats.update({"bria_side": max(img.width, img.height), "bria_sent": len(jpeg), "bria_tries": 0})

    started = time.perf_counter()
    last = ""
    for attempt in range(1, retries + 2):
        try:
            logger.info("Background removal: %s, attempt %d, %dx%d, crop=%s",
                        PROVIDER, attempt, img.width, img.height, crop)
            if stats is not None:
                stats["bria_tries"] = attempt
            answer = _ask_bria(jpeg, timeout)
            break
        except _Retry as e:
            last = str(e)
            logger.warning("Background removal attempt %d failed: %s", attempt, last)
            if attempt <= retries:
                time.sleep(RETRY_BACKOFF * attempt)
    else:
        logger.error("bg_removal %s", json.dumps({"provider": PROVIDER, "ok": False,
                                                  "seconds": round(time.perf_counter() - started, 1),
                                                  "error": last[:200]}))
        raise BackgroundRemovalUnavailableError()

    if stats is not None:
        stats["bria_back"] = len(answer)
    try:
        out = Image.open(io.BytesIO(answer))
        alpha = out.getchannel("A") if out.mode in ("RGBA", "LA", "PA") else out.convert("L")
    except Exception as e:
        logger.error("Bria's answer isn't a readable picture: %s", e)
        raise BackgroundRemovalError()
    if alpha.size != img.size:
        alpha = alpha.resize(img.size, Image.Resampling.LANCZOS)

    rgba = img.convert("RGBA")                 # the photo's own pixels + Bria's outline
    rgba.putalpha(alpha)

    if crop:
        visible = alpha.point(lambda a: 255 if a > ALPHA_VISIBLE else 0).getbbox()
        if visible:
            x0, y0, x1, y1 = visible
            m = round(CROP_MARGIN * max(x1 - x0, y1 - y0))
            rgba = rgba.crop((max(0, x0 - m), max(0, y0 - m),
                              min(rgba.width, x1 + m), min(rgba.height, y1 + m)))

    png = io.BytesIO()
    rgba.save(png, format="PNG")
    logger.info("bg_removal %s", json.dumps({"provider": PROVIDER, "ok": True,
                                             "seconds": round(time.perf_counter() - started, 1),
                                             "usd": USD_PER_IMAGE, "size": [rgba.width, rgba.height]}))
    return png.getvalue()