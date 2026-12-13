"""
IMG-THUMB-1 (2026-12-13): the small grid picture of a garment.

Grids and lists show a garment at about 120-200 dp wide; on a 3x phone that is up to ~600 real
pixels. The full cut-out is often 0.5-2 MB, so grids download far more than they show.

    make_small(cutout_bytes) -> {"bytes", "width", "height"}
        longest side SMALL_SIDE (never upscaled), WebP, quality SMALL_QUALITY, transparency kept.
    small_key_for(cutout_key) -> "wardrobe/<user>/small/<same id>.webp"
        named after its cut-out: a new cut-out (new id) always gets a new small name, so the
        app (which saves pictures by name) never sees a changed picture under an old name.
    store_small(cutout_bytes, cutout_url) -> small URL, or None if anything fails
        (best effort: an upload never fails because of its small picture; the app then
        uses the full picture).

Clothes only - never avatars, renders or AI photos. Same access as the cut-out (public).
"""

import io

from PIL import Image

from core.storage.s3 import S3Folders, storage
from shared.logger import get_logger

logger = get_logger(__name__)

SMALL_SIDE = 640
SMALL_QUALITY = 80
SMALL_VERSION = 1
CACHE_CONTROL = "public, max-age=31536000, immutable"


def make_small(cutout_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(cutout_bytes))
    img = img.convert("RGBA") if ("A" in img.getbands() or "transparency" in img.info) \
        else img.convert("RGB")
    img.thumbnail((SMALL_SIDE, SMALL_SIDE), Image.Resampling.LANCZOS)   # never upscales
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=SMALL_QUALITY, method=6)
    return {"bytes": buf.getvalue(), "width": img.width, "height": img.height}


def small_key_for(cutout_url_or_key: str | None) -> str | None:
    """wardrobe/<user>/clean/<id>.png -> wardrobe/<user>/small/<id>.webp (None if not ours)."""
    key = storage.key_from_url(cutout_url_or_key)
    prefix = f"{S3Folders.WARDROBE}/"
    if not key or not key.startswith(prefix):
        return None
    parts = key.split("/")
    if len(parts) != 4 or parts[2] != "clean":
        return None
    stem = parts[3].rsplit(".", 1)[0]
    return f"{prefix}{parts[1]}/small/{stem}.webp"


def store_small(cutout_bytes: bytes, cutout_url: str) -> str | None:
    try:
        key = small_key_for(cutout_url)
        if not key:
            logger.warning("small picture skipped - cut-out isn't a wardrobe clean file: %s", cutout_url)
            return None
        small = make_small(cutout_bytes)
        up = storage.upload_to_key(small["bytes"], key, "image/webp", CACHE_CONTROL)
        logger.info("small picture %dx%d, %d KB -> %s", small["width"], small["height"],
                    len(small["bytes"]) // 1024, key)
        return up["url"]
    except Exception:
        logger.exception("small picture failed (the full picture is used meanwhile)")
        return None
