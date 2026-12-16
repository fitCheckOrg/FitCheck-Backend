"""
B21b (2026-12-13): replace a garment's photo, keeping the garment.
Plan: claude/TRYON_B21B_NEEDS_NEW_PHOTO_PLAN_2026-12-08.md (§4 + §9 safeguard A).

    POST /api/wardrobe/{item_id}/photo   multipart "file"   -> the updated item

The ITEM stays the same: item_id, outfits, saved looks, favourite, wear count, archive state,
name / type / colours / style, and the user's own closure and material. Only the PHOTO and
its asset revision (image_hash) change.

Order - atomic from the user's side (the item never points at missing pictures):
    1. the item exists and is the caller's                       else 404
    2. validate -> B21 gate (quality, LOCAL person check, GPT-4o on a 1024 px copy)
       - same rules and codes as an upload; a person is refused in every mode
    3. same broad category as the item (a shirt now called a polo is still a top)
                                                                 else 409 PHOTO_DIFFERENT_ITEM
    4. new original -> S3, background removal, sharp cut-out -> S3, small picture
    5. ONE row update, only if the item's photo didn't change meanwhile
                                                                 else 409 PHOTO_CHANGED_MEANWHILE
    6. renders showing the old photo -> outdated (files kept when a saved look uses them)
    7. the old files are deleted - only now
    Any failure in 2-5 deletes the NEW files; the item is untouched.

Cost: one GPT-4o call + one background removal (~$0.02).
"""

import hashlib
from datetime import datetime, timezone


from core.constants.wardrobe_select import WARDROBE_ITEM_SELECT
from core.image.validator import validate_image
from core.storage.s3 import S3Folders, storage
from core.storage.supabase_client import supabase
from pipelines.garment_gate import GarmentGate
from pipelines.photo_status import state_from_gate
from shared.exceptions import ClothingItemNotFoundError, FitCheckException
from shared.models.clothing import ClothingItem
from workers.wardrobe.background import remove_background
from workers.wardrobe.classifier import PROMPT_VERSION, classify_raw, parse_classification
from workers.wardrobe.cutout import make_cutout
from workers.wardrobe.small import SMALL_VERSION, small_key_for, store_small
from shared.logger import get_logger

logger = get_logger(__name__)

CUTOUT_VERSION = 1
OUTDATE_REASON = "garment_replaced"
GROUPS = {                                       # broad category groups (Keji, plan §9 Q3)
    "top": "upper", "outerwear": "upper",
    "bottom": "bottom", "dress": "dress", "shoes": "shoes", "bag": "bag",
    "accessory": "accessories", "accessories": "accessories", "jewellery": "accessories", "headwear": "accessories",
    "scarf": "accessories", "belt": "accessories",
}
ROW_FIELDS = ("item_id, user_id, category, image_hash, original_image_url, clean_image_url, "
              "cutout_url, small_url, closure_source, material_source")


def _group(category) -> str:
    c = str(getattr(category, "value", category) or "").lower()
    return GROUPS.get(c, c)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _delete_keys(keys: list[str | None]) -> None:
    for k in dict.fromkeys(k for k in keys if k):
        storage.delete(k)


def replace_photo(image_bytes: bytes, content_type: str | None, user_id: str, item_id: str) -> dict:
    """Blocking (GPT-4o, Bria, S3): the route runs it in a worker thread (UPLOAD-SAFE-1 Phase 0)."""
    uid, iid = str(user_id), str(item_id)
    rows = supabase.table("closet_items").select(ROW_FIELDS)\
        .eq("item_id", iid).eq("user_id", uid).limit(1).execute().data
    if not rows:
        raise ClothingItemNotFoundError()
    old = rows[0]

    validate_image(image_bytes, content_type)

    gate = GarmentGate(image_bytes)
    gate.check_quality()
    gate.check_person()                                   # a person -> 422 in every mode
    raw = classify_raw(gate.jpeg, "image/jpeg")
    gate.check_classification(raw)
    classification = parse_classification(raw)
    gate.log()

    if _group(classification.category) != _group(old.get("category")):
        raise FitCheckException(
            "This looks like a different item. Add it as a new piece instead.",
            code="PHOTO_DIFFERENT_ITEM", status_code=409)

    new_keys: list[str] = []
    try:
        orig = storage.upload(image_bytes, folder=f"{S3Folders.WARDROBE}/{uid}/original",
                              extension="png", content_type=content_type)
        new_keys.append(orig["key"])
        cut = make_cutout(image_bytes, remove_background(image_bytes, crop=False))
        clean = storage.upload(cut["bytes"], folder=f"{S3Folders.WARDROBE}/{uid}/clean",
                               extension="png", content_type="image/png")
        new_keys.append(clean["key"])
        small_url = store_small(cut["bytes"], clean["url"])
        if small_url:
            new_keys.append(small_key_for(clean["url"]))

        photo_status, photo_issues = state_from_gate(gate.result)
        update = {
            "original_image_url": orig["url"],
            "clean_image_url": clean["url"],
            "cutout_url": clean["url"],
            "cutout_width": cut["width"], "cutout_height": cut["height"], "cutout_bbox": cut["bbox"],
            "cutout_version": CUTOUT_VERSION, "cutout_status": "done", "cutout_error": None,
            "cutout_at": _now(),
            "image_hash": hashlib.md5(cut["bytes"]).hexdigest(),
            "image_width": cut["width"], "image_height": cut["height"],
            "small_url": small_url, "small_version": SMALL_VERSION if small_url else None,
            "gate_version": gate.result.get("version"), "gate_result": gate.result,
            "photo_status": photo_status, "photo_issues": photo_issues,
            "prompt_version": PROMPT_VERSION, "processed_at": _now(),
        }
        if old.get("closure_source") != "user":
            update.update({"closure_type": classification.closure_type,
                           "closure_extent": classification.closure_extent,
                           "closure_source": "ai" if classification.closure_type else None})
        if old.get("material_source") != "user":
            update.update({"material": classification.material,
                           "material_source": "ai" if classification.material else None})

        q = supabase.table("closet_items").update(update).eq("item_id", iid).eq("user_id", uid)
        q = q.eq("image_hash", old["image_hash"]) if old.get("image_hash") else q.is_("image_hash", "null")
        res = q.execute()
        if not res.data:
            raise FitCheckException("This piece changed while the new photo was being added. Try again.",
                                    code="PHOTO_CHANGED_MEANWHILE", status_code=409)
    except Exception:
        _delete_keys(new_keys)
        logger.warning("replace photo failed - new files removed, item %s untouched", iid)
        raise

    # The item now points at the new files. Old renders and files only after that.
    try:
        from pipelines.outdated_pipeline import _run as outdate
        outdate(uid, OUTDATE_REASON, garment_id=iid)
    except Exception:
        logger.exception("replace photo: outdating old renders failed item=%s (new photo is in place)", iid)
    old_keys = [storage.key_from_url(old.get(c)) for c in
                ("original_image_url", "clean_image_url", "cutout_url", "small_url")]
    _delete_keys([k for k in old_keys if k and k not in new_keys])

    logger.info("photo replaced item=%s user=%s status=%s issues=%s", iid, uid, photo_status, photo_issues)
    row = supabase.table("closet_items").select(WARDROBE_ITEM_SELECT)\
        .eq("item_id", iid).eq("user_id", uid).limit(1).execute().data[0]
    image_hash = row.pop("image_hash", None)
    out = ClothingItem(**row).model_dump(mode="json")
    out["asset_revision"] = f"md5:{image_hash}" if image_hash else None
    return out
