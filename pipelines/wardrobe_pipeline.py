from datetime import datetime
from shared.logger import get_logger
from shared.models.clothing import ClothingItem
from core.image.validator import validate_image, check_free_tier_limit
from core.storage.s3 import storage, S3Folders
from pipelines.garment_gate import GarmentGate
from pipelines.photo_status import state_from_gate
from workers.wardrobe.background import remove_background
from workers.wardrobe.classifier import classify_raw, parse_classification
from workers.wardrobe.cutout import make_cutout
from workers.wardrobe.metadata import build_clothing_item
from workers.wardrobe.saver import build_item_row, save_clothing_item
from workers.wardrobe.small import SMALL_VERSION, small_key_for, store_small

logger = get_logger(__name__)

CUTOUT_VERSION = 1


def run_wardrobe_pipeline(
    image_bytes: bytes,
    content_type: str | None,
    user_id: str,
    draft: bool = False
) -> ClothingItem:
    """
    Full wardrobe processing pipeline.

    UPLOAD-SAFE-1 Phase 1 (2026-12-17): draft=True does exactly the same work, but the
    finished row is held in closet_drafts (pipelines/closet_drafts.py) instead of being
    inserted into closet_items: the piece is invisible until POST /wardrobe/{id}/keep.
    The cut-out fields are now saved in the same insert (no second update).

    UPLOAD-SAFE-1 Phase 0 (2026-12-17): a plain (blocking) function. GPT-4o, Bria and S3
    are blocking calls; the route reads the file and runs this in a worker thread
    (run_in_threadpool), so an upload no longer freezes the server for 10-60 s.

    B21 (2026-12-04) - the upload gate runs BEFORE anything leaves the machine:

      0 free tier   1 validate (format, size, dimensions, today's blur check)
      2 gate: quality (blur / dark)             shadow: logged   enforce: 422
      3 gate: LOCAL person check                every mode: 422 (unsure too); check fails: 503
      4 GPT-4o on the downscaled ORIGINAL (1024 px JPEG), not the cut-out
        gate: person seen by GPT-4o             every mode: 422
        gate: not a garment / several / unsupported   shadow: logged   enforce: 422
      5 original -> S3   6 background removal (fal Bria, B22)   7 sharp cut-out -> S3
        + its small grid picture (IMG-THUMB-1: 640 px WebP, best effort)
      8 save (+ closure, gate_result, small_url)

      A refused photo leaves nothing in S3 and never reaches remove.bg. Steps 2-3 refuse
      before any outside service sees the photo. Mode: GARM_GATE_MODE (pipelines/garment_gate.py).

    Try-On Studio B14-0 (2026-11-27):
      * the original upload is kept untouched (original_image_url) - always;
      * remove.bg runs WITHOUT cropping and only its outline is used: the cut-out is the
        ORIGINAL photo's pixels (up to MAX_IMAGE_SIZE) trimmed to the garment + 3 %
        (workers/wardrobe/cutout.py) - sharp instead of remove.bg's ~0.25 MP preview;
      * no colour / contrast / sharpness "enhancement" any more: the garment keeps its
        real colours on the board and in renders;
      * the same file is clean_image_url (render input) and cutout_url (board);
        cutout_width / cutout_height / cutout_bbox describe it.

    Rollback: S3 cleanup on failure
    """

    original_key = None
    clean_key = None
    small_key = None

    try:
        logger.info(f"Wardrobe pipeline started - user: {user_id}")

        # 0. Free tier check - before any expensive operations
        check_free_tier_limit(user_id)

        # 1. Validate (the route already read the file)
        validate_image(image_bytes, content_type)
        logger.info("Step 1/8 - Validation passed")

        # 2-3. Gate: quality, then the local person check (nothing has left the machine)
        gate = GarmentGate(image_bytes)
        gate.check_quality()
        gate.check_person()
        logger.info("Step 2/8 - Gate (local checks) passed - mode %s", gate.mode)

        # 4. Classify the downscaled original with GPT-4o; gate reads the answer first
        raw = classify_raw(gate.jpeg, "image/jpeg")
        gate.check_classification(raw)
        classification = parse_classification(raw)
        gate.log()
        logger.info("Step 3/8 - Classification complete")

        # 5. Upload original to S3 (kept permanently)
        original_result = storage.upload(
            image_bytes,
            folder=f"{S3Folders.WARDROBE}/{user_id}/original",
            extension="png",
            content_type=content_type
        )
        original_key = original_result["key"]
        logger.info("Step 4/8 - Original uploaded to S3")

        # 6. Remove background - uncropped, so its outline fits the original (B14-0)
        removebg_bytes = remove_background(image_bytes, crop=False)
        logger.info("Step 5/8 - Background removed")

        # 7. Sharp cut-out: original pixels + remove.bg's outline, trimmed (B14-0) -> S3
        cut = make_cutout(image_bytes, removebg_bytes)
        cut_bytes = cut["bytes"]
        logger.info("Step 6/8 - Cut-out %dx%d (%s)", cut["width"], cut["height"], cut["source"])

        clean_result = storage.upload(
            cut_bytes,
            folder=f"{S3Folders.WARDROBE}/{user_id}/clean",
            extension="png",
            content_type="image/png"
        )
        clean_key = clean_result["key"]
        small_url = store_small(cut_bytes, clean_result["url"])        # None if it failed
        small_key = small_key_for(clean_result["url"]) if small_url else None
        logger.info("Step 7/8 - Cut-out uploaded to S3 (small picture: %s)", "yes" if small_url else "no")

        # 8. Build + save (with the construction, the gate's verdict and the cut-out fields)
        item = build_clothing_item(
            user_id=user_id,
            classification=classification,
            original_image_url=original_result["url"],
            clean_image_url=clean_result["url"],
            image_bytes=cut_bytes
        )
        # B21b: shadow-mode findings -> photo condition (a person is never stored: refused above)
        item.photo_status, item.photo_issues = state_from_gate(gate.result)
        extra = _cutout_fields(clean_result["url"], cut, small_url)
        if draft:
            from pipelines.closet_drafts import create as create_draft
            row = build_item_row(item, cut_bytes, gate=gate.result, extra=extra)
            held = create_draft(row, [original_key, clean_key, small_key])
            item.is_draft = True
            expires = held.get("expires_at")
            item.draft_expires_at = (datetime.fromisoformat(str(expires).replace("Z", "+00:00"))
                                     if expires else None)
        else:
            save_clothing_item(item, cut_bytes, gate=gate.result, extra=extra)
        item.cutout_url = clean_result["url"]
        item.small_url = small_url
        item.cutout_width, item.cutout_height = cut["width"], cut["height"]
        item.cutout_bbox = cut["bbox"]
        logger.info("Step 8/8 - Saved %s", "as a draft" if draft else "to the closet")

        logger.info(
            f"Wardrobe pipeline complete - "
            f"{item.category} / {item.item_type} / closure {item.closure_type}/{item.closure_extent} / "
            f"confidence: {item.classification_confidence}"
        )

        return item

    except Exception as e:
        logger.error(f"Wardrobe pipeline failed: {e}")
        _rollback(original_key, clean_key, small_key)
        raise


def _cutout_fields(url: str, cut: dict, small_url: str | None = None) -> dict:
    """B14-0 fields (+ IMG-THUMB-1 small picture) of the new piece, saved with its row."""
    from datetime import datetime, timezone
    return {
        "small_url": small_url,
        "small_version": SMALL_VERSION if small_url else None,
        "cutout_url": url,
        "cutout_width": cut["width"],
        "cutout_height": cut["height"],
        "cutout_bbox": cut["bbox"],
        "cutout_version": CUTOUT_VERSION,
        "cutout_status": "done",
        "cutout_error": None,
        "cutout_at": datetime.now(timezone.utc).isoformat(),
    }


def _rollback(original_key: str | None, clean_key: str | None,
              small_key: str | None = None) -> None:
    """
    Clean up S3 uploads if pipeline fails.
    Prevents orphaned files in storage.
    """
    if original_key:
        deleted = storage.delete(original_key)
        logger.info(f"Rollback - original deleted: {deleted}")

    if clean_key:
        deleted = storage.delete(clean_key)
        logger.info(f"Rollback - clean image deleted: {deleted}")

    if small_key:
        deleted = storage.delete(small_key)
        logger.info(f"Rollback - small picture deleted: {deleted}")
