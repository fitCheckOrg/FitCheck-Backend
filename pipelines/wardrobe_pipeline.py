import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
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

# UPLOAD-SPEED-1 (2026-12-17)
GARMENT_BRIA_SIDE = int(os.getenv("GARMENT_BRIA_SIDE", "1600"))   # long side sent to Bria
UPLOAD_GPT_TRIES, UPLOAD_GPT_TIMEOUT = 2, 30                       # caps for the upload only
UPLOAD_BRIA_RETRIES, UPLOAD_BRIA_TIMEOUT = 1, 40                   # 2 tries in all
_EXT = {"image/jpeg": "jpg", "image/jpg": "jpg", "image/png": "png", "image/webp": "webp"}
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="upload-io")


class _Timing:
    """One `upload_timing` log line per upload: seconds per step + the sizes behind them."""

    def __init__(self, user_id: str, draft: bool):
        self.started = time.perf_counter()
        self.line = {"user": str(user_id)[:8], "draft": draft, "ok": False}
        self.bytes: dict = {}

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.line[name] = round(time.perf_counter() - t0, 2)

    def timed(self, name: str, fn, *args, **kwargs):
        """Run fn (in a worker thread) and record its seconds under name."""
        with self.step(name):
            return fn(*args, **kwargs)

    def log(self, ok: bool, code: str | None = None) -> None:
        self.line["ok"] = ok
        if code:
            self.line["code"] = code
        self.line["total"] = round(time.perf_counter() - self.started, 2)
        self.line["bytes"] = self.bytes
        logger.info("upload_timing %s", json.dumps(self.line))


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

    UPLOAD-SPEED-1 (2026-12-17):
      * one `upload_timing` JSON log line per upload (seconds per step, sizes, ok / code);
      * after the gate's verdict (GPT-4o included - nothing leaves the machine before it), the
        original's S3 upload runs alongside Bria, and the cut-out and its small picture upload
        together; every started transfer is waited for before a rollback;
      * the original keeps its real extension (.jpg / .png / .webp);
      * capped retries for the upload: GPT-4o 2 tries x 30 s, Bria 2 tries x 40 s, so a stuck
        upload is refused (503, retry) instead of hanging for minutes;
      * Bria gets GARMENT_BRIA_SIDE px on the long side (default 1600; 1024 after the check).

    CLOSET-CLEAN-1 (2026-12-18): after the save, the tidied closet picture is queued (or the
    reason there's none is stored: tidy_state); pipelines/closet_tidy.py makes it in the
    background. The upload's answer says tidy.status "pending".

    Rollback: S3 cleanup on failure
    """

    original_key = None
    clean_key = None
    small_key = None
    timing = _Timing(user_id, draft)

    try:
        logger.info(f"Wardrobe pipeline started - user: {user_id}")

        # 0. Free tier check - before any expensive operations
        with timing.step("free_tier"):
            check_free_tier_limit(user_id)

        # 1. Validate (the route already read the file)
        with timing.step("validate"):
            validate_image(image_bytes, content_type)
        timing.bytes["upload"] = len(image_bytes)
        logger.info("Step 1/8 - Validation passed")

        # 2-3. Gate: quality, then the local person check (nothing has left the machine)
        with timing.step("gate_local"):
            gate = GarmentGate(image_bytes)
            gate.check_quality()
            gate.check_person()
        logger.info("Step 2/8 - Gate (local checks) passed - mode %s", gate.mode)

        # 4. Classify the downscaled original with GPT-4o; gate reads the answer first.
        #    UPLOAD-SPEED-1: capped (2 tries x 30 s) so a stuck call is refused, not hung.
        with timing.step("classify"):
            raw = classify_raw(gate.jpeg, "image/jpeg",
                               max_retries=UPLOAD_GPT_TRIES, timeout=UPLOAD_GPT_TIMEOUT)
            gate.check_classification(raw)
            classification = parse_classification(raw)
            gate.log()
        logger.info("Step 3/8 - Classification complete")

        # UPLOAD-SPEED-1: only now (the gate's verdict is in) does the photo leave the machine,
        # and the slow transfers overlap:
        #   original -> S3   ||   Bria -> cut-out -> ( cut-out -> S3  ||  small picture -> S3 )
        # Every started transfer is waited for before anything is rolled back.
        ext = _EXT.get(str(content_type or "").lower(), "jpg")
        original_key = f"{S3Folders.WARDROBE}/{user_id}/original/{uuid.uuid4()}.{ext}"
        futures = [_POOL.submit(timing.timed, "original_s3", storage.upload_to_key,
                                image_bytes, original_key, content_type or "image/jpeg")]
        try:
            # 6. Remove background - uncropped, so its outline fits the original (B14-0)
            bria = {}
            with timing.step("bria"):
                removebg_bytes = remove_background(
                    image_bytes, crop=False, send_side=GARMENT_BRIA_SIDE,
                    max_retries=UPLOAD_BRIA_RETRIES, timeout=UPLOAD_BRIA_TIMEOUT, stats=bria)
            timing.bytes.update({k: v for k, v in bria.items() if k in ("bria_sent", "bria_back")})
            timing.line.update({k: v for k, v in bria.items() if k in ("bria_side", "bria_tries")})
            logger.info("Step 5/8 - Background removed")

            # 7. Sharp cut-out: original pixels + Bria's outline, trimmed (B14-0) -> S3,
            #    with its small grid picture uploaded at the same time
            with timing.step("cutout"):
                cut = make_cutout(image_bytes, removebg_bytes)
            cut_bytes = cut["bytes"]
            timing.bytes["cutout"] = len(cut_bytes)
            logger.info("Step 6/8 - Cut-out %dx%d (%s)", cut["width"], cut["height"], cut["source"])

            clean_key = f"{S3Folders.WARDROBE}/{user_id}/clean/{uuid.uuid4()}.png"
            clean_url = storage.public_url(clean_key)
            small_key = small_key_for(clean_url)
            fut_clean = _POOL.submit(timing.timed, "clean_s3", storage.upload_to_key,
                                     cut_bytes, clean_key, "image/png")
            fut_small = _POOL.submit(timing.timed, "small", store_small, cut_bytes, clean_url)
            futures += [fut_clean, fut_small]
        finally:
            wait(futures)                      # never roll back while a transfer still runs

        original_result = futures[0].result()  # raises if the original's upload failed
        fut_clean.result()                     # raises if the cut-out's upload failed
        small_url = fut_small.result()         # None if the small picture failed (best effort)
        if not small_url:
            small_key = None
        clean_result = {"key": clean_key, "url": clean_url}
        logger.info("Step 4+7/8 - Original + cut-out uploaded to S3 (small picture: %s)",
                    "yes" if small_url else "no")

        # 8. Build + save (with the construction, the gate's verdict and the cut-out fields)
        save_started = time.perf_counter()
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
        # KEEP-TYPES-1: the same "md5:<hash>" the saved row gets (saver.build_item_row hashes
        # the cut-out bytes), so the upload 200 matches GET /{id}, the list and keep.
        item.asset_revision = f"md5:{hashlib.md5(cut_bytes).hexdigest()}"
        item.cutout_width, item.cutout_height = cut["width"], cut["height"]
        item.cutout_bbox = cut["bbox"]
        timing.line["save"] = round(time.perf_counter() - save_started, 2)

        # CLOSET-CLEAN-1: queue the tidied closet picture (made in the background), or record
        # why there's none (already flat, folded, out of tidies...). Never fails the upload.
        with timing.step("tidy_start"):
            item.tidy_state = _start_tidy(item, cut_bytes, draft)
        logger.info("Step 8/8 - Saved %s", "as a draft" if draft else "to the closet")

        logger.info(
            f"Wardrobe pipeline complete - "
            f"{item.category} / {item.item_type} / closure {item.closure_type}/{item.closure_extent} / "
            f"confidence: {item.classification_confidence}"
        )
        timing.log(True)
        return item

    except Exception as e:
        logger.error(f"Wardrobe pipeline failed: {e}")
        _rollback(original_key, clean_key, small_key)
        timing.log(False, getattr(e, "code", None) or type(e).__name__)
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


def _start_tidy(item, cut_bytes: bytes, draft: bool) -> str | None:
    from pipelines import closet_tidy
    try:
        state = closet_tidy.start_for_new({
            "item_id": str(item.item_id), "user_id": str(item.user_id),
            "category": getattr(item.category, "value", item.category),
            "layout": item.layout, "view": item.view, "photo_status": item.photo_status,
            "image_hash": hashlib.md5(cut_bytes).hexdigest(),
        })
        if state:
            closet_tidy._save(str(item.user_id), str(item.item_id), draft, {"tidy_state": state})
        return state
    except Exception:
        logger.exception("tidy start failed (the piece keeps its original)")
        return None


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
