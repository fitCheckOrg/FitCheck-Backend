"""
Try-On Studio B14-0 (2026-11-27): sharp cut-outs for garments that already exist.

    python -m pipelines.wardrobe_cutout_reprocess --dry-run            # count only, $0
    python -m pipelines.wardrobe_cutout_reprocess --item <item_id>     # one garment
    python -m pipelines.wardrobe_cutout_reprocess --user <user_id> --limit 10
    python -m pipelines.wardrobe_cutout_reprocess --all --limit 10     # next 10 not done yet
    add --retry-failed to try garments that failed before

* Uses 1 background-removal call per garment (fal Bria since B22, ~$0.018). --limit
  (default 10) caps a batch; the run stops at once when background removal refuses or is busy.
* IMG-THUMB-1 (2026-12-13): each new cut-out also gets its small grid picture (small_url).
* Safe to stop and run again: a garment is done once (cutout_status = 'done') and is
  never processed twice; failures are recorded (cutout_status = 'failed', cutout_error)
  and skipped unless --retry-failed.
* Never touches original_image_url (kept permanently), clean_image_url or image_hash:
  renders and their caches stay exactly as they are. The sharp file only fills
  cutout_url / cutout_width / cutout_height / cutout_bbox (the board's image).
"""

import argparse
from datetime import datetime, timezone

from core.storage.s3 import storage, S3Folders
from core.storage.supabase_client import supabase
from shared.exceptions import BackgroundRemovalError, BackgroundRemovalUnavailableError
from tryon.vto_renderer import _get_with_retry
from workers.wardrobe.background import remove_background
from workers.wardrobe.cutout import make_cutout, CutoutError
from workers.wardrobe.small import SMALL_VERSION, small_key_for, store_small

CUTOUT_VERSION = 1
FIELDS = "item_id, user_id, original_image_url, category, item_type, cutout_status"


class _Stop(Exception):
    """Background removal refuses or is busy: stop the whole batch."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mark(item_id: str, fields: dict) -> None:
    supabase.table("closet_items").update({**fields, "cutout_at": _now()})\
        .eq("item_id", item_id).execute()


def process(row: dict) -> str:
    iid, uid = str(row["item_id"]), str(row["user_id"])
    label = f"{iid[:8]} {row.get('category')}/{row.get('item_type')}"
    try:
        original = _get_with_retry(row["original_image_url"], "garment original")
    except Exception as exc:
        _mark(iid, {"cutout_status": "failed", "cutout_error": f"original: {exc}"[:300]})
        print(f"  {label}: FAILED - original not readable")
        return "failed"
    try:
        removebg = remove_background(original, crop=False)
    except (BackgroundRemovalError, BackgroundRemovalUnavailableError) as exc:
        raise _Stop(str(exc))
    try:
        cut = make_cutout(original, removebg)
    except CutoutError as exc:
        _mark(iid, {"cutout_status": "failed", "cutout_error": str(exc)[:300]})
        print(f"  {label}: FAILED - {exc}")
        return "failed"

    up = storage.upload(cut["bytes"], folder=f"{S3Folders.WARDROBE}/{uid}/clean",
                        extension="png", content_type="image/png")
    small_url = store_small(cut["bytes"], up["url"])              # IMG-THUMB-1, best effort
    small_key = small_key_for(up["url"]) if small_url else None
    try:
        res = supabase.table("closet_items").update({
            "cutout_url": up["url"], "cutout_width": cut["width"], "cutout_height": cut["height"],
            "cutout_bbox": cut["bbox"], "cutout_version": CUTOUT_VERSION,
            "cutout_status": "done", "cutout_error": None, "cutout_at": _now(),
            "small_url": small_url, "small_version": SMALL_VERSION if small_url else None,
        }).eq("item_id", iid).is_("cutout_url", "null").execute()
    except Exception:
        storage.delete(up["key"])
        if small_key:
            storage.delete(small_key)
        raise
    if not res.data:                       # done by another run meanwhile, or deleted
        storage.delete(up["key"])
        if small_key:
            storage.delete(small_key)
        print(f"  {label}: already done / gone - skipped")
        return "skipped"
    print(f"  {label}: done - {cut['width']}x{cut['height']} ({cut['source']})")
    return "done"


def main():
    ap = argparse.ArgumentParser(description="Sharp garment cut-outs for existing clothes (B14-0).")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--dry-run", action="store_true")
    who.add_argument("--item")
    who.add_argument("--user")
    who.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    q = supabase.table("closet_items").select(FIELDS).is_("cutout_url", "null")
    if args.item:
        q = q.eq("item_id", args.item)
    if args.user:
        q = q.eq("user_id", args.user)
    rows = q.order("created_at").execute().data or []
    failed = [r for r in rows if r.get("cutout_status") == "failed"]
    todo = rows if args.retry_failed else [r for r in rows if r.get("cutout_status") != "failed"]

    print(f"Not done yet: {len(rows)} (never tried {len(rows) - len(failed)}, failed before {len(failed)})")
    if args.dry_run:
        for r in todo[:50]:
            print(f"  would do {str(r['item_id'])[:8]} {r.get('category')}/{r.get('item_type')}")
        print(f"Would use {len(todo)} background-removal call(s) (~${len(todo) * 0.018:.2f}); "
              f"a batch is capped at --limit {args.limit}.")
        return

    batch = todo[: max(1, args.limit)]
    print(f"This batch: {len(batch)}")
    counts: dict[str, int] = {}
    for row in batch:
        try:
            result = process(row)
        except _Stop as exc:
            print(f"  STOPPED - background removal refused: {exc}. Nothing else was sent; run again later.")
            counts["stopped"] = 1
            break
        except Exception as exc:
            _mark(str(row["item_id"]), {"cutout_status": "failed",
                                         "cutout_error": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"  {str(row['item_id'])[:8]}: FAILED - {type(exc).__name__}")
            result = "failed"
        counts[result] = counts.get(result, 0) + 1
    print("Summary:", counts)
    print(f"Still to do after this batch: {len(todo) - counts.get('done', 0) - counts.get('skipped', 0)}")


if __name__ == "__main__":
    main()