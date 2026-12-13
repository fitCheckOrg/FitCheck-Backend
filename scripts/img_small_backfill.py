"""
IMG-THUMB-1 (2026-12-13): small grid pictures for garments that already exist.

    python -m scripts.img_small_backfill --dry-run --sample 10   # measure only, writes nothing
    python -m scripts.img_small_backfill --run                   # every garment without one
    options: --user <uuid>   --limit N

* Reads each garment's picture the app draws (cutout_url, else clean_image_url) from our own
  storage, shrinks it (workers/wardrobe/small.py: 640 px WebP q80, transparency kept) and
  stores it next to it as wardrobe/<user>/small/<id>.webp. No outside service, no cost.
* Resumable: only garments with small_url still empty are done. The database row is only
  updated if its picture didn't change meanwhile (else the new small file is removed again).
* Never touches the cut-out, the original or anything used for renders.
"""

import argparse
import sys
import time

from core.storage.s3 import storage
from core.storage.supabase_client import supabase
from workers.wardrobe.small import (CACHE_CONTROL, SMALL_VERSION, make_small, small_key_for)

FIELDS = "item_id, user_id, category, item_type, cutout_url, clean_image_url, small_url"


def _db(fn, tries=3):
    for attempt in range(tries):
        try:
            return fn()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _todo(user: str | None) -> list[dict]:
    rows, start = [], 0
    while True:
        q = supabase.table("closet_items").select(FIELDS).is_("small_url", "null").order("created_at")
        if user:
            q = q.eq("user_id", user)
        page = _db(lambda: q.range(start, start + 499).execute().data) or []
        rows += page
        if len(page) < 500:
            break
        start += 500
    return [r for r in rows if r.get("cutout_url") or r.get("clean_image_url")]


def _source(row: dict) -> tuple[str, str]:
    """(column, url) of the picture the app draws."""
    if row.get("cutout_url"):
        return "cutout_url", row["cutout_url"]
    return "clean_image_url", row["clean_image_url"]


def _label(row: dict) -> str:
    return f"{str(row['item_id'])[:8]} {row.get('category')}/{row.get('item_type')}"


def main() -> int:
    ap = argparse.ArgumentParser(description="IMG-THUMB-1 small grid pictures for existing garments")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    ap.add_argument("--user")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample", type=int, default=10)
    args = ap.parse_args()

    rows = _todo(args.user)
    print(f"Garments without a small picture: {len(rows)}")
    if args.limit:
        rows = rows[:args.limit]
    if args.dry_run:
        rows = rows[:max(1, args.sample)]
        print(f"Measuring {len(rows)} (nothing is written) ...")

    full_total = small_total = under_80 = done = failed = skipped = 0
    for n, row in enumerate(rows, 1):
        column, url = _source(row)
        key, small_key = storage.key_from_url(url), small_key_for(url)
        if not key or not small_key:
            print(f"  [{n}] {_label(row)}: skipped - picture isn't a wardrobe cut-out ({url[:60]})")
            skipped += 1
            continue
        try:
            full = storage.read(key)
            small = make_small(full)
        except Exception as e:
            print(f"  [{n}] {_label(row)}: FAILED reading / shrinking - {type(e).__name__}: {e}")
            failed += 1
            continue
        full_total += len(full)
        small_total += len(small["bytes"])
        under_80 += len(small["bytes"]) < 80 * 1024
        line = (f"  [{n}] {_label(row)}: {len(full) // 1024} KB -> {len(small['bytes']) // 1024} KB "
                f"({small['width']}x{small['height']})")
        if args.dry_run:
            print(line)
            continue
        try:
            up = storage.upload_to_key(small["bytes"], small_key, "image/webp", CACHE_CONTROL)
            res = _db(lambda: supabase.table("closet_items")
                      .update({"small_url": up["url"], "small_version": SMALL_VERSION})
                      .eq("item_id", row["item_id"]).eq(column, url).is_("small_url", "null")
                      .execute())
            if not res.data:                              # picture changed or item deleted meanwhile
                storage.delete(small_key)
                print(line + "  - item changed meanwhile, skipped")
                skipped += 1
                continue
        except Exception as e:
            print(f"  [{n}] {_label(row)}: FAILED storing - {type(e).__name__}: {e}")
            failed += 1
            continue
        done += 1
        print(line + "  done")

    measured = max(1, len(rows) - skipped - failed)
    print("\n=== summary ===")
    print(f"{'measured' if args.dry_run else 'done'}: {measured if args.dry_run else done}   "
          f"skipped: {skipped}   failed: {failed}")
    if full_total:
        print(f"average full picture: {full_total // measured // 1024} KB   "
              f"average small: {small_total // measured // 1024} KB   "
              f"({full_total / max(small_total, 1):.1f}x smaller)   "
              f"under 80 KB: {under_80} of {measured}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
