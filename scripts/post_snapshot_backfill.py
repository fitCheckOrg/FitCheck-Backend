"""
POST-SNAPSHOT-1 backfill (2026-12-17). FREE: S3 copies only, no AI.

Freezes every public post that has no snapshot yet, AS IT LOOKS NOW (pieces read from the
closet today): its own copies of each cut-out + small picture, and the type / colour /
category. Pieces already deleted from the closet are stored as deleted (no picture); pieces
whose photo has a person in it are stored hidden (no picture copied).

    python -m scripts.post_snapshot_backfill            (plan only: what would be copied)
    python -m scripts.post_snapshot_backfill --yes      (do it)
Options: --user <uuid> (one owner only)   --limit N (posts)

Safe to run again: only posts with post_pieces still null are touched, and a post that got a
snapshot meanwhile (published again) is left alone - the copies made for it are removed.
"""

import argparse

from core.storage.supabase_client import supabase
from pipelines import post_snapshot

PAGE = 200


def _posts(user: str | None, limit: int | None) -> list[dict]:
    out, start = [], 0
    while True:
        q = supabase.table("outfits").select("outfit_id, user_id, item_ids")\
            .eq("is_public", True).is_("post_pieces", "null")
        if user:
            q = q.eq("user_id", user)
        rows = q.order("published_at", desc=True, nullsfirst=False)\
            .range(start, start + PAGE - 1).execute().data or []
        out += rows
        if len(rows) < PAGE or (limit and len(out) >= limit):
            break
        start += PAGE
    return out[:limit] if limit else out


def _plan(post: dict) -> tuple[int, int, int, int]:
    """(pieces, files to copy, deleted, hidden) for one post, from today's closet."""
    ids = [str(i) for i in (post.get("item_ids") or [])]
    rows = {}
    if ids:
        for r in supabase.table("closet_items")\
                .select("item_id, clean_image_url, small_url, photo_status")\
                .in_("item_id", ids).eq("user_id", str(post["user_id"])).execute().data or []:
            rows[str(r["item_id"])] = r
    files = deleted = hidden = 0
    for i in ids:
        r = rows.get(i)
        if not r:
            deleted += 1
        elif r.get("photo_status") == post_snapshot.HIDDEN_STATUS:
            hidden += 1
        else:
            files += bool(r.get("clean_image_url")) + bool(r.get("small_url"))
    return len(ids), files, deleted, hidden


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="really copy and save")
    ap.add_argument("--user", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    posts = _posts(args.user, args.limit)
    print(f"public posts without a snapshot: {len(posts)}")
    totals = [0, 0, 0, 0]
    done = failed = skipped = 0
    for p in posts:
        pid, uid = str(p["outfit_id"]), str(p["user_id"])
        n, files, deleted, hidden = _plan(p)
        for k, v in enumerate((n, files, deleted, hidden)):
            totals[k] += v
        print(f"  {pid[:8]}  pieces {n}  files {files}  deleted {deleted}  hidden {hidden}")
        if not args.yes:
            continue
        try:
            pieces = post_snapshot.take(uid, pid, p.get("item_ids"))
        except Exception as exc:
            failed += 1
            print(f"    FAILED: {exc}")
            continue
        res = supabase.table("outfits").update(post_snapshot.fields(pieces))\
            .eq("outfit_id", pid).eq("user_id", uid).is_("post_pieces", "null").execute()
        if not res.data:
            skipped += 1
            post_snapshot.delete_files(post_snapshot.files_of(pieces))
            print("    skipped: it got a snapshot meanwhile")
        else:
            done += 1
    print(f"\npieces {totals[0]}  files to copy {totals[1]}  deleted {totals[2]}  hidden {totals[3]}")
    if args.yes:
        print(f"snapshots saved {done}  failed {failed}  skipped {skipped}")
    else:
        print("plan only - run again with --yes to copy and save")


if __name__ == "__main__":
    main()
