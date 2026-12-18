"""
CLOSET-CLEAN-1 (2026-12-18): tidy pieces that are ALREADY in a closet. Off unless you run it.
PAID: ~$0.10 per piece (GPT Image 2.5 + the Bria cut-out). The worker makes them in the
background (the server must be running); each piece then shows "ready" and waits for the
owner's Looks right / Use my original, exactly like a new upload. Nothing changes in the
closet until the owner accepts.

    python -m scripts.tidy_backfill --user <uuid>              (plan: which pieces, the cost)
    python -m scripts.tidy_backfill --user <uuid> --yes        (queue them)
Options: --max N (default 10)   --items id1,id2 (item_id prefixes)

Skips: pieces already tidied (or queued) for their current photo, person photos, shoes / bags /
accessories, and photos whose layout says folded / crumpled / back (they'd need a retake).
Pieces uploaded before wardrobe-v5 have no layout yet: they are treated as "hanging" (tidied).
"""

import argparse

from core.storage.supabase_client import supabase
from pipelines import closet_tidy as ct


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--items", default="")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    rows = supabase.table("closet_items").select("*").eq("user_id", args.user)\
        .eq("is_archived", False).order("created_at", desc=True).execute().data or []
    if args.items:
        wanted = [p.strip() for p in args.items.split(",") if p.strip()]
        rows = [r for r in rows if any(str(r["item_id"]).startswith(p) for p in wanted)]
    done = {(str(r["item_id"]), r["source_revision"]) for r in
            supabase.table(ct.TABLE).select("item_id, source_revision").eq("user_id", args.user)
            .execute().data or []}
    todo, skipped = [], []
    for r in rows:
        why = ct.decide(r)
        if (str(r["item_id"]), ct.revision(r)) in done:
            why = "already tidied / queued"
        (skipped if why else todo).append((r, why))
    todo = todo[:args.max]
    print(f"to tidy: {len(todo)}  (~${len(todo) * ct.USD_ESTIMATE:.2f})   skipped: {len(skipped)}")
    for r, _ in todo:
        print(f"  {str(r['item_id'])[:8]}  {r.get('item_type')}  (layout {r.get('layout') or 'not checked'})")
    for r, why in skipped:
        print(f"  skip {str(r['item_id'])[:8]}  {r.get('item_type')}: {why}")
    if not args.yes:
        print("plan only - run again with --yes to queue them (the running server makes them)")
        return
    for r, _ in todo:
        ct._enqueue(args.user, str(r["item_id"]), ct.revision(r), 1, ct.FIRST_MODEL)
    print(f"queued {len(todo)}. Watch the server log for 'tidy made' / 'tidy_event'.")


if __name__ == "__main__":
    main()
